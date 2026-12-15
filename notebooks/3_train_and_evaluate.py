# %% CELL 1 - settings, versions and GPU check
# ---------------------------------------------------------------
# TRAINING NOTEBOOK - VERSION 6
# This notebook uses whichever cache is added as input:
#   strip-ai-make-cache-b  = Study B, tiles from the ORIGINAL slides (616 patients)
#   strip-ai-make-cache    = Study A, colour normalised tiles (202 patients)
# Add only ONE of them!
#
# Changes from version 5 (after supervisor feedback):
#   - many more epochs (100 + 200), no early stopping, the best epoch is still kept
#   - DATA_SIZE "small" or "full" (train on a few patients first, then on all)
#   - validation AUC is worked out per PATIENT after every epoch
#   - the best model of the WHOLE run is kept (version 5 could lose the best of phase 1)
#   - flips fixed (version 5 only gave 2 of the 4 flips), 90 degree turns can be switched on
#   - plots of loss, accuracy AND AUC
#
# change MODEL_NAME to "efficientnetb4" or "resnet50"
# QUICK_TEST = True  -> small test run (a few minutes) to check for errors
# QUICK_TEST = False -> the real full training
# ---------------------------------------------------------------
import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix, roc_curve)

MODEL_NAME = "efficientnetb4"     # or "resnet50"
QUICK_TEST = False
RUN_NAME = "A_small"              # just a name for this run, it is saved with the results

# ---- the settings we change between runs ----
DATA_SIZE = "small"          # "small" = only SMALL_PATIENTS training patients, "full" = all of them
SMALL_PATIENTS = 30          # half CE and half LAA
PHASE1_EPOCHS = 100          # backbone frozen
PHASE2_EPOCHS = 200          # last layers unfrozen
PHASE1_LR = 0.0001
PHASE2_LR = 0.00001
USE_EARLY_STOPPING = False   # False = always train all the epochs (the best epoch is kept anyway)
PATIENCE = 20                # only used when USE_EARLY_STOPPING is True
LR_SCHEDULE = False          # True = halve the learning rate when val_loss stops getting better
ROTATE_90 = False            # True = also turn tiles by 90 / 180 / 270 degrees
LABEL_SMOOTHING = 0.0        # 0.1 makes the model a bit less over-confident
LEAKY_SPLIT = False          # True = WRONG ON PURPOSE: split by tile, not by patient (only to show the leak)

# ---- settings that stay the same ----
IMAGE_SIZE = 224
BATCH_SIZE = 32
LAYERS_TO_UNFREEZE = 30
DROPOUT_RATE = 0.3
MC_PASSES = 30           # how many times we predict each tile for MC Dropout
SEED = 42
WEIGHTS = "imagenet"     # pretrained weights
MAX_BACKGROUND = 100     # Study B: 100 = filter off (the tiles were already picked by the 2nd place code)
                         # Study A: use 20 (drop train/val tiles with more than 20% white background)
COLOUR_JITTER = True     # small random colour changes on every training tile

# hospital groups for the results table (small hospitals joined, same as the 2nd place solution)
HOSPITAL_GROUPS = [[11], [4], [7], [1, 5], [10, 3], [6, 2, 8, 9]]

if QUICK_TEST:
    PHASE1_EPOCHS = 2
    PHASE2_EPOCHS = 2
    SMALL_PATIENTS = 6

# fix the random seeds so the results can be repeated
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# where the results are saved
out_path = "/kaggle/working"
figure_path = os.path.join(out_path, "figures")
os.makedirs(figure_path, exist_ok=True)

# print the versions - we need these to set up the laptop and streamlit later
print("python:", sys.version.split()[0])
print("tensorflow:", tf.__version__)
print("keras:", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
print("model:", MODEL_NAME, "| run:", RUN_NAME, "| quick test:", QUICK_TEST)
print("data size:", DATA_SIZE, "| epochs:", PHASE1_EPOCHS, "+", PHASE2_EPOCHS,
      "| learning rates:", PHASE1_LR, PHASE2_LR, "| early stopping:", USE_EARLY_STOPPING)
print("lr schedule:", LR_SCHEDULE, "| rotate 90:", ROTATE_90, "| label smoothing:", LABEL_SMOOTHING,
      "| leaky split:", LEAKY_SPLIT)
if len(tf.config.list_physical_devices("GPU")) == 0 and QUICK_TEST == False:
    raise SystemExit("NO GPU! Turn on GPU T4 in Settings -> Accelerator, then run again")


# %% CELL 2 - load the 224x224 tiles from the cache notebook
# find the folder that has train_images.npy in it
cache_folders = []
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "train_images.npy" in files:
        cache_folders.append(folder)
print("cache found in:", cache_folders)
if len(cache_folders) != 1:
    raise SystemExit("need exactly ONE cache as input, found " + str(len(cache_folders)))
cache_folder = cache_folders[0]

data = {}
for split in ["train", "val", "test"]:
    images = np.load(os.path.join(cache_folder, split + "_images.npy"))
    labels = np.load(os.path.join(cache_folder, split + "_labels.npy")).astype("float32")
    info = pd.read_csv(os.path.join(cache_folder, split + "_info.csv"))

    # for the quick test only use a small random part of the data
    if QUICK_TEST:
        pick = np.random.choice(len(images), size=min(160, len(images)), replace=False)
        pick = np.sort(pick)
        images = images[pick]
        labels = labels[pick]
        info = info.iloc[pick].reset_index(drop=True)

    data[split] = {"images": images, "labels": labels, "info": info}
    print(split, images.shape, "- CE:", int((labels == 0).sum()), "LAA:", int((labels == 1).sum()),
          "- patients:", info["patient_id"].nunique())

has_hospital = "center_id" in data["test"]["info"].columns
print("hospital column in the cache:", has_hospital)


# LEAKY SPLIT (only for the run that shows what goes wrong without a patient split).
# all tiles are mixed together and split again BY TILE, so tiles of the same
# patient end up in train AND test. the result looks great but it is not real.
if LEAKY_SPLIT:
    all_images = np.concatenate([data[s]["images"] for s in ["train", "val", "test"]])
    all_labels = np.concatenate([data[s]["labels"] for s in ["train", "val", "test"]])
    all_info = pd.concat([data[s]["info"] for s in ["train", "val", "test"]]).reset_index(drop=True)
    order = np.random.RandomState(SEED).permutation(len(all_images))
    n_train = int(0.70 * len(order))
    n_val = int(0.15 * len(order))
    parts = {"train": order[:n_train], "val": order[n_train:n_train + n_val], "test": order[n_train + n_val:]}
    for split in ["train", "val", "test"]:
        ids = np.sort(parts[split])
        data[split] = {"images": all_images[ids], "labels": all_labels[ids],
                       "info": all_info.iloc[ids].reset_index(drop=True)}
    del all_images
    shared = set(data["train"]["info"]["patient_id"]) & set(data["test"]["info"]["patient_id"])
    print("LEAKY SPLIT IS ON - patients that are in train AND test:", len(shared))


# remove tiles that are mostly white background (train and val only, the test set stays the same)
def background_percent(images):
    # a pixel is white if R, G and B are all above 220
    # (done 500 tiles at a time so we do not run out of memory)
    result = np.zeros(len(images))
    for start in range(0, len(images), 500):
        chunk = images[start:start + 500]
        white = (chunk[:, :, :, 0] > 220) & (chunk[:, :, :, 1] > 220) & (chunk[:, :, :, 2] > 220)
        result[start:start + 500] = white.mean(axis=(1, 2)) * 100
    return result

for split in ["train", "val"]:
    bg = background_percent(data[split]["images"])
    print(split, "- white background: average", round(bg.mean(), 1), "% | tiles above 20%:", int((bg > 20).sum()),
          "| tiles above 50%:", int((bg > 50).sum()))
    keep = bg <= MAX_BACKGROUND
    data[split]["images"] = data[split]["images"][keep]
    data[split]["labels"] = data[split]["labels"][keep]
    data[split]["info"] = data[split]["info"][keep].reset_index(drop=True)
    labels = data[split]["labels"]
    print(split, "after background filter:", len(labels), "tiles (removed", int((~keep).sum()), ")",
          "- CE:", int((labels == 0).sum()), "LAA:", int((labels == 1).sum()),
          "- patients:", data[split]["info"]["patient_id"].nunique())


# SMALL DATASET: keep only a few training patients (half CE, half LAA).
# validation and test stay exactly the same, so small and full can be compared
if DATA_SIZE == "small":
    train_info = data["train"]["info"]
    patient_table = train_info.drop_duplicates("patient_id")[["patient_id", "label"]]
    patient_table = patient_table.sample(frac=1, random_state=SEED)      # shuffle the patients
    half = SMALL_PATIENTS // 2
    ce_patients = patient_table[patient_table["label"] == "CE"]["patient_id"].tolist()[:half]
    laa_patients = patient_table[patient_table["label"] == "LAA"]["patient_id"].tolist()[:half]
    keep = train_info["patient_id"].isin(ce_patients + laa_patients).values
    data["train"]["images"] = data["train"]["images"][keep]
    data["train"]["labels"] = data["train"]["labels"][keep]
    data["train"]["info"] = train_info[keep].reset_index(drop=True)
    labels = data["train"]["labels"]
    print("SMALL DATASET: training on", data["train"]["info"]["patient_id"].nunique(), "patients,",
          len(labels), "tiles - CE:", int((labels == 0).sum()), "LAA:", int((labels == 1).sum()))


# %% CELL 3 - preprocessing, augmentation and the data pipeline
# IMPORTANT: this same prepare_images function is used later in the app,
# so the model always gets the images in exactly the same way.
def prepare_images(images, model_name):
    # images come in as 0-255 RGB
    x = tf.cast(images, tf.float32)
    if model_name == "resnet50":
        # resnet50 was trained on BGR images with the average colour taken away
        x = x[..., ::-1]
        x = x - tf.constant([103.939, 116.779, 123.68])
    # efficientnet does its own scaling inside the model, so it gets 0-255
    return x


# augmentation - only used on the training images
rotate = layers.RandomRotation(15 / 360, fill_mode="reflect", seed=SEED)   # +/- 15 degrees
brightness = layers.RandomBrightness(0.1, value_range=(0, 255), seed=SEED)  # +/- 10%


def random_flip_turn(x):
    # VERSION 6: written by hand. the keras RandomFlip layer in version 5 only ever gave
    # "no flip" or "both flips", so the model saw 2 directions instead of 4.
    # here every tile in the batch gets its own random choice.
    n = tf.shape(x)[0]
    left_right = tf.random.uniform([n, 1, 1, 1]) < 0.5
    x = tf.where(left_right, tf.reverse(x, axis=[2]), x)
    up_down = tf.random.uniform([n, 1, 1, 1]) < 0.5
    x = tf.where(up_down, tf.reverse(x, axis=[1]), x)
    if ROTATE_90:
        # swapping rows and columns, together with the two flips above,
        # gives every turn of 0 / 90 / 180 / 270 degrees (8 directions in total)
        swap = tf.random.uniform([n, 1, 1, 1]) < 0.5
        x = tf.where(swap, tf.transpose(x, [0, 2, 1, 3]), x)
    return x


def colour_jitter(x):
    # x is a batch of 0-255 images. every tile gets its own small colour change,
    # so the model cannot rely on the exact stain colour of a hospital or a patient
    n = tf.shape(x)[0]
    # 1) saturation: make the colours a bit stronger or weaker (0.8 to 1.2)
    grey = tf.reduce_mean(x, axis=-1, keepdims=True)
    saturation = tf.random.uniform([n, 1, 1, 1], 0.8, 1.2)
    x = grey + saturation * (x - grey)
    # 2) stain: scale red, green and blue a little on their own (0.92 to 1.08)
    channel = tf.random.uniform([n, 1, 1, 3], 0.92, 1.08)
    x = x * channel
    return tf.clip_by_value(x, 0.0, 255.0)


def augment(images):
    x = tf.cast(images, tf.float32)
    x = random_flip_turn(x)
    x = rotate(x, training=True)
    x = brightness(x, training=True)
    if COLOUR_JITTER:
        x = colour_jitter(x)
    return x


def make_dataset(split, training):
    images = data[split]["images"]
    labels = data[split]["labels"]

    # this generator gives one batch at a time (the arrays are too big
    # to give to tensorflow in one go)
    def batch_generator():
        order = np.arange(len(images))
        if training:
            np.random.shuffle(order)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            if training:
                batch = np.sort(batch)   # reading in order is faster
            yield images[batch], labels[batch]

    ds = tf.data.Dataset.from_generator(
        batch_generator,
        output_signature=(
            tf.TensorSpec(shape=(None, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=tf.uint8),
            tf.TensorSpec(shape=(None,), dtype=tf.float32),
        ),
    )

    def prepare_batch(x, y):
        if training:
            x = augment(x)
        x = prepare_images(x, MODEL_NAME)
        return x, y

    ds = ds.map(prepare_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


train_ds = make_dataset("train", training=True)
val_ds = make_dataset("val", training=False)
test_ds = make_dataset("test", training=False)

# the classes are not 50/50 in training, so we give the smaller class more weight.
# without this the model could just say "CE" every time
train_labels = data["train"]["labels"]
n_total = len(train_labels)
n_ce = int((train_labels == 0).sum())
n_laa = int((train_labels == 1).sum())
class_weight = {0: n_total / (2 * n_ce), 1: n_total / (2 * n_laa)}
print("class weights:", class_weight)


# %% CELL 4 - build the model
# pretrained backbone -> global average pooling -> dropout 0.3 -> 1 output (sigmoid)
# output close to 0 = CE, close to 1 = LAA
def build_model(model_name):
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))

    if model_name == "efficientnetb4":
        base = keras.applications.EfficientNetB4(include_top=False, weights=WEIGHTS, input_tensor=inputs)
        last_conv = "top_activation"
    else:
        base = keras.applications.ResNet50(include_top=False, weights=WEIGHTS, input_tensor=inputs)
        last_conv = "conv5_block3_out"

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(DROPOUT_RATE, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs, outputs, name=model_name)
    return model, base, last_conv


model, base, last_conv = build_model(MODEL_NAME)
print("model:", model.name, "| layers in backbone:", len(base.layers), "| last conv layer:", last_conv)


def compile_model(learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )


def balanced_log_loss(true, prob):
    # the Kaggle competition metric: log loss of the CE cases and log loss of the
    # LAA cases, then the average of the two. 0.693 = pure guessing, lower is better
    true = np.array(true)
    prob = np.clip(np.array(prob, dtype=float), 1e-7, 1 - 1e-7)
    if (true == 0).sum() == 0 or (true == 1).sum() == 0:
        return float("nan")
    ce_part = -np.log(1 - prob[true == 0]).mean()
    laa_part = -np.log(prob[true == 1]).mean()
    return (ce_part + laa_part) / 2


# VERSION 6: after every epoch we predict the validation tiles, work out the validation
# loss / accuracy / AUC, then average the tiles per PATIENT and work out the patient AUC. the weights of the best epoch (of the whole run, phase 1
# and phase 2 together) are saved to a file, and loaded back at the end.
best_weights_file = os.path.join(out_path, "best_epoch.weights.h5")
val_patient_ids = data["val"]["info"]["patient_id"].values
val_true_tiles = data["val"]["labels"].astype(int)


class PatientValidation(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.rows = []            # one row per epoch for the history table
        self.best_auc = -1
        self.best_loss = 999
        self.best_epoch = 0
        self.epoch_counter = 0    # counts over both phases
        self.phase = 1

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_counter = self.epoch_counter + 1
        probs = self.model.predict(val_ds, verbose=0)[:, 0]

        # normal validation numbers on the tiles (we work them out here ourselves,
        # so the validation tiles only go through the model once per epoch)
        p = np.clip(probs, 1e-7, 1 - 1e-7)
        logs["val_loss"] = float(-(val_true_tiles * np.log(p) + (1 - val_true_tiles) * np.log(1 - p)).mean())
        logs["val_accuracy"] = float(((probs >= 0.5).astype(int) == val_true_tiles).mean())
        if len(set(val_true_tiles)) == 2:
            logs["val_auc"] = float(roc_auc_score(val_true_tiles, probs))
        else:
            logs["val_auc"] = float("nan")

        # now the same per patient
        table = pd.DataFrame({"patient_id": val_patient_ids, "true": val_true_tiles, "prob": probs})
        table = table.groupby("patient_id").agg(true=("true", "first"), prob=("prob", "mean"))
        if table["true"].nunique() == 2:
            patient_auc = roc_auc_score(table["true"], table["prob"])
        else:
            patient_auc = float("nan")
        patient_loss = balanced_log_loss(table["true"].values, table["prob"].values)

        row = {"epoch": self.epoch_counter, "phase": self.phase}
        for key in ["loss", "val_loss", "accuracy", "val_accuracy", "auc", "val_auc"]:
            row[key] = float(logs[key])
        row["val_patient_auc"] = patient_auc
        row["val_patient_log_loss"] = patient_loss
        row["learning_rate"] = float(self.model.optimizer.learning_rate.numpy())
        self.rows.append(row)

        # best epoch = highest patient AUC. if two epochs have the same AUC,
        # the one with the lower patient log loss wins
        better = patient_auc > self.best_auc + 1e-9
        same_but_lower_loss = abs(patient_auc - self.best_auc) <= 1e-9 and patient_loss < self.best_loss
        if better or same_but_lower_loss:
            self.best_auc = patient_auc
            self.best_loss = patient_loss
            self.best_epoch = self.epoch_counter
            self.model.save_weights(best_weights_file)

        # also save the history after every epoch, so nothing is lost if the run stops
        pd.DataFrame(self.rows).to_csv(os.path.join(out_path, MODEL_NAME + "_history.csv"), index=False)
        print("      epoch", self.epoch_counter, "- val loss:", round(logs["val_loss"], 3),
              "| validation PATIENT AUC:", round(patient_auc, 3),
              "| best so far:", round(self.best_auc, 3), "at epoch", self.best_epoch)


patient_val = PatientValidation()


def make_callbacks():
    callbacks = [patient_val]
    if LR_SCHEDULE:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                           patience=10, min_lr=1e-7, verbose=1))
    if USE_EARLY_STOPPING:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=PATIENCE))
    return callbacks


# %% CELL 5 - phase 1: train only the new head (backbone frozen)
base.trainable = False
compile_model(PHASE1_LR)

patient_val.phase = 1
start_time = time.time()
history1 = model.fit(train_ds, epochs=PHASE1_EPOCHS,
                     class_weight=class_weight, callbacks=make_callbacks(), verbose=2)
print("phase 1 took", round((time.time() - start_time) / 60, 1), "minutes")
phase1_end = patient_val.epoch_counter


# %% CELL 6 - phase 2: unfreeze the last 30 layers and fine-tune slowly
base.trainable = True
unfrozen = 0
for layer in base.layers:
    layer.trainable = False

# go backwards from the end and unfreeze 30 layers
# batch normalisation layers stay frozen (unfreezing them hurts fine-tuning)
for layer in reversed(base.layers):
    if unfrozen >= LAYERS_TO_UNFREEZE:
        break
    if isinstance(layer, layers.BatchNormalization):
        continue
    layer.trainable = True
    unfrozen = unfrozen + 1
print("unfrozen layers:", unfrozen)

compile_model(PHASE2_LR)   # must compile again after changing trainable

patient_val.phase = 2
start_time = time.time()
history2 = model.fit(train_ds, epochs=PHASE2_EPOCHS,
                     class_weight=class_weight, callbacks=make_callbacks(), verbose=2)
print("phase 2 took", round((time.time() - start_time) / 60, 1), "minutes")

# go back to the best epoch of the whole run (this can be an epoch from phase 1)
print("last epoch:", patient_val.epoch_counter, "| best epoch:", patient_val.best_epoch,
      "| best validation patient AUC:", round(patient_val.best_auc, 3))
model.load_weights(best_weights_file)
check = model.predict(val_ds, verbose=0)[:, 0]
check_table = pd.DataFrame({"patient_id": val_patient_ids, "true": val_true_tiles, "prob": check})
check_table = check_table.groupby("patient_id").agg(true=("true", "first"), prob=("prob", "mean"))
print("check - validation patient AUC of the loaded model:",
      round(roc_auc_score(check_table["true"], check_table["prob"]), 3), "(must be the same as the best)")

# the normal cut-off is 0.5 (above = LAA). we also look for the cut-off that gives the best
# balanced accuracy on the VALIDATION patients. it is chosen on validation only, never on test.
# if two cut-offs are equally good we keep the one closer to 0.5
tuned_threshold = 0.5
best_balanced = -1
for t in np.arange(0.05, 0.951, 0.01):
    val_pred = (check_table["prob"].values >= t).astype(int)
    recall_laa = recall_score(check_table["true"].values, val_pred, zero_division=0)
    recall_ce = recall_score(1 - check_table["true"].values, 1 - val_pred, zero_division=0)
    balanced = (recall_laa + recall_ce) / 2
    if balanced > best_balanced + 1e-9 or (abs(balanced - best_balanced) <= 1e-9 and abs(t - 0.5) < abs(tuned_threshold - 0.5)):
        best_balanced = balanced
        tuned_threshold = float(round(t, 2))
print("cut-off chosen on validation:", tuned_threshold, "| validation balanced accuracy there:", round(best_balanced, 3))


# %% CELL 7 - save the model, settings and training curves
model.save(os.path.join(out_path, MODEL_NAME + ".keras"))
model.save_weights(os.path.join(out_path, MODEL_NAME + ".weights.h5"))   # backup

settings = {
    "model_name": MODEL_NAME,
    "run_name": RUN_NAME,
    "image_size": IMAGE_SIZE,
    "last_conv_layer": last_conv,
    "dropout_rate": DROPOUT_RATE,
    "threshold": 0.5,
    "tuned_threshold": tuned_threshold,
    "label_0": "CE",
    "label_1": "LAA",
    "python": sys.version.split()[0],
    "tensorflow": tf.__version__,
    "keras": keras.__version__,
    "cache_folder": cache_folder,
    "data_size": DATA_SIZE,
    "train_patients": int(data["train"]["info"]["patient_id"].nunique()),
    "train_tiles": int(len(data["train"]["labels"])),
    "phase1_epochs": PHASE1_EPOCHS,
    "phase2_epochs": PHASE2_EPOCHS,
    "phase1_lr": PHASE1_LR,
    "phase2_lr": PHASE2_LR,
    "early_stopping": USE_EARLY_STOPPING,
    "lr_schedule": LR_SCHEDULE,
    "rotate_90": ROTATE_90,
    "label_smoothing": LABEL_SMOOTHING,
    "leaky_split": LEAKY_SPLIT,
    "max_background": MAX_BACKGROUND,
    "colour_jitter": COLOUR_JITTER,
    "epochs_trained": int(patient_val.epoch_counter),
    "best_epoch": int(patient_val.best_epoch),
    "best_val_patient_auc": float(patient_val.best_auc),
}
f = open(os.path.join(out_path, MODEL_NAME + "_settings.json"), "w")
json.dump(settings, f, indent=2)
f.close()

history_df = pd.DataFrame(patient_val.rows)
history_df.to_csv(os.path.join(out_path, MODEL_NAME + "_history.csv"), index=False)

# training curves: loss, accuracy and AUC for training and validation
title_end = " (" + RUN_NAME + ")"
if LEAKY_SPLIT:
    title_end = title_end + " LEAKY SPLIT - NOT A REAL RESULT"
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
axes[0].plot(history_df["epoch"], history_df["loss"], label="train")
axes[0].plot(history_df["epoch"], history_df["val_loss"], label="validation")
axes[0].set_title(MODEL_NAME + " - loss" + title_end)
axes[0].set_ylabel("loss")
axes[1].plot(history_df["epoch"], history_df["accuracy"], label="train")
axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="validation")
axes[1].set_title(MODEL_NAME + " - accuracy (tiles)")
axes[1].set_ylabel("accuracy")
axes[2].plot(history_df["epoch"], history_df["auc"], label="train (tiles)")
axes[2].plot(history_df["epoch"], history_df["val_auc"], label="validation (tiles)")
axes[2].plot(history_df["epoch"], history_df["val_patient_auc"], label="validation (patients)")
axes[2].axhline(0.5, color="red", linestyle=":", label="guessing")
axes[2].set_title(MODEL_NAME + " - AUC")
axes[2].set_ylabel("AUC")
for ax in axes:
    ax.axvline(phase1_end + 0.5, color="gray", linestyle="--", label="phase 2 starts")
    ax.axvline(patient_val.best_epoch, color="green", linestyle="-.", label="best epoch")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_training_curves.png"), dpi=150)
plt.show()

print("first epoch -> last epoch:")
print("  train loss     :", round(history_df["loss"].iloc[0], 3), "->", round(history_df["loss"].iloc[-1], 3))
print("  val loss       :", round(history_df["val_loss"].iloc[0], 3), "->", round(history_df["val_loss"].iloc[-1], 3))
print("  train accuracy :", round(history_df["accuracy"].iloc[0], 3), "->", round(history_df["accuracy"].iloc[-1], 3))
print("  val accuracy   :", round(history_df["val_accuracy"].iloc[0], 3), "->", round(history_df["val_accuracy"].iloc[-1], 3))
print("model and history saved")


# %% CELL 8 - predictions on the test set, with MC Dropout
# MC Dropout: we keep dropout switched on and predict each tile 30 times.
# the average is the prediction, the spread (std) shows how unsure the model is.
# trick to make it fast: the backbone is run only once, then we apply random
# dropout + the last layer 30 times (dropout comes right before the last layer)
feature_model = keras.Model(model.input, model.get_layer("gap").output)
weights, bias = model.get_layer("output").get_weights()


def mc_dropout_predict(features, n_passes, rate, seed=SEED):
    rng = np.random.default_rng(seed)
    keep = 1 - rate
    all_probs = []
    for p in range(n_passes):
        mask = rng.random(features.shape) < keep
        dropped = features * mask / keep
        logits = dropped @ weights + bias
        probs = 1 / (1 + np.exp(-logits[:, 0]))
        all_probs.append(probs)
    all_probs = np.array(all_probs)
    return all_probs.mean(axis=0), all_probs.std(axis=0)


test_features = feature_model.predict(test_ds, verbose=0)
normal_probs = model.predict(test_ds, verbose=0)[:, 0]
mc_mean, mc_std = mc_dropout_predict(test_features, MC_PASSES, DROPOUT_RATE)

test_info = data["test"]["info"].copy()
test_info["true"] = data["test"]["labels"].astype(int)
test_info["prob_laa"] = normal_probs
test_info["mc_prob_laa"] = mc_mean
test_info["mc_std"] = mc_std
test_info["pred"] = (normal_probs >= 0.5).astype(int)
test_info["confidence"] = np.where(normal_probs >= 0.5, normal_probs, 1 - normal_probs)
test_info.to_csv(os.path.join(out_path, MODEL_NAME + "_test_predictions.csv"), index=False)

# check - the normal model and our fast version without dropout must agree
check_logits = test_features @ weights + bias
check_probs = 1 / (1 + np.exp(-check_logits[:, 0]))
print("max difference between model.predict and our own calculation:",
      float(np.abs(check_probs - normal_probs).max()))


# %% CELL 9 - results: tile level and patient level
def all_metrics(true, prob, name, threshold=0.5):
    true = np.array(true)
    prob = np.array(prob)
    pred = (prob >= threshold).astype(int)
    result = {"level": name, "n": len(true)}
    result["accuracy"] = accuracy_score(true, pred)
    result["auc"] = roc_auc_score(true, prob) if len(set(true)) == 2 else float("nan")
    result["f1"] = f1_score(true, pred, zero_division=0)
    result["precision"] = precision_score(true, pred, zero_division=0)
    result["recall_laa"] = recall_score(true, pred, zero_division=0)
    result["recall_ce"] = recall_score(1 - true, 1 - pred, zero_division=0)   # how many CE we catch
    # balanced accuracy = average of the two recalls. it is fair when one class is much bigger
    result["balanced_accuracy"] = (result["recall_laa"] + result["recall_ce"]) / 2
    result["log_loss_balanced"] = balanced_log_loss(true, prob)
    return result


# patient level - average the tile probabilities for each patient
agg_columns = {"true": ("true", "first"), "prob_laa": ("prob_laa", "mean"),
               "mc_std": ("mc_std", "mean"), "tiles": ("true", "size")}
if has_hospital:
    agg_columns["center_id"] = ("center_id", "first")
patient_df = test_info.groupby("patient_id").agg(**agg_columns).reset_index()
patient_df.to_csv(os.path.join(out_path, MODEL_NAME + "_patient_predictions.csv"), index=False)

results = []
results.append(all_metrics(test_info["true"].values, test_info["prob_laa"].values, "tile"))
results.append(all_metrics(test_info["true"].values, test_info["mc_prob_laa"].values, "tile (MC dropout)"))
results.append(all_metrics(patient_df["true"].values, patient_df["prob_laa"].values, "patient"))
# the same patients again, but with the cut-off that was chosen on the validation set
results.append(all_metrics(patient_df["true"].values, patient_df["prob_laa"].values,
                           "patient (cut-off " + str(tuned_threshold) + " from validation)", tuned_threshold))
results_df = pd.DataFrame(results)

# confidence range (95%) for the patient level, by resampling the patients 1000 times
rng = np.random.default_rng(SEED)
boot_acc = []
boot_bal = []
boot_auc = []
for b in range(1000):
    pick = rng.integers(0, len(patient_df), len(patient_df))
    sample = patient_df.iloc[pick]
    if sample["true"].nunique() < 2:
        continue
    sample_metrics = all_metrics(sample["true"].values, sample["prob_laa"].values, "boot")
    boot_acc.append(sample_metrics["accuracy"])
    boot_bal.append(sample_metrics["balanced_accuracy"])
    boot_auc.append(sample_metrics["auc"])
acc_low, acc_high = np.percentile(boot_acc, [2.5, 97.5])
bal_low, bal_high = np.percentile(boot_bal, [2.5, 97.5])
auc_low, auc_high = np.percentile(boot_auc, [2.5, 97.5])

print("RUN:", RUN_NAME, "| model:", MODEL_NAME, "| best epoch:", patient_val.best_epoch,
      "of", patient_val.epoch_counter)
if LEAKY_SPLIT:
    print("*** LEAKY SPLIT - these numbers are NOT a real result, they only show the effect of the leak ***")
print(results_df.round(3).T.to_string())
print()
print("patient accuracy 95% range          :", round(acc_low, 3), "-", round(acc_high, 3))
print("patient balanced accuracy 95% range :", round(bal_low, 3), "-", round(bal_high, 3))
print("patient AUC 95% range               :", round(auc_low, 3), "-", round(auc_high, 3))

# what a model with no skill would get on these test patients
ce_share = 1 - patient_df["true"].mean()
print()
print("test patients:", len(patient_df), "| CE:", int((patient_df["true"] == 0).sum()),
      "| LAA:", int((patient_df["true"] == 1).sum()))
print("a model that ALWAYS says the bigger class would get accuracy", round(max(ce_share, 1 - ce_share), 3),
      "- balanced accuracy 0.5 - AUC 0.5 - log loss 0.693")
print("patient confusion matrix [[TN FP] [FN TP]] with cut-off 0.5:")
print(confusion_matrix(patient_df["true"], (patient_df["prob_laa"] >= 0.5).astype(int), labels=[0, 1]))
print("patient confusion matrix [[TN FP] [FN TP]] with cut-off", tuned_threshold, ":")
print(confusion_matrix(patient_df["true"], (patient_df["prob_laa"] >= tuned_threshold).astype(int), labels=[0, 1]))

results_df["acc_95_low"] = [np.nan, np.nan, acc_low, np.nan]
results_df["acc_95_high"] = [np.nan, np.nan, acc_high, np.nan]
results_df["bal_acc_95_low"] = [np.nan, np.nan, bal_low, np.nan]
results_df["bal_acc_95_high"] = [np.nan, np.nan, bal_high, np.nan]
results_df["auc_95_low"] = [np.nan, np.nan, auc_low, np.nan]
results_df["auc_95_high"] = [np.nan, np.nan, auc_high, np.nan]
results_df["run_name"] = RUN_NAME
results_df["best_epoch"] = patient_val.best_epoch
results_df["best_val_patient_auc"] = patient_val.best_auc
results_df.to_csv(os.path.join(out_path, MODEL_NAME + "_results.csv"), index=False)

# results for every hospital group (only when the cache has the hospital column)
if has_hospital:
    hospital_rows = []
    for group in HOSPITAL_GROUPS:
        part = patient_df[patient_df["center_id"].isin(group)]
        if len(part) == 0:
            continue
        row = {"hospitals": str(group), "patients": len(part), "laa_patients": int(part["true"].sum())}
        part_pred = (part["prob_laa"] >= 0.5).astype(int)
        row["accuracy"] = accuracy_score(part["true"], part_pred)
        row["auc"] = roc_auc_score(part["true"], part["prob_laa"]) if part["true"].nunique() == 2 else float("nan")
        row["mean_prob_laa"] = part["prob_laa"].mean()
        hospital_rows.append(row)
    hospital_df = pd.DataFrame(hospital_rows)
    print()
    print("results for every hospital group (test patients):")
    print(hospital_df.round(3).to_string(index=False))
    hospital_df.to_csv(os.path.join(out_path, MODEL_NAME + "_results_by_hospital.csv"), index=False)


# %% CELL 10 - figures: confusion matrices, ROC curve, calibration, uncertainty
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for i, (name, true, prob) in enumerate([
        ("tile level", test_info["true"].values, test_info["prob_laa"].values),
        ("patient level", patient_df["true"].values, patient_df["prob_laa"].values)]):
    cm = confusion_matrix(true, (prob >= 0.5).astype(int), labels=[0, 1])
    axes[i].imshow(cm, cmap="Blues")
    for r in range(2):
        for c in range(2):
            axes[i].text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=14)
    axes[i].set_xticks([0, 1])
    axes[i].set_xticklabels(["CE", "LAA"])
    axes[i].set_yticks([0, 1])
    axes[i].set_yticklabels(["CE", "LAA"])
    axes[i].set_xlabel("predicted")
    axes[i].set_ylabel("true")
    axes[i].set_title(MODEL_NAME + " - " + name)
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_confusion_matrix.png"), dpi=150)
plt.show()

# ROC curve
plt.figure(figsize=(5, 5))
for name, true, prob in [("tile", test_info["true"].values, test_info["prob_laa"].values),
                         ("patient", patient_df["true"].values, patient_df["prob_laa"].values)]:
    if len(set(true)) == 2:
        fpr, tpr, thr = roc_curve(true, prob)
        plt.plot(fpr, tpr, label=name + " (AUC " + str(round(roc_auc_score(true, prob), 3)) + ")")
plt.plot([0, 1], [0, 1], "k--", label="random guess")
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.title(MODEL_NAME + " - ROC curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_roc.png"), dpi=150)
plt.show()

# calibration - is "80% confident" really right about 80% of the time?
bins = np.linspace(0.5, 1.0, 6)
conf = test_info["confidence"].values
correct = (test_info["pred"].values == test_info["true"].values)
bin_conf = []
bin_acc = []
for b in range(len(bins) - 1):
    in_bin = (conf >= bins[b]) & (conf < bins[b + 1] + 1e-9)
    if in_bin.sum() > 0:
        bin_conf.append(conf[in_bin].mean())
        bin_acc.append(correct[in_bin].mean())
plt.figure(figsize=(5, 5))
plt.plot([0.5, 1], [0.5, 1], "k--", label="perfect")
plt.plot(bin_conf, bin_acc, "o-", label=MODEL_NAME)
plt.xlabel("model confidence")
plt.ylabel("actual accuracy")
plt.title("Calibration (tile level)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_calibration.png"), dpi=150)
plt.show()

# uncertainty - are the wrong predictions more uncertain than the right ones?
plt.figure(figsize=(6, 4))
plt.hist(test_info["mc_std"][correct], bins=30, alpha=0.6, label="correct", density=True)
plt.hist(test_info["mc_std"][~correct], bins=30, alpha=0.6, label="wrong", density=True)
plt.xlabel("MC dropout uncertainty (std)")
plt.ylabel("density")
plt.title(MODEL_NAME + " - uncertainty of right vs wrong predictions")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_uncertainty.png"), dpi=150)
plt.show()

low_conf = conf < 0.7
print("tiles below 70% confidence (would get the 'specialist review' warning):",
      int(low_conf.sum()), "of", len(conf))
if low_conf.sum() > 0 and (~low_conf).sum() > 0:
    print("accuracy when confident (>=70%):", round(correct[~low_conf].mean(), 3))
    print("accuracy when not confident (<70%):", round(correct[low_conf].mean(), 3))


# %% CELL 11 - Grad-CAM++ heatmaps
# written by hand (no extra library) so it works with any tensorflow version
grad_model = keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])


def gradcam_plus_plus(image_uint8):
    x = prepare_images(image_uint8[np.newaxis], MODEL_NAME)
    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(x)
        prob = pred[:, 0]
        # explain the class the model picked
        score = tf.where(prob >= 0.5, prob, 1 - prob)
    grads = tape.gradient(score, conv_out)

    grads2 = grads ** 2
    grads3 = grads ** 3
    sum_conv = tf.reduce_sum(conv_out, axis=(1, 2), keepdims=True)
    denom = 2 * grads2 + sum_conv * grads3
    denom = tf.where(denom != 0, denom, tf.ones_like(denom))
    alphas = grads2 / denom
    channel_weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(1, 2))

    cam = tf.reduce_sum(conv_out * channel_weights[:, tf.newaxis, tf.newaxis, :], axis=-1)
    cam = tf.nn.relu(cam)[0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, float(prob[0])


def overlay(image_uint8, cam):
    # make the small heatmap the same size as the image and colour it
    cam_big = tf.image.resize(cam[..., np.newaxis], (IMAGE_SIZE, IMAGE_SIZE)).numpy()[..., 0]
    colours = plt.cm.jet(cam_big)[..., :3]
    mixed = 0.6 * (image_uint8 / 255.0) + 0.4 * colours
    return np.clip(mixed, 0, 1)


# pick 4 correct and 4 wrong test tiles
correct_idx = np.where(correct)[0]
wrong_idx = np.where(~correct)[0]
rng = np.random.default_rng(SEED)
show = list(rng.choice(correct_idx, size=min(4, len(correct_idx)), replace=False))
show = show + list(rng.choice(wrong_idx, size=min(4, len(wrong_idx)), replace=False))

fig, axes = plt.subplots(2, len(show), figsize=(2.5 * len(show), 5.5))
if len(show) == 1:
    axes = axes.reshape(2, 1)
for col in range(len(show)):
    i = show[col]
    image = data["test"]["images"][i]
    cam, prob = gradcam_plus_plus(image)
    true_name = "LAA" if test_info["true"].iloc[i] == 1 else "CE"
    pred_name = "LAA" if prob >= 0.5 else "CE"
    axes[0, col].imshow(image)
    axes[0, col].set_title("true " + true_name + "\npred " + pred_name, fontsize=9)
    axes[1, col].imshow(overlay(image, cam))
    for r in range(2):
        axes[r, col].axis("off")
plt.suptitle(MODEL_NAME + " - Grad-CAM++ (first 4 correct, rest wrong)")
plt.tight_layout()
plt.savefig(os.path.join(figure_path, MODEL_NAME + "_gradcam.png"), dpi=150)
plt.show()


# %% CELL 12 - save 5 reference tiles + predictions (to check the app later)
from PIL import Image

ref_path = os.path.join(out_path, "reference_tiles")
os.makedirs(ref_path, exist_ok=True)
ref_rows = []
for k in range(min(5, len(test_info))):
    file_name = "ref_" + str(k) + ".png"
    Image.fromarray(data["test"]["images"][k]).save(os.path.join(ref_path, file_name))
    ref_rows.append({"file": file_name, "prob_laa": float(normal_probs[k])})
pd.DataFrame(ref_rows).to_csv(os.path.join(ref_path, MODEL_NAME + "_reference.csv"), index=False)
print(pd.DataFrame(ref_rows))
print()
print("files saved in", out_path, ":")
for name in sorted(os.listdir(out_path)):
    print("  ", name)
print("ALL DONE -", MODEL_NAME, "-", RUN_NAME)
