# %% CELL 1 - settings
# ---------------------------------------------------------------
# ORIGINAL TILES check (the "gate" notebook)
# Our main dataset is colour NORMALISED tiles. The top Kaggle teams
# said colour normalisation made their results worse, so here we
# test tiles that were cut from the ORIGINAL slides.
#
# The tiles come from the 2nd place solution (Ilya Los, 2022):
#   kaggle.com/code/ilyalos/2nd-place-solution-tiles-generation
# We did NOT make these tiles, we only read his saved output.
#
# What we do (same idea as his solution, kept simple):
#   1. EfficientNetB0 (ImageNet), frozen -> 1280 numbers per tile
#   2. logistic regression on those numbers
#   3. patient score = average of the patient's tile scores
#
# PART A = same train / val / test patients as our main study
# PART B = cross validation by hospital on ALL the patients
#
# QUICK_TEST = True  -> small test run to check for errors
# QUICK_TEST = False -> the real full run
# ---------------------------------------------------------------
import os
import sys
import json
import time
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
import keras

MODEL_NAME = "original_tiles"
QUICK_TEST = False

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 64
WEIGHTS = "imagenet"                     # needs Internet ON in the notebook settings
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1]   # how strong the logistic regression is, picked on validation
BOOTSTRAP_ROUNDS = 1000

# images the 2nd place author removed (copied from his notebook, we need the same list
# so that our list of image ids is in the same order as his saved tiles)
BAD_IMAGE_IDS = ['5adc4c_0', '7b9aaa_0', 'bb06a5_0', 'e26a04_0', '280c26_0',
                 '4ae44b_0', '53e66f_0', '7c2c2f_0', '74a450_1']

# hospital groups for the cross validation (same groups as the 2nd place solution,
# small hospitals are joined together so every group is big enough)
HOSPITAL_GROUPS = [[11], [4], [7], [1, 5], [10, 3], [6, 2, 8, 9]]

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

out_path = "/kaggle/working"
figure_path = os.path.join(out_path, "figures")
os.makedirs(figure_path, exist_ok=True)

print("python:", sys.version.split()[0])
print("tensorflow:", tf.__version__, "| keras:", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
print("quick test:", QUICK_TEST)


# %% CELL 2 - find the input files
# we need 3 things added to this notebook (Add Input on the right side):
#   1. the OUTPUT of the notebook "2nd place solution - tiles generation"  (data_loaders.pkl)
#   2. the competition "Mayo Clinic - STRIP AI"                             (train.csv)
#   3. our own cache notebook "strip-ai-make-cache"                         (train_info.csv etc)
pickle_file = None
train_csv_file = None
cache_folder = None
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "data_loaders.pkl" in files:
        pickle_file = os.path.join(folder, "data_loaders.pkl")
    if "train.csv" in files:
        # only take a train.csv that has the hospital column (the competition one)
        columns = pd.read_csv(os.path.join(folder, "train.csv"), nrows=2).columns
        if "center_id" in columns and "image_id" in columns:
            train_csv_file = os.path.join(folder, "train.csv")
    if "test_info.csv" in files:
        cache_folder = folder
    # do not walk inside the huge image folders of the competition, it is slow
    if "train.csv" in files and "other.csv" in files:
        for big in ["train", "test", "other"]:
            if big in subfolders:
                subfolders.remove(big)

print("tiles file  :", pickle_file)
print("train.csv   :", train_csv_file)
print("cache folder:", cache_folder)

if pickle_file is None:
    raise SystemExit("data_loaders.pkl NOT FOUND - add the output of the 2nd place tiles notebook as input")
if train_csv_file is None:
    raise SystemExit("train.csv NOT FOUND - add the Mayo Clinic STRIP AI competition as input")
if cache_folder is None:
    print("WARNING: our cache was not found, so PART A (same patients as main study) will be skipped")


# %% CELL 3 - load the tiles and work out which image / patient every tile belongs to
start_time = time.time()
with open(pickle_file, "rb") as f:
    saved = pickle.load(f)
image_crops = saved[0]        # one list of tiles (PIL images) for every slide image
print("tiles file loaded in", round(time.time() - start_time), "seconds")
print("number of slide images in the file:", len(image_crops))

# his notebook reads train.csv, removes the bad images, and saves the tiles in that order.
# so we do exactly the same to get the image id of every entry
train_csv = pd.read_csv(train_csv_file)
print("train.csv rows:", len(train_csv), "| patients:", train_csv["patient_id"].nunique())
train_csv = train_csv[~train_csv["image_id"].isin(BAD_IMAGE_IDS)].reset_index(drop=True)
print("rows after removing his bad images:", len(train_csv))

if len(train_csv) != len(image_crops):
    raise SystemExit("ERROR: train.csv has " + str(len(train_csv)) + " images but the tiles file has "
                     + str(len(image_crops)) + " - the order cannot be trusted, stop here")

if QUICK_TEST:
    # only keep some images of every hospital so the test run is fast
    keep = train_csv.groupby("center_id").head(8).index.tolist()
    train_csv = train_csv.loc[keep].reset_index(drop=True)
    image_crops = [image_crops[i] for i in keep]
    print("QUICK TEST: only using", len(train_csv), "slide images")

# put all the tiles in one big array, and remember where each tile came from
tile_rows = []
tile_list = []
no_tiles = 0
for i in range(len(train_csv)):
    crops = image_crops[i]
    if len(crops) == 0:
        no_tiles = no_tiles + 1
        continue
    for crop in crops:
        arr = np.array(crop.convert("RGB"))
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            continue      # should not happen, but skip anything with a strange size
        tile_list.append(arr)
        tile_rows.append({"image_id": train_csv["image_id"][i],
                          "patient_id": train_csv["patient_id"][i],
                          "center_id": int(train_csv["center_id"][i]),
                          "label": train_csv["label"][i]})

tiles = np.array(tile_list, dtype=np.uint8)
tile_info = pd.DataFrame(tile_rows)
tile_info["y"] = (tile_info["label"] == "LAA").astype(int)     # CE = 0, LAA = 1
del tile_list, image_crops, saved

print("slide images with no tiles:", no_tiles)
print("tiles:", tiles.shape)
print("patients with tiles:", tile_info["patient_id"].nunique())
print()
print("patients per class:")
print(tile_info.drop_duplicates("patient_id")["label"].value_counts())
print()
print("patients and tiles per hospital:")
per_hospital = tile_info.groupby("center_id").agg(patients=("patient_id", "nunique"),
                                                  tiles=("y", "size"),
                                                  laa_share=("y", "mean"))
print(per_hospital.round(2))


# %% CELL 4 - look at some of the tiles (so we can see they are not colour normalised)
fig, axes = plt.subplots(4, 8, figsize=(16, 8))
show_rows = [("CE", 0), ("CE", 1), ("LAA", 2), ("LAA", 3)]
for label, row in show_rows:
    ids = np.where(tile_info["label"].values == label)[0]
    picks = np.random.choice(ids, 8, replace=False)
    for col in range(8):
        axes[row][col].imshow(tiles[picks[col]])
        axes[row][col].set_title(label + " | hosp " + str(tile_info["center_id"][picks[col]]), fontsize=8)
        axes[row][col].axis("off")
plt.suptitle("Random tiles cut from the ORIGINAL slides (2nd place tiles, no colour normalisation)")
plt.tight_layout()
plt.savefig(os.path.join(figure_path, "original_tiles_examples.png"), dpi=120)
plt.show()

# average colour of every hospital - if these numbers are very different between
# hospitals, a model can learn "which hospital" instead of "which clot type"
mean_colour = []
for hosp in sorted(tile_info["center_id"].unique()):
    ids = np.where(tile_info["center_id"].values == hosp)[0]
    m = tiles[ids].reshape(-1, 3).mean(axis=0)
    mean_colour.append({"center_id": hosp, "mean_R": m[0], "mean_G": m[1], "mean_B": m[2]})
mean_colour = pd.DataFrame(mean_colour).round(1)
print("average tile colour per hospital:")
print(mean_colour)
mean_colour.to_csv(os.path.join(out_path, "original_tiles_colour_per_hospital.csv"), index=False)


# %% CELL 5 - turn every tile into 1280 numbers with a FROZEN EfficientNetB0
# the backbone is not trained at all here. keras EfficientNet wants pixels 0-255.
backbone = keras.applications.EfficientNetB0(include_top=False, weights=WEIGHTS,
                                             input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), pooling="avg")
backbone.trainable = False

start_time = time.time()
feature_list = []
for start in range(0, len(tiles), BATCH_SIZE):
    batch = tiles[start:start + BATCH_SIZE].astype("float32")     # still 0-255, just as float
    feature_list.append(backbone.predict_on_batch(batch))
    done = start + len(batch)
    if (start // BATCH_SIZE) % 20 == 0:
        print("  ", done, "of", len(tiles), "tiles done -", round((time.time() - start_time) / 60, 1), "min")
features = np.concatenate(feature_list).astype(np.float32)
print("features:", features.shape, "- took", round((time.time() - start_time) / 60, 1), "min")

# save them so other notebooks can use them without doing this step again
np.save(os.path.join(out_path, "original_tiles_features.npy"), features)
tile_info.to_csv(os.path.join(out_path, "original_tiles_info.csv"), index=False)


# %% CELL 6 - helper functions (same metrics as the other notebooks)
def all_metrics(true, prob, name):
    true = np.array(true)
    prob = np.array(prob)
    pred = (prob >= 0.5).astype(int)
    result = {"level": name, "n": len(true)}
    result["accuracy"] = accuracy_score(true, pred)
    result["auc"] = roc_auc_score(true, prob) if len(set(true)) == 2 else float("nan")
    result["f1"] = f1_score(true, pred, zero_division=0)
    result["precision"] = precision_score(true, pred, zero_division=0)
    result["recall_laa"] = recall_score(true, pred, zero_division=0)
    result["recall_ce"] = recall_score(1 - true, 1 - pred, zero_division=0)   # how many CE we catch
    result["log_loss_balanced"] = balanced_log_loss(true, prob)
    return result


def balanced_log_loss(true, prob):
    # the Kaggle competition metric: log loss of the CE patients and log loss of the
    # LAA patients, then the average of the two. 0.693 = pure guessing, lower is better
    true = np.array(true)
    prob = np.clip(np.array(prob, dtype=float), 1e-15, 1 - 1e-15)
    if (true == 0).sum() == 0 or (true == 1).sum() == 0:
        return float("nan")
    ce_part = -np.log(1 - prob[true == 0]).mean()
    laa_part = -np.log(prob[true == 1]).mean()
    return (ce_part + laa_part) / 2


def patient_scores(info, tile_prob):
    # average the tile scores of every patient
    table = pd.DataFrame({"patient_id": info["patient_id"].values,
                          "true": info["y"].values,
                          "center_id": info["center_id"].values,
                          "prob_laa": tile_prob})
    table = table.groupby("patient_id").agg(true=("true", "first"),
                                            center_id=("center_id", "first"),
                                            prob_laa=("prob_laa", "mean"),
                                            tiles=("prob_laa", "size")).reset_index()
    return table


def fit_and_predict(train_ids, test_ids, c_value):
    # scale the features (using the training tiles only), fit, and score the test tiles
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_ids])
    x_test = scaler.transform(features[test_ids])
    clf = LogisticRegression(C=c_value, class_weight="balanced", max_iter=2000)
    clf.fit(x_train, tile_info["y"].values[train_ids])
    return clf.predict_proba(x_test)[:, 1]


def pick_c(train_ids, val_ids):
    # try every C, keep the one with the best PATIENT level AUC on the validation patients
    best_c = None
    best_auc = -1
    for c_value in C_VALUES:
        val_prob = fit_and_predict(train_ids, val_ids, c_value)
        val_table = patient_scores(tile_info.iloc[val_ids], val_prob)
        auc = roc_auc_score(val_table["true"], val_table["prob_laa"])
        print("     C =", c_value, "-> validation patient AUC", round(auc, 3))
        if auc > best_auc:
            best_auc = auc
            best_c = c_value
    return best_c, best_auc


def bootstrap_ci(table, rounds):
    # resample the PATIENTS many times to get a 95% interval
    rng = np.random.RandomState(SEED)
    true = table["true"].values
    prob = table["prob_laa"].values
    accs = []
    aucs = []
    for r in range(rounds):
        pick = rng.randint(0, len(true), len(true))
        if len(set(true[pick])) < 2:
            continue
        accs.append(accuracy_score(true[pick], (prob[pick] >= 0.5).astype(int)))
        aucs.append(roc_auc_score(true[pick], prob[pick]))
    return (np.percentile(accs, 2.5), np.percentile(accs, 97.5),
            np.percentile(aucs, 2.5), np.percentile(aucs, 97.5))


all_results = []
summary = {"model": MODEL_NAME, "quick_test": QUICK_TEST, "tiles": int(len(tiles)),
           "patients": int(tile_info["patient_id"].nunique())}


# %% CELL 7 - PART A: the SAME train / val / test patients as our main study
# this is the fair comparison with our normalised tiles: same patients, different tiles
if cache_folder is None:
    print("cache not found - PART A skipped")
else:
    split_patients = {}
    for split in ["train", "val", "test"]:
        info = pd.read_csv(os.path.join(cache_folder, split + "_info.csv"))
        split_patients[split] = set(info["patient_id"].astype(str))
    pid = tile_info["patient_id"].astype(str).values
    a_train = np.where(np.isin(pid, list(split_patients["train"])))[0]
    a_val = np.where(np.isin(pid, list(split_patients["val"])))[0]
    a_test = np.where(np.isin(pid, list(split_patients["test"])))[0]

    for name, ids in [("train", a_train), ("val", a_val), ("test", a_test)]:
        found = tile_info.iloc[ids]["patient_id"].nunique()
        print("PART A", name, "- patients in main study:", len(split_patients[name]),
              "| found in original tiles:", found, "| tiles:", len(ids))

    enough = True
    for ids in [a_train, a_val, a_test]:
        if len(ids) == 0 or tile_info.iloc[ids]["y"].nunique() < 2:
            enough = False
    if not enough:
        print("not enough matching patients for PART A (normal in a quick test) - skipped")
    else:
        print("  picking C on the validation patients:")
        a_c, a_val_auc = pick_c(a_train, a_val)
        print("  best C:", a_c, "| validation patient AUC:", round(a_val_auc, 3))

        a_prob = fit_and_predict(a_train, a_test, a_c)
        a_table = patient_scores(tile_info.iloc[a_test], a_prob)
        a_result = all_metrics(a_table["true"], a_table["prob_laa"], "PART A test patients (same as main study)")
        lo_acc, hi_acc, lo_auc, hi_auc = bootstrap_ci(a_table, BOOTSTRAP_ROUNDS)
        a_result["acc_ci"] = str(round(lo_acc, 3)) + " - " + str(round(hi_acc, 3))
        a_result["auc_ci"] = str(round(lo_auc, 3)) + " - " + str(round(hi_auc, 3))
        a_result["val_auc"] = a_val_auc
        all_results.append(a_result)

        print()
        print("PART A RESULT (test patients, used once):")
        for key in a_result:
            value = a_result[key]
            print("  ", key, ":", round(value, 3) if isinstance(value, float) else value)
        print("   confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(a_table["true"], (a_table["prob_laa"] >= 0.5).astype(int)))
        a_table.to_csv(os.path.join(out_path, "original_tiles_partA_patient_predictions.csv"), index=False)
        summary["part_a"] = {"best_c": a_c, "val_auc": float(a_val_auc), "test_accuracy": float(a_result["accuracy"]),
                             "test_auc": float(a_result["auc"]), "test_patients": int(len(a_table))}


# %% CELL 8 - PART B: cross validation by hospital on ALL the patients
# every round one hospital group is the test set, so the model is always tested on
# hospitals it has never seen. the group after it is used as validation to pick C.
centers = tile_info["center_id"].values
fold_rows = []
oof_tables = []
number_of_groups = len(HOSPITAL_GROUPS)

for g in range(number_of_groups):
    test_group = HOSPITAL_GROUPS[g]
    val_group = HOSPITAL_GROUPS[(g + 1) % number_of_groups]
    b_test = np.where(np.isin(centers, test_group))[0]
    b_val = np.where(np.isin(centers, val_group))[0]
    b_train = np.where(~np.isin(centers, test_group + val_group))[0]
    print("FOLD", g + 1, "- test hospitals", test_group, "| validation hospitals", val_group)

    if len(b_test) == 0 or len(b_val) == 0 or tile_info.iloc[b_test]["y"].nunique() < 2 \
            or tile_info.iloc[b_val]["y"].nunique() < 2:
        print("   not enough data in this fold - skipped")
        continue

    fold_c, fold_val_auc = pick_c(b_train, b_val)
    # now train again on train + validation hospitals with the chosen C, and score the test hospitals
    b_train_all = np.concatenate([b_train, b_val])
    fold_prob = fit_and_predict(b_train_all, b_test, fold_c)
    fold_table = patient_scores(tile_info.iloc[b_test], fold_prob)
    fold_table["fold"] = g + 1
    oof_tables.append(fold_table)

    fold_result = all_metrics(fold_table["true"], fold_table["prob_laa"], "fold " + str(g + 1))
    fold_rows.append({"fold": g + 1, "test_hospitals": str(test_group), "patients": len(fold_table),
                      "laa_patients": int(fold_table["true"].sum()), "best_c": str(fold_c),
                      "val_auc": fold_val_auc, "test_accuracy": fold_result["accuracy"],
                      "test_auc": fold_result["auc"], "test_log_loss": fold_result["log_loss_balanced"]})
    print("   best C", fold_c, "| test patients", len(fold_table), "| accuracy",
          round(fold_result["accuracy"], 3), "| AUC", round(fold_result["auc"], 3))
    print()

fold_table_all = pd.DataFrame(fold_rows)
print("RESULTS FOR EVERY FOLD:")
print(fold_table_all.round(3).to_string(index=False))
fold_table_all.to_csv(os.path.join(out_path, "original_tiles_partB_folds.csv"), index=False)

if len(oof_tables) > 0:
    oof = pd.concat(oof_tables).reset_index(drop=True)
    b_result = all_metrics(oof["true"], oof["prob_laa"], "PART B all folds together (hospital cross validation)")
    lo_acc, hi_acc, lo_auc, hi_auc = bootstrap_ci(oof, BOOTSTRAP_ROUNDS)
    b_result["acc_ci"] = str(round(lo_acc, 3)) + " - " + str(round(hi_acc, 3))
    b_result["auc_ci"] = str(round(lo_auc, 3)) + " - " + str(round(hi_auc, 3))
    b_result["mean_fold_auc"] = fold_table_all["test_auc"].mean()
    b_result["std_fold_auc"] = fold_table_all["test_auc"].std()
    all_results.append(b_result)

    print()
    print("PART B RESULT (every patient is tested once, by a model that never saw their hospital):")
    for key in b_result:
        value = b_result[key]
        print("  ", key, ":", round(value, 3) if isinstance(value, float) else value)
    print("   confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(oof["true"], (oof["prob_laa"] >= 0.5).astype(int)))
    print("   share of CE patients:", round(1 - oof["true"].mean(), 3),
          "(a model that always says CE would get this accuracy)")
    oof.to_csv(os.path.join(out_path, "original_tiles_partB_patient_predictions.csv"), index=False)
    summary["part_b"] = {"patients": int(len(oof)), "accuracy": float(b_result["accuracy"]),
                         "auc": float(b_result["auc"]), "auc_ci": b_result["auc_ci"],
                         "mean_fold_auc": float(b_result["mean_fold_auc"]),
                         "std_fold_auc": float(b_result["std_fold_auc"]),
                         "log_loss_balanced": float(b_result["log_loss_balanced"])}


# %% CELL 9 - plots and saving
if len(oof_tables) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # AUC of every fold
    axes[0].bar(fold_table_all["fold"].astype(str), fold_table_all["test_auc"], color="steelblue")
    axes[0].axhline(0.5, color="red", linestyle="--", label="guessing (0.5)")
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("fold (test hospital group)")
    axes[0].set_ylabel("patient level AUC")
    axes[0].set_title("Original tiles - AUC for every hospital fold")
    axes[0].legend()

    # ROC curve of all folds together
    fpr, tpr, thresholds = roc_curve(oof["true"], oof["prob_laa"])
    axes[1].plot(fpr, tpr, color="steelblue", label="AUC = " + str(round(b_result["auc"], 3)))
    axes[1].plot([0, 1], [0, 1], color="red", linestyle="--", label="guessing")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].set_title("Original tiles - ROC, all folds (" + str(len(oof)) + " patients)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(figure_path, "original_tiles_partB.png"), dpi=120)
    plt.show()

results_table = pd.DataFrame(all_results)
results_table.to_csv(os.path.join(out_path, "original_tiles_results.csv"), index=False)
with open(os.path.join(out_path, "original_tiles_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("FINAL TABLE:")
print(results_table.round(3).T)
print()
print("files saved in", out_path, ":")
for name in sorted(os.listdir(out_path)):
    print("  ", name)
print("all done")
