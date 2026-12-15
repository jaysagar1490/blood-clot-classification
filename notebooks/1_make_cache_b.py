# %% CELL 1 - settings
# ---------------------------------------------------------------
# MAKE CACHE B  (only needs to run once)
# Study B uses tiles cut from the ORIGINAL slides by the 2nd place
# Kaggle solution (Ilya Los, 2022). We did not make these tiles.
#   kaggle.com/code/ilyalos/2nd-place-solution-tiles-generation
#
# This notebook reads his tiles file and saves it in the SAME file
# format as our first cache (strip-ai-make-cache), so the training
# notebook can use it without changes:
#   train_images.npy  train_labels.npy  train_info.csv   (and val, test)
#
# The split is by PATIENT (70 / 15 / 15), so no patient is in two sets.
# ---------------------------------------------------------------
import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

SEED = 42
IMAGE_SIZE = 224
save_path = "/kaggle/working"

# images the 2nd place author removed (copied from his notebook, we need the same list
# so that our list of image ids is in the same order as his saved tiles)
BAD_IMAGE_IDS = ['5adc4c_0', '7b9aaa_0', 'bb06a5_0', 'e26a04_0', '280c26_0',
                 '4ae44b_0', '53e66f_0', '7c2c2f_0', '74a450_1']


# %% CELL 2 - find the input files
# add 2 things to this notebook (Add Input on the right side):
#   1. the OUTPUT of the notebook "2nd place solution - tiles generation"  (data_loaders.pkl)
#   2. the competition "Mayo Clinic - STRIP AI"                             (train.csv)
pickle_file = None
train_csv_file = None
for folder, subfolders, files in os.walk("/kaggle/input"):
    if "data_loaders.pkl" in files:
        pickle_file = os.path.join(folder, "data_loaders.pkl")
    if "train.csv" in files:
        # only take a train.csv that has the hospital column (the competition one)
        columns = pd.read_csv(os.path.join(folder, "train.csv"), nrows=2).columns
        if "center_id" in columns and "image_id" in columns:
            train_csv_file = os.path.join(folder, "train.csv")
    # do not walk inside the huge image folders of the competition, it is slow
    if "train.csv" in files and "other.csv" in files:
        for big in ["train", "test", "other"]:
            if big in subfolders:
                subfolders.remove(big)

print("tiles file:", pickle_file)
print("train.csv :", train_csv_file)
if pickle_file is None:
    raise SystemExit("data_loaders.pkl NOT FOUND - add the output of the 2nd place tiles notebook as input")
if train_csv_file is None:
    raise SystemExit("train.csv NOT FOUND - add the Mayo Clinic STRIP AI competition as input")


# %% CELL 3 - load the tiles and work out which patient every tile belongs to
start_time = time.time()
with open(pickle_file, "rb") as f:
    saved = pickle.load(f)
image_crops = saved[0]        # one list of tiles (PIL images) for every slide image
print("tiles file loaded in", round(time.time() - start_time), "seconds")

# his notebook reads train.csv, removes the bad images, and saves the tiles in that order
train_csv = pd.read_csv(train_csv_file)
train_csv = train_csv[~train_csv["image_id"].isin(BAD_IMAGE_IDS)].reset_index(drop=True)
print("slide images in tiles file:", len(image_crops), "| rows in train.csv:", len(train_csv))
if len(train_csv) != len(image_crops):
    raise SystemExit("ERROR: the two numbers above are different - the order cannot be trusted, stop here")

tile_rows = []
tile_list = []
for i in range(len(train_csv)):
    number = 0
    for crop in image_crops[i]:
        arr = np.array(crop.convert("RGB"))
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            continue      # should not happen, but skip anything with a strange size
        tile_list.append(arr)
        tile_rows.append({"path": train_csv["image_id"][i] + "_tile" + str(number),
                          "patient_id": train_csv["patient_id"][i],
                          "label": train_csv["label"][i],
                          "center_id": int(train_csv["center_id"][i]),
                          "image_id": train_csv["image_id"][i]})
        number = number + 1

tiles = np.array(tile_list, dtype=np.uint8)
tile_info = pd.DataFrame(tile_rows)
del tile_list, image_crops, saved
print("tiles:", tiles.shape, "| patients:", tile_info["patient_id"].nunique())


# %% CELL 4 - split the PATIENTS into train / val / test (70 / 15 / 15)
patients = tile_info.drop_duplicates("patient_id")[["patient_id", "label", "center_id"]].reset_index(drop=True)

# every patient must have only one label, otherwise something is wrong
labels_per_patient = tile_info.groupby("patient_id")["label"].nunique()
if labels_per_patient.max() > 1:
    raise SystemExit("ERROR: a patient has two different labels")

# first take 70% for training, then cut the other 30% in half for val and test.
# stratify = keep the same share of CE and LAA in every set
train_patients, rest_patients = train_test_split(patients, test_size=0.30, random_state=SEED,
                                                 stratify=patients["label"])
val_patients, test_patients = train_test_split(rest_patients, test_size=0.50, random_state=SEED,
                                               stratify=rest_patients["label"])

split_of_patient = {}
for pid in train_patients["patient_id"]:
    split_of_patient[pid] = "train"
for pid in val_patients["patient_id"]:
    split_of_patient[pid] = "val"
for pid in test_patients["patient_id"]:
    split_of_patient[pid] = "test"
tile_info["split"] = tile_info["patient_id"].map(split_of_patient)

# check that no patient is in two sets
train_set = set(train_patients["patient_id"])
val_set = set(val_patients["patient_id"])
test_set = set(test_patients["patient_id"])
print("patients in two sets (must be 0):", len(train_set & val_set) + len(train_set & test_set) + len(val_set & test_set))

summary_rows = []
for split in ["train", "val", "test"]:
    part = tile_info[tile_info["split"] == split]
    part_patients = part.drop_duplicates("patient_id")
    summary_rows.append({"split": split,
                         "patients": len(part_patients),
                         "CE_patients": int((part_patients["label"] == "CE").sum()),
                         "LAA_patients": int((part_patients["label"] == "LAA").sum()),
                         "tiles": len(part),
                         "CE_tiles": int((part["label"] == "CE").sum()),
                         "LAA_tiles": int((part["label"] == "LAA").sum()),
                         "hospitals": part["center_id"].nunique()})
split_summary = pd.DataFrame(summary_rows)
print()
print(split_summary.to_string(index=False))
split_summary.to_csv(os.path.join(save_path, "split_summary.csv"), index=False)

print()
print("patients per hospital in every set:")
print(pd.crosstab(tile_info.drop_duplicates("patient_id")["center_id"],
                  tile_info.drop_duplicates("patient_id")["split"])[["train", "val", "test"]])


# %% CELL 5 - save the files (same names and format as the first cache)
for split in ["train", "val", "test"]:
    ids = np.where(tile_info["split"].values == split)[0]
    images = tiles[ids]
    info = tile_info.iloc[ids].reset_index(drop=True)

    # label: CE = 0, LAA = 1
    labels = (info["label"] == "LAA").astype(np.uint8).values

    np.save(os.path.join(save_path, split + "_images.npy"), images)
    np.save(os.path.join(save_path, split + "_labels.npy"), labels)
    info[["path", "patient_id", "label", "center_id", "image_id"]].to_csv(
        os.path.join(save_path, split + "_info.csv"), index=False)
    print(split, "saved:", images.shape, "- CE:", int((labels == 0).sum()), "LAA:", int((labels == 1).sum()))

# a small picture of some training tiles so we can see what the model will look at
fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
train_ids = np.where(tile_info["split"].values == "train")[0]
rng = np.random.RandomState(SEED)
row = 0
for label in ["CE", "LAA"]:
    ids = train_ids[tile_info["label"].values[train_ids] == label]
    picks = rng.choice(ids, 8, replace=False)
    for col in range(8):
        axes[row][col].imshow(tiles[picks[col]])
        axes[row][col].set_title(label + " | hosp " + str(tile_info["center_id"][picks[col]]), fontsize=8)
        axes[row][col].axis("off")
    row = row + 1
plt.suptitle("Study B training tiles (cut from the original slides, 2nd place solution tiles)")
plt.tight_layout()
plt.savefig(os.path.join(save_path, "study_b_example_tiles.png"), dpi=120)
plt.show()

print()
print("files saved:")
for name in sorted(os.listdir(save_path)):
    size_mb = os.path.getsize(os.path.join(save_path, name)) / 1024 / 1024
    print("  ", name, "-", round(size_mb, 1), "MB")
print("all done")
