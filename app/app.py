# app.py - Stroke clot classifier (CE vs LAA) - research prototype
# run it with:   streamlit run app.py
#
# final model = ResNet50 with the backbone frozen (Kaggle version 4, run "C_resnet_frozen")
#
# the model files must be in a folder called "model" next to this file:
#   model/resnet50.keras
#   model/resnet50_settings.json
#   model/reference_tiles/   (optional - example tiles to try, with resnet50_reference.csv)

import os
import json
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st

# switch off oneDNN before tensorflow is imported. on my laptop it made the
# first prediction hang, and switching it off fixed it (results are the same)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf
import keras

# ---------------------------------------------------------------
# settings
# ---------------------------------------------------------------
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(APP_FOLDER, "model")
MODEL_NAME = "resnet50"     # the final model (was efficientnetb4 before)
MC_PASSES = 30               # same as in the training notebook
CONFIDENCE_WARNING = 0.70    # below this we tell the user to get a specialist review
BACKGROUND_WARNING = 50      # % of white background above which the tile is flagged
BACKGROUND_REFUSE = 90       # % of white background above which the app gives no prediction at all
SEED = 42
ACCENT = "#8B1E2D"            # same dark red as in .streamlit/config.toml

st.set_page_config(page_title="Stroke Clot Classifier", layout="wide")


# ---------------------------------------------------------------
# load the model once (streamlit keeps it in memory after that)
# ---------------------------------------------------------------
@st.cache_resource
def load_everything():
    model_file = os.path.join(MODEL_FOLDER, MODEL_NAME + ".keras")
    settings_file = os.path.join(MODEL_FOLDER, MODEL_NAME + "_settings.json")

    model = keras.models.load_model(model_file)

    f = open(settings_file)
    settings = json.load(f)
    f.close()

    # for MC Dropout: model that stops at the pooling layer, and the weights of the last layer
    feature_model = keras.Model(model.input, model.get_layer("gap").output)
    weights, bias = model.get_layer("output").get_weights()

    # for Grad-CAM++: model that gives the last conv layer AND the prediction
    last_conv = settings["last_conv_layer"]
    grad_model = keras.Model(model.inputs, [model.get_layer(last_conv).output, model.output])

    return model, settings, feature_model, weights, bias, grad_model


# ---------------------------------------------------------------
# the same steps as in the training notebook
# ---------------------------------------------------------------
def prepare_images(images, model_name):
    # images come in as 0-255 RGB (same function as in the notebook)
    x = tf.cast(images, tf.float32)
    if model_name == "resnet50":
        x = x[..., ::-1]
        x = x - tf.constant([103.939, 116.779, 123.68])
    return x


def load_tile(file, image_size):
    # open the tile, make it RGB and resize to 224x224 like the tile cache
    img = Image.open(file).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BILINEAR)
    return np.array(img).astype("uint8")


def mc_dropout_predict(features, weights, bias, n_passes, rate):
    # predict 30 times with random dropout on the pooled features
    rng = np.random.default_rng(SEED)
    keep = 1 - rate
    all_probs = []
    for p in range(n_passes):
        mask = rng.random(features.shape) < keep
        dropped = features * mask / keep
        logits = dropped @ weights + bias
        probs = 1 / (1 + np.exp(-logits[:, 0]))
        all_probs.append(probs)
    all_probs = np.array(all_probs)
    return float(all_probs.mean()), float(all_probs.std()), all_probs[:, 0]


def gradcam_plus_plus(image_uint8, grad_model, model_name):
    x = prepare_images(image_uint8[np.newaxis], model_name)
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
    return cam


def overlay(image_uint8, cam):
    # make the small heatmap the same size as the image and colour it
    size = image_uint8.shape[0]
    cam_big = tf.image.resize(cam[..., np.newaxis], (size, size)).numpy()[..., 0]
    colours = plt.cm.jet(cam_big)[..., :3]
    mixed = 0.6 * (image_uint8 / 255.0) + 0.4 * colours
    return np.clip(mixed, 0, 1)


def background_percent(tile):
    # same rule as the tile cleaning: a pixel is white background if R, G and B are all above 220
    white = (tile[:, :, 0] > 220) & (tile[:, :, 1] > 220) & (tile[:, :, 2] > 220)
    return float(white.mean() * 100)


def binary_entropy(p):
    # predictive entropy in bits: 0 = completely sure, 1 = completely unsure (50/50)
    p = min(max(p, 1e-7), 1 - 1e-7)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def uncertainty_label(entropy):
    if entropy < 0.5:
        return "Low"
    elif entropy < 0.9:
        return "Moderate"
    else:
        return "High"


# ---------------------------------------------------------------
# page
# ---------------------------------------------------------------
st.title("Stroke Clot Classifier")
st.write("Predicts whether a histopathology tile of an ischaemic stroke clot is **CE** (cardioembolic) "
         "or **LAA** (large artery atherosclerosis). It also shows how stable the prediction is "
         "(MC Dropout) and which parts of the tile the model relied on (Grad-CAM++).")

# check the model files are there before doing anything
if not os.path.exists(os.path.join(MODEL_FOLDER, MODEL_NAME + ".keras")):
    st.warning("Model file not found. Put " + MODEL_NAME + ".keras and " + MODEL_NAME +
               "_settings.json in this folder: " + MODEL_FOLDER)
    st.stop()

with st.spinner("Loading the model (first time only)..."):
    model, settings, feature_model, weights, bias, grad_model = load_everything()

image_size = settings["image_size"]
dropout_rate = settings["dropout_rate"]

# sidebar with information about the model
st.sidebar.header("Model details")
st.sidebar.write("Backbone: **ResNet50** (ImageNet weights, frozen)")
st.sidebar.write("Training run: " + settings.get("run_name", "-") + ", best epoch " +
                 str(settings.get("best_epoch", "-")))
st.sidebar.write("Input size: " + str(image_size) + " x " + str(image_size) + " pixels")
st.sidebar.write("MC Dropout passes: " + str(MC_PASSES))
st.sidebar.write("Low confidence warning: below " + str(int(CONFIDENCE_WARNING * 100)) + "%")
st.sidebar.write("Trained with TensorFlow " + settings["tensorflow"] + " and Keras " + settings["keras"])
st.sidebar.divider()
st.sidebar.caption("Data: Mayo Clinic STRIP AI (Kaggle). The data was split by patient, so the "
                   "test patients were never seen in training.")


# choose a tile: upload one, or use one of the example tiles
example_folder = os.path.join(MODEL_FOLDER, "reference_tiles")
example_files = []
if os.path.exists(example_folder):
    for name in sorted(os.listdir(example_folder)):
        if name.lower().endswith(".png"):
            example_files.append(name)

st.subheader("1. Choose a tile")
options = ["Upload a tile"]
if len(example_files) > 0:
    options.append("Use an example tile")
choice = st.radio("Image source", options, horizontal=True)

tile = None
if choice == "Upload a tile":
    uploaded = st.file_uploader("Upload a tile (PNG, JPG or TIF)",
                                type=["png", "jpg", "jpeg", "tif", "tiff"])
    if uploaded is not None:
        try:
            tile = load_tile(uploaded, image_size)
        except Exception as error:
            st.error("Could not read this file as an image: " + str(error))
else:
    picked = st.selectbox("Example tile", example_files)
    tile = load_tile(os.path.join(example_folder, picked), image_size)

if tile is None:
    st.info("Upload a tile to get a prediction.")
    st.stop()

# a name for the tile that is selected now, so we know if the saved result belongs to it
if choice == "Upload a tile":
    source_name = uploaded.name
    tile_key = "upload:" + uploaded.name + ":" + str(uploaded.size)
else:
    source_name = picked
    tile_key = "example:" + picked

st.image(tile, width=200, caption="Selected tile")

# input check before anything is predicted: tiles that are almost all white background
# have too little clot tissue to classify, so they are refused (no prediction is given)
tile_background = background_percent(tile)
if tile_background > BACKGROUND_REFUSE:
    st.error("This tile is " + str(round(tile_background, 1)) + "% white background, so there is not "
             "enough clot tissue to classify. No prediction is given. Please choose a tile that "
             "shows more tissue.")
    st.stop()

run_clicked = st.button("Run prediction", type="primary")

# ---------------------------------------------------------------
# prediction - only when the button is pressed. the result is kept in
# st.session_state so clicking a tab or the download button does not run it again
# ---------------------------------------------------------------
if run_clicked:
    with st.spinner("Running the model..."):
        x = prepare_images(tile[np.newaxis], settings["model_name"])
        # call the models directly instead of model.predict(). predict() starts extra worker threads,
        # and inside streamlit on Windows that can sometimes freeze the app. for one tile this is the same result.
        prob_laa = float(model(x, training=False).numpy()[0][0])
        features = feature_model(x, training=False).numpy()
        mc_mean, mc_std, mc_all = mc_dropout_predict(features, weights, bias, MC_PASSES, dropout_rate)
    with st.spinner("Making the Grad-CAM++ heatmap..."):
        cam = gradcam_plus_plus(tile, grad_model, settings["model_name"])

    st.session_state["result"] = {
        "key": tile_key,
        "prob_laa": prob_laa,
        "mc_mean": mc_mean,
        "mc_std": mc_std,
        "mc_all": mc_all,
        "cam": cam,
    }

result = st.session_state.get("result")
if result is None or result["key"] != tile_key:
    st.info("Press Run prediction to classify this tile.")
    st.stop()

# take the saved numbers back out
prob_laa = result["prob_laa"]
mc_mean = result["mc_mean"]
mc_std = result["mc_std"]
mc_all = result["mc_all"]
cam = result["cam"]

if prob_laa >= settings["threshold"]:
    predicted = settings["label_1"]
    confidence = prob_laa
else:
    predicted = settings["label_0"]
    confidence = 1 - prob_laa

if predicted == "LAA":
    full_name = "Large artery atherosclerosis"
else:
    full_name = "Cardioembolic"

# input quality check - how much of the tile is white background
# (the final model was trained with the background filter switched off, max_background = 100,
#  so we just flag tiles that are more than half background)
background = background_percent(tile)

# uncertainty numbers from the 30 MC Dropout passes
interval_low = float(np.percentile(mc_all, 2.5))
interval_high = float(np.percentile(mc_all, 97.5))
entropy = binary_entropy(mc_mean)
uncertainty = uncertainty_label(entropy)

st.subheader("2. Result")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Input tile**")
    st.image(tile, width="stretch")
with col2:
    st.markdown("**Grad-CAM++ heatmap**")
    st.image(overlay(tile, cam), width="stretch")
    st.caption("Red areas had the most influence on the prediction. Blue areas had the least.")
with col3:
    st.metric("Predicted clot origin", predicted)
    st.caption(full_name)
    st.metric("Confidence", str(round(confidence * 100, 1)) + "%")
    st.write("Uncertainty: **" + uncertainty + "**")

    if confidence < CONFIDENCE_WARNING:
        st.warning("Low confidence (below " + str(int(CONFIDENCE_WARNING * 100)) +
                   "%). Specialist review recommended.")
    else:
        st.info("Confidence is above " + str(int(CONFIDENCE_WARNING * 100)) +
                "%, but the result still needs checking by a specialist.")

    if background > BACKGROUND_WARNING:
        st.warning("Tile quality: " + str(round(background, 1)) + "% of this tile is white background "
                   "(more than " + str(BACKGROUND_WARNING) + "%). There is little clot tissue to look at, "
                   "so this prediction is less reliable.")

# the detail goes in tabs so the main result stays short
tab1, tab2, tab3 = st.tabs(["Uncertainty", "Details", "How to read the results"])

with tab1:
    st.write("Mean probability of LAA over " + str(MC_PASSES) + " passes: " + str(round(mc_mean, 3)) +
             " (standard deviation " + str(round(mc_std, 3)) + ")")
    st.write("95% interval: " + str(round(interval_low, 3)) + " to " + str(round(interval_high, 3)))
    st.write("Predictive entropy: " + str(round(entropy, 3)) + " bits (0 = certain, 1 = a 50/50 guess)")

    # spread of the 30 MC Dropout predictions
    fig, ax = plt.subplots(figsize=(4.5, 1.8))
    ax.hist(mc_all, bins=15, range=(0, 1), color=ACCENT)
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.text(0.51, ax.get_ylim()[1] * 0.9, "cut-off 0.5", color="gray", fontsize=8)
    ax.set_xlabel("Probability of LAA in each of the " + str(MC_PASSES) + " passes", fontsize=9)
    ax.set_ylabel("Number of passes", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, width="content")   # keep the chart at its own size, not stretched
    plt.close(fig)

with tab2:
    st.write("Probability of LAA: " + str(round(prob_laa, 3)) +
             "  |  Probability of CE: " + str(round(1 - prob_laa, 3)))
    st.write("Cut-off: " + str(settings["threshold"]) + " (LAA if the probability of LAA is at least this)")
    st.write("White background in the tile: " + str(round(background, 1)) + "%")

    # if this is one of the example tiles, show what kaggle predicted for it (reproducibility check)
    if choice == "Use an example tile":
        ref_csv = os.path.join(example_folder, settings["model_name"] + "_reference.csv")
        if os.path.exists(ref_csv):
            reference = pd.read_csv(ref_csv)
            row = reference[reference["file"] == picked]
            if len(row) == 1:
                kaggle_prob = float(row["prob_laa"].iloc[0])
                difference = abs(kaggle_prob - prob_laa)
                st.write("Reproducibility check: Kaggle P(LAA) = " + str(round(kaggle_prob, 6)) +
                         ", app P(LAA) = " + str(round(prob_laa, 6)) +
                         ", difference = " + str(round(difference, 6)))

    # download a small report of this prediction (for traceability)
    report = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "file": source_name,
        "model": settings["model_name"],
        "run": settings.get("run_name", ""),
        "tensorflow": settings["tensorflow"],
        "keras": settings["keras"],
        "prediction": predicted,
        "p_laa": round(prob_laa, 6),
        "confidence": round(confidence, 6),
        "mc_passes": MC_PASSES,
        "mc_mean_p_laa": round(mc_mean, 6),
        "mc_std": round(mc_std, 6),
        "mc_95_interval": [round(interval_low, 6), round(interval_high, 6)],
        "predictive_entropy_bits": round(entropy, 6),
        "uncertainty": uncertainty,
        "background_percent": round(background, 2),
        "low_confidence_warning": confidence < CONFIDENCE_WARNING,
        "note": "Research prototype - not for clinical use",
    }
    st.download_button("Download prediction report (JSON)", json.dumps(report, indent=2),
                       file_name="prediction_" + os.path.splitext(source_name)[0] + ".json",
                       mime="application/json")

with tab3:
    st.markdown(
        "**Prediction and confidence.** The model gives the probability that the clot is LAA. "
        "At 0.5 or above the prediction is LAA, below 0.5 it is CE. Confidence is the probability of the "
        "predicted class. A high confidence does **not** mean the prediction is correct. On the test "
        "tiles, 876 of 1,305 predictions (67%) were below 70% confidence. Tiles above 70% confidence were "
        "right 63% of the time and tiles below it 56% of the time, so confidence helps a little but "
        "many confident predictions are still wrong.\n\n"
        "**MC Dropout (Gal and Ghahramani, 2016).** Dropout is kept switched on and the prediction is "
        "repeated " + str(MC_PASSES) + " times. The spread of these predictions (standard deviation and "
        "95% interval) and the predictive entropy show how stable the prediction is. Entropy is 0 for a "
        "completely certain prediction and 1 bit for a 50/50 guess. Below 0.5 bits is shown as low "
        "uncertainty, 0.5 to 0.9 as moderate and above 0.9 as high.\n\n"
        "**Grad-CAM++ (Chattopadhay et al., 2018).** The heatmap shows which parts of the tile had the "
        "most influence on the prediction. It shows where the model looked, not why, and it does not prove "
        "the model used medically meaningful features. Hotspots at the corners or edges of the tile are "
        "often an artefact of the last convolutional layer.\n\n"
        "**Tile quality.** A tile that is mostly white background has very little clot tissue in it, "
        "so the model has less to go on and the prediction is less reliable. The app flags tiles that "
        "are more than " + str(BACKGROUND_WARNING) + "% background, and gives no prediction at all for tiles "
        "that are more than " + str(BACKGROUND_REFUSE) + "% background."
    )

# footer
st.divider()
st.caption("Jay Sagar  |  BSc (Hons) Computer Science final year project  |  University of West London  |  2026")
