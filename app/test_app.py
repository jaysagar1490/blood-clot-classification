# test_app.py - automated tests for the clot classifier app (app.py)
#
# put this file in the same folder as app.py and run, from that folder:
#     python -m pytest test_app.py -v -s
#
# the tests at the bottom need the real model in the "model" folder
# (model/resnet50.keras, model/resnet50_settings.json, model/reference_tiles/).
# if the model is not there, those tests are skipped, not failed.

import os
import ast
import time
import numpy as np
import pandas as pd
from PIL import Image
import pytest

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
APP_FILE = os.path.join(APP_FOLDER, "app.py")
MODEL_FOLDER = os.path.join(APP_FOLDER, "model")
MODEL_FILE = os.path.join(MODEL_FOLDER, "resnet50.keras")


# ---------------------------------------------------------------
# app.py also draws the web page when it runs, and that only works inside
# streamlit. so here we only take the settings and the functions out of
# app.py (everything before the "page" part starts) and run those.
# ---------------------------------------------------------------
def load_app_functions():
    f = open(APP_FILE, encoding="utf-8")
    source = f.read()
    f.close()
    tree = ast.parse(source)

    keep = []
    for node in tree.body:
        # the page starts with st.title(...), stop there
        if isinstance(node, ast.Expr) and "st.title" in ast.unparse(node):
            break
        # imports, settings (like MC_PASSES = 30) and functions are kept.
        # other lines like st.set_page_config(...) are left out
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef)):
            keep.append(node)

    namespace = {"__file__": APP_FILE, "__name__": "app_for_tests"}
    code = compile(ast.Module(body=keep, type_ignores=[]), APP_FILE, "exec")
    exec(code, namespace)
    return namespace


app = load_app_functions()


# ---------------------------------------------------------------
# tests that do not need the model
# ---------------------------------------------------------------
def test_white_tile_is_refused():
    # a tile that is 100% white must be above the refusal limit (90%)
    tile = np.full((224, 224, 3), 255, dtype=np.uint8)
    background = app["background_percent"](tile)
    print("white tile background:", background, "%")
    assert background == 100.0
    assert background > app["BACKGROUND_REFUSE"]


def test_tissue_tile_is_accepted():
    # a tile full of tissue-like colours should have almost no background
    rng = np.random.default_rng(0)
    tile = rng.integers(60, 200, size=(224, 224, 3)).astype(np.uint8)
    background = app["background_percent"](tile)
    print("tissue tile background:", background, "%")
    assert background < app["BACKGROUND_WARNING"]


def test_partly_white_tile_gets_warning_but_no_refusal():
    # 60% white: above the warning limit (50%) but below the refusal limit (90%)
    rng = np.random.default_rng(1)
    tile = rng.integers(60, 200, size=(224, 224, 3)).astype(np.uint8)
    white_columns = int(224 * 0.6)
    tile[:, :white_columns, :] = 255
    background = app["background_percent"](tile)
    print("partly white tile background:", round(background, 1), "%")
    assert background > app["BACKGROUND_WARNING"]
    assert background < app["BACKGROUND_REFUSE"]


def test_preprocessing_matches_keras():
    # our own ResNet50 preprocessing must give the same numbers as the keras one
    import keras
    rng = np.random.default_rng(2)
    images = rng.integers(0, 256, size=(2, 224, 224, 3)).astype(np.uint8)
    ours = np.array(app["prepare_images"](images, "resnet50"))
    theirs = keras.applications.resnet50.preprocess_input(images.astype("float32").copy())
    biggest_difference = float(np.abs(ours - np.array(theirs)).max())
    print("largest difference to keras preprocess_input:", biggest_difference)
    assert biggest_difference < 1e-3


def test_load_tile_makes_rgb_224(tmp_path):
    # a greyscale image and an image with transparency must both become 224x224 RGB
    grey_file = str(tmp_path / "grey.png")
    rgba_file = str(tmp_path / "rgba.png")
    Image.new("L", (300, 300), 128).save(grey_file)
    Image.new("RGBA", (300, 300), (200, 100, 150, 128)).save(rgba_file)
    for file in [grey_file, rgba_file]:
        tile = app["load_tile"](file, 224)
        assert tile.shape == (224, 224, 3)
        assert tile.dtype == np.uint8


def test_mc_dropout_without_dropout_gives_normal_prediction():
    # with a dropout rate of 0 every pass must give exactly the normal prediction
    rng = np.random.default_rng(3)
    features = rng.random((1, 2048)).astype("float32")
    weights = (rng.random((2048, 1)) - 0.5).astype("float32") * 0.01
    bias = np.array([0.1], dtype="float32")
    mean, std, all_probs = app["mc_dropout_predict"](features, weights, bias, 30, 0.0)
    expected = float(1 / (1 + np.exp(-(features @ weights + bias)[0, 0])))
    print("normal prediction:", round(expected, 6), "| MC mean:", round(mean, 6), "| MC std:", std)
    assert len(all_probs) == 30
    assert abs(mean - expected) < 1e-5
    assert std < 1e-6


def test_mc_dropout_gives_30_probabilities():
    # with dropout 0.3 the 30 passes must all be probabilities and must not all be the same
    rng = np.random.default_rng(4)
    features = rng.random((1, 2048)).astype("float32")
    weights = (rng.random((2048, 1)) - 0.5).astype("float32") * 0.01
    bias = np.array([0.0], dtype="float32")
    mean, std, all_probs = app["mc_dropout_predict"](features, weights, bias, 30, 0.3)
    print("MC mean:", round(mean, 4), "| MC std:", round(std, 4))
    assert len(all_probs) == 30
    assert all_probs.min() >= 0 and all_probs.max() <= 1
    assert std > 0


def test_entropy_and_uncertainty_label():
    # 50/50 is the most unsure (1 bit), a very sure prediction is close to 0
    assert abs(app["binary_entropy"](0.5) - 1.0) < 1e-6
    assert app["binary_entropy"](0.999) < 0.02
    assert app["uncertainty_label"](app["binary_entropy"](0.5)) == "High"
    assert app["uncertainty_label"](app["binary_entropy"](0.99)) == "Low"


# ---------------------------------------------------------------
# tests that need the real model
# ---------------------------------------------------------------
needs_model = pytest.mark.skipif(not os.path.exists(MODEL_FILE),
                                 reason="model/resnet50.keras not found")


@pytest.fixture(scope="module")
def loaded():
    # load_everything() returns model, settings, feature_model, weights, bias, grad_model
    return app["load_everything"]()


def predict_one(loaded, tile):
    # the same steps the app runs when Run prediction is pressed
    model, settings, feature_model, weights, bias, grad_model = loaded
    x = app["prepare_images"](tile[np.newaxis], settings["model_name"])
    prob_laa = float(model(x, training=False).numpy()[0][0])
    features = feature_model(x, training=False).numpy()
    mc = app["mc_dropout_predict"](features, weights, bias, app["MC_PASSES"],
                                    settings["dropout_rate"])
    cam = app["gradcam_plus_plus"](tile, grad_model, settings["model_name"])
    return prob_laa, mc, cam


@needs_model
def test_reference_tiles_match_kaggle(loaded):
    # the app must give the same probability as the trained model on Kaggle
    settings = loaded[1]
    folder = os.path.join(MODEL_FOLDER, "reference_tiles")
    reference = pd.read_csv(os.path.join(folder, settings["model_name"] + "_reference.csv"))
    largest = 0.0
    for i in range(len(reference)):
        name = reference["file"].iloc[i]
        kaggle_prob = float(reference["prob_laa"].iloc[i])
        tile = app["load_tile"](os.path.join(folder, name), settings["image_size"])
        app_prob = predict_one(loaded, tile)[0]
        difference = abs(app_prob - kaggle_prob)
        largest = max(largest, difference)
        print(name, "| Kaggle:", round(kaggle_prob, 6), "| app:", round(app_prob, 6),
              "| difference:", difference)
    print("largest difference over", len(reference), "tiles:", largest)
    assert largest < 1e-5


@needs_model
def test_gradcam_heatmap_is_valid(loaded):
    # the heatmap must be the 7x7 grid of the last conv layer, scaled from 0 to 1
    settings = loaded[1]
    folder = os.path.join(MODEL_FOLDER, "reference_tiles")
    tile = app["load_tile"](os.path.join(folder, "ref_0.png"), settings["image_size"])
    cam = predict_one(loaded, tile)[2]
    print("heatmap shape:", cam.shape, "| min:", round(float(cam.min()), 3),
          "| max:", round(float(cam.max()), 3))
    assert cam.shape == (7, 7)
    assert cam.min() >= 0 and cam.max() <= 1.0 + 1e-6


@needs_model
def test_prediction_time_on_cpu(loaded):
    # NFR2: the whole prediction step (probability, 30 MC Dropout passes and
    # the Grad-CAM++ heatmap) should run in a few seconds on a laptop CPU
    settings = loaded[1]
    folder = os.path.join(MODEL_FOLDER, "reference_tiles")
    tile = app["load_tile"](os.path.join(folder, "ref_0.png"), settings["image_size"])
    predict_one(loaded, tile)    # first run is slower (warm-up), not counted
    times = []
    for i in range(10):
        start = time.perf_counter()
        predict_one(loaded, tile)
        times.append(time.perf_counter() - start)
    print("prediction time over 10 runs: mean", round(float(np.mean(times)), 3),
          "s | slowest", round(float(np.max(times)), 3), "s")
    assert np.mean(times) < 5.0
