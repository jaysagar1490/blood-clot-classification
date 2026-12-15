# Deep Learning-Based Blood Clot Classification in Ischaemic Stroke Patients Using Histopathology Images

Final year project, BSc (Hons) Computer Science, University of West London.
Author: Jay Sagar (34114476). Supervisor: Dr. Yanling Hao.

The project classifies the origin of stroke blood clots, cardioembolic (CE) or large artery
atherosclerosis (LAA), from histopathology image tiles of the Mayo Clinic STRIP-AI dataset.
It uses transfer learning (ResNet50 and EfficientNetB4), Grad-CAM++ heatmaps, Monte Carlo
Dropout uncertainty and a local Streamlit application.

## Results (93 unseen test patients)

| Model | Patient AUC (95% CI) | Log loss |
|---|---|---|
| Final model: ResNet50, frozen backbone, 50 epochs | 0.622 (0.488 to 0.744) | 0.678 |

The full results, including the runs that did not work, are in the project report.

## Folder structure

```
app/
  app.py                     Streamlit application
  test_app.py                automated tests (pytest)
  .streamlit/config.toml     colours of the app
  model/
    resnet50_settings.json   settings of the trained model
    reference_tiles/         5 test tiles and their Kaggle probabilities
    resnet50.keras           trained model (download from Releases, see below)
notebooks/
  1_make_cache_b.py               prepares the Study B tiles and the patient split
  2_quick_check_original_tiles.py quick check with frozen features (hospital cross-validation)
  3_train_and_evaluate.py         training, evaluation, Grad-CAM++ and MC Dropout
requirements.txt
```

The notebooks were run on Kaggle with a T4 GPU. Each training run was saved as a Kaggle
notebook version (user jaysagarr: strip-ai-make-cache-b, strip-ai-original-tiles and
strip-ai-train-v6), which keeps the code, settings, logs and outputs of every run.

## Data

The data is not included in this repository. It comes from the Mayo Clinic STRIP AI
competition on Kaggle: https://www.kaggle.com/competitions/mayo-clinic-strip-ai

Study B uses tiles cut from the original slides by the second-place solution (Ilya Los, 2022):
https://www.kaggle.com/code/ilyalos/2nd-place-solution-tiles-generation

## Running the application

1. Download `resnet50.keras` from the Releases page of this repository and put it in `app/model/`.
2. Install the packages (Python 3.11 or newer):

```
pip install -r requirements.txt
```

3. Start the app from the `app` folder:

```
cd app
streamlit run app.py
```

The app opens in the browser at http://localhost:8501. It works offline on a laptop CPU.

## Running the tests

From the `app` folder:

```
python -m pytest test_app.py -v -s
```

The tests check the background refusal, the preprocessing, MC Dropout, the Grad-CAM++ heatmap,
the prediction time and that the app gives the same probabilities as the trained model on Kaggle.
The tests that need the model are skipped if `resnet50.keras` is not in `app/model/`.

## Note

This is a research prototype for a university project. It is not a medical device and must not
be used for clinical decisions.
