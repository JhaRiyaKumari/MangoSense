# MangoSense

**MangoSense: A Precision Agriculture Framework for Data-Driven Yield Prediction Using XGBoost**

MangoSense is a Banganapalli mango yield-prediction project using multi-source agricultural features and an XGBoost regression pipeline. The repository contains the processed dataset, trained XGBoost model, feature-engineering code, prediction scripts, training scripts, and result figures.

## What is included

- `Models/` – committed model files used by the prediction demo.
- `Datasets/Processed/` – processed MangoSense datasets used by the project.
- `Training/` – feature engineering and model-training/benchmarking scripts.
- `Prediction/` – command-line prediction scripts.
- `Results/` – evaluation results and paper figures.
- `run_demo.py` – one-command reproducibility check using a fixed orchard input.
- `run_tree_image_demo.py` – runs the included tree photographs through the image-to-yield prediction pipeline.
- `Datasets/Raw/my_tree_photos/` – the project tree photographs used to verify the image-based prediction workflow.
- `requirements.txt` – Python package versions used for the reproducibility environment.

## Key Model Results

- **Primary Proposed Model**: XGBoost Regressor
- **Dataset Size**: 26,000 multi-modal records across 20 commercial districts
- **R² Score**: 0.9844 (98.44% yield variance explained)
- **Mean Absolute Error (MAE)**: 0.2115 Tonnes/Hectare (~211.5 kg/ha)
- **Overall Model Accuracy**: 97.89%
- **Tolerance Precision (±10% Band)**: 99.28% of test samples
- **Yield Tier Classification F1-Score**: 0.9603

## Run the verified prediction demo

### 1. Clone the repository

```bash
git clone https://github.com/JhaRiyaKumari/MangoSense.git
cd MangoSense
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the reproducibility check

```bash
python run_demo.py
```

The script loads `Models/mangosense_xgboost_anganapalli.pkl`, applies the same feature-engineering functions used by the project, and prints a deterministic mango-yield prediction in tonnes/ha and kg/tree.

## Example output

```text
MangoSense reproducibility check
---------------------------------
Model: Models/mangosense_xgboost_anganapalli.pkl
Input district: CHITTOOR, Andhra Pradesh
Predicted yield: ... tonnes/ha
Predicted yield: ... kg/tree
```

The exact numeric result depends on the committed model and dependency environment. The demo is intended as a quick verification that the repository can load the model and execute the prediction pipeline.

## Run the tree-image prediction demo

The repository includes the project tree photographs under `Datasets/Raw/my_tree_photos/`. From the repository root, run:

```bash
python run_tree_image_demo.py
```

The pipeline scans the included photographs, extracts image-derived canopy-health indicators such as visual health and disease severity, combines those indicators with the orchard/environmental features used by the committed XGBoost model, and prints the estimated mango yield in tonnes/ha and kg/tree. The included photographs also contain the GPS Map Camera location information used by the project workflow.

For the current included image set, the verified run processes **93 tree photographs** and produces a yield prediction from the aggregated image-derived health features.

> **Reproducibility note:** live reverse-geocoding/weather services may be queried when internet access is available. The prediction pipeline has fallback values so the demonstration can still run without those services.

## Re-training

The main training script is `Training/train_mangosense.py`. It reads:

`Datasets/Processed/mangosense_anganapalli_dataset.csv`

and trains the XGBoost regression pipeline. The training script uses a 20,000/6,000 train-test split and 5-fold cross-validation on the training set, matching the project documentation.

Run it from the repository root:

```bash
python Training/train_mangosense.py
```

## Notes on large files

The stacking-ensemble pickle was intentionally not committed because it is about 161 MB and is unnecessarily large for a normal GitHub repository. The included `Datasets/Raw/my_tree_photos/` folder contains the project tree photographs because they are part of the image-to-yield demonstration. Other large raw image folders are excluded. The stacking-ensemble pickle is also excluded because it is about 161 MB.

## Project output

The primary prediction target is mango yield in tonnes per hectare. The repository also converts the predicted hectare-level yield to kg/tree using orchard tree density.
