"""MangoSense tree-image-to-yield reproducibility demo.

Run from the repository root:
    python run_tree_image_demo.py

The included tree photographs are scanned for image-derived canopy-health
features. Those image-derived features are combined with the orchard and
environmental features used by the committed XGBoost model, and the model
returns the estimated mango yield in tonnes/ha and kg/tree.

The script uses the existing project prediction pipeline in
Prediction/predict_tree_batch.py, so the demo and the documented prediction
path use the same implementation.
"""
from pathlib import Path
from Prediction.predict_tree_batch import predict_yield_from_tree_batch

ROOT = Path(__file__).resolve().parent
IMAGE_FOLDER = ROOT / "Datasets" / "Raw" / "my_tree_photos"


def main():
    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(f"Tree-photo folder not found: {IMAGE_FOLDER}")

    print("MangoSense tree-image prediction demo")
    print("--------------------------------------")
    print(f"Photos: {IMAGE_FOLDER.relative_to(ROOT)}")
    print("The prediction pipeline will scan the included tree photographs and")
    print("use the image-derived canopy-health features in the XGBoost prediction.")
    print()
    predict_yield_from_tree_batch(str(IMAGE_FOLDER))


if __name__ == "__main__":
    main()
