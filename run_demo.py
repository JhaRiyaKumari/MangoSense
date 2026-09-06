"""MangoSense reproducibility demo.

Run from the repository root:
    python run_demo.py

This loads the committed XGBoost pipeline and makes one deterministic
Banganapalli mango-yield prediction from a sample orchard record.
"""
from pathlib import Path
import joblib
import pandas as pd
from Training.feature_engineering import engineer_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Models" / "mangosense_xgboost_banganapalli.pkl"

SAMPLE = {
    "State": "Andhra Pradesh",
    "District": "CHITTOOR",
    "Soil_Type": "Red Sandy Loam",
    "Tree_Age_Years": 16,
    "Tree_Density_Per_Ha": 100,
    "Irrigation_Method": "Drip",
    "NDVI_Satellite_Index": 0.78,
    "Visual_Health_Score": 0.85,
    "Disease_Severity_Index": 0.10,
    "Rainfall_mm": 860.0,
    "Max_Temp_C": 34.5,
    "Min_Temp_C": 16.5,
    "Humidity_Pct": 62.0,
    "Solar_Radiation_MJ_m2": 21.5,
    "ET0_Evapotranspiration_mm": 5.2,
    "GDD_Heat_Units": 1680.0,
    "Heat_Stress_Days": 6,
    "Soil_pH": 6.8,
    "Soil_EC_dS_m": 0.45,
    "Nitrogen_kg_ha": 225.0,
    "Phosphorus_kg_ha": 38.0,
    "Potassium_kg_ha": 260.0,
    "Organic_Carbon_Pct": 0.72,
    "Boron_ppm": 0.85,
    "Zinc_ppm": 1.25,
    "Soil_Moisture_Pct": 24.5,
}


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    raw = pd.DataFrame([SAMPLE])
    engineered = engineer_features(raw)
    predicted_t_ha = float(model.predict(engineered)[0])
    predicted_kg_tree = predicted_t_ha * 1000.0 / SAMPLE["Tree_Density_Per_Ha"]

    print("MangoSense reproducibility check")
    print("---------------------------------")
    print(f"Model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Input district: {SAMPLE['District']}, {SAMPLE['State']}")
    print(f"Predicted yield: {predicted_t_ha:.2f} tonnes/ha")
    print(f"Predicted yield: {predicted_kg_tree:.2f} kg/tree")


if __name__ == "__main__":
    main()