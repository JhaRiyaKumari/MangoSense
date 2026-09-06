# Prediction/predict_district.py
import sys
import os
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from Training.feature_engineering import engineer_features
except ImportError:
    from feature_engineering import engineer_features

def predict_for_district(target_district):
    dataset_path = 'Datasets/Processed/mangosense_banganapalli_dataset.csv'
    model_path = 'Models/mangosense_xgboost_banganapalli.pkl'

    if not os.path.exists(dataset_path):
        print(f"Error: Dataset '{dataset_path}' not found!")
        return
    if not os.path.exists(model_path):
        print(f"Error: Model '{model_path}' not found! Run 'python Training/train_mangosense.py' first.")
        return

    df = pd.read_csv(dataset_path, low_memory=False)
    model = joblib.load(model_path)

    target_district_clean = target_district.strip().upper()
    
    if 'District' in df.columns:
        df_dist = df[df['District'].astype(str).str.upper() == target_district_clean]
    else:
        df_dist = pd.DataFrame()

    if len(df_dist) == 0:
        print(f"\n[!] District '{target_district}' not found in dataset.")
        if 'District' in df.columns:
            available = list(df['District'].astype(str).str.upper().unique())
            print(f"Available Districts in Dataset: {', '.join(available)}\n")
        return

    num_cols = df_dist.select_dtypes(include=[np.number]).columns.tolist()
    drop_targets = ['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety', 'Orchard_ID']
    num_cols = [c for c in num_cols if c not in drop_targets]

    district_sample = {
        'State': df_dist['State'].iloc[0] if 'State' in df_dist.columns else 'Andhra Pradesh',
        'District': df_dist['District'].iloc[0] if 'District' in df_dist.columns else target_district_clean,
        'Soil_Type': df_dist['Soil_Type'].mode()[0] if 'Soil_Type' in df_dist.columns else 'Red Sandy Loam',
        'Irrigation_Method': df_dist['Irrigation_Method'].mode()[0] if 'Irrigation_Method' in df_dist.columns else 'Drip'
    }

    for col in num_cols:
        district_sample[col] = float(df_dist[col].mean())

    df_raw = pd.DataFrame([district_sample])
    df_eng = engineer_features(df_raw)

    pred_ha = float(model.predict(df_eng)[0])
    tree_density = district_sample.get('Tree_Density_Per_Ha', 100.0)
    pred_kg_tree = (pred_ha * 1000.0) / tree_density

    print("\n========================================================")
    print(f"   AUTOMATED YIELD PREDICTION FOR {target_district_clean} DISTRICT   ")
    print("========================================================")
    print(f" State                 : {district_sample['State']}")
    print(f" District              : {district_sample['District']}")
    print(f" Mango Variety         : Banganapalli")
    print(f" Dominant Soil Type    : {district_sample['Soil_Type']} (pH {district_sample.get('Soil_pH', 6.8):.2f})")
    print(f" Avg Rainfall / Temp   : {district_sample.get('Rainfall_mm', 850.0):.1f} mm | {district_sample.get('Max_Temp_C', 34.5):.1f}°C")
    print(f" Avg Satellite NDVI    : {district_sample.get('NDVI_Satellite_Index', 0.75):.3f}")
    print(f" Avg Soil Nitrogen     : {district_sample.get('Nitrogen_kg_ha', 185.0):.1f} kg/ha")
    print(f" Avg Soil Potassium    : {district_sample.get('Potassium_kg_ha', 240.0):.1f} kg/ha")
    print("--------------------------------------------------------")
    print(f" PREDICTED YIELD (Ha)  : {pred_ha:.2f} Tonnes / Hectare")
    print(f" PREDICTED YIELD/TREE  : {pred_kg_tree:.2f} Kg / Tree")
    print("========================================================\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        search_district = sys.argv[1]
    else:
        search_district = input("Enter District Name (e.g. ELURU, CHITTOOR, ANANTAPUR): ")
        if not search_district.strip():
            search_district = "CHITTOOR"
    
    predict_for_district(search_district)