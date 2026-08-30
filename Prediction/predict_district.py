# Prediction/predict_district.py
import sys
import os
import joblib
import pandas as pd

# Add parent directory to sys.path so feature_engineering can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Training.feature_engineering import engineer_features

def predict_for_district(target_district):
    dataset_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
    model_path = 'Models/mangosense_xgboost_anganapalli.pkl'

    if not os.path.exists(dataset_path):
        print(f"Error: Dataset '{dataset_path}' not found!")
        return
    if not os.path.exists(model_path):
        print(f"Error: Model '{model_path}' not found! Run 'python Training/train_mangosense.py' first.")
        return

    # Load dataset & model
    df = pd.read_csv(dataset_path)
    model = joblib.load(model_path)

    # Standardize district search
    target_district_clean = target_district.strip().upper()
    df_dist = df[df['District'].str.upper() == target_district_clean]

    if len(df_dist) == 0:
        print(f"\n[!] District '{target_district}' not found in dataset.")
        available = list(df['District'].str.upper().unique())
        print(f"Available Districts in Dataset: {', '.join(available)}\n")
        return

    # Automatically extract feature averages for the requested district
    cat_cols = ['State', 'District', 'Soil_Type', 'Irrigation_Method']
    num_cols = [c for c in df.columns if c not in cat_cols + ['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety']]

    # Build district feature vector from dataset averages
    district_sample = {
        'State': df_dist['State'].iloc[0],
        'District': df_dist['District'].iloc[0],
        'Soil_Type': df_dist['Soil_Type'].mode()[0],
        'Irrigation_Method': df_dist['Irrigation_Method'].mode()[0]
    }

    for col in num_cols:
        district_sample[col] = float(df_dist[col].mean())

    # Apply Feature Engineering
    df_raw = pd.DataFrame([district_sample])
    df_eng = engineer_features(df_raw)

    # Model Prediction
    pred_ha = model.predict(df_eng)[0]
    tree_density = district_sample['Tree_Density_Per_Ha']
    pred_kg_tree = (pred_ha * 1000) / tree_density

    print("\n========================================================")
    print(f"   AUTOMATED YIELD PREDICTION FOR {target_district_clean} DISTRICT   ")
    print("========================================================")
    print(f" State                 : {district_sample['State']}")
    print(f" District              : {district_sample['District']}")
    print(f" Mango Variety         : Banganapalli")
    print(f" Dominant Soil Type    : {district_sample['Soil_Type']} (pH {district_sample['Soil_pH']:.2f})")
    print(f" Avg Rainfall / Temp   : {district_sample['Rainfall_mm']:.1f} mm | {district_sample['Max_Temp_C']:.1f}°C")
    print(f" Avg Satellite NDVI    : {district_sample['NDVI_Satellite_Index']:.3f}")
    print(f" Avg Soil Nitrogen     : {district_sample['Nitrogen_kg_ha']:.1f} kg/ha")
    print(f" Avg Soil Potassium    : {district_sample['Potassium_kg_ha']:.1f} kg/ha")
    print("--------------------------------------------------------")
    print(f" PREDICTED YIELD (Ha)  : {pred_ha:.2f} Tonnes / Hectare")
    print(f" PREDICTED YIELD/TREE  : {pred_kg_tree:.2f} Kg / Tree")
    print("========================================================\n")


if __name__ == "__main__":
    # Get district name from command line argument or prompt user
    if len(sys.argv) > 1:
        search_district = sys.argv[1]
    else:
        search_district = input("Enter District Name (e.g. ELURU, CHITTOOR, ANANTAPUR): ")
    
    predict_for_district(search_district)