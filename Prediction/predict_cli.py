import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import pandas as pd
from Training.feature_engineering import engineer_features
def predict_yield(sample):
    model = joblib.load('Models/mangosense_xgboost_anganapalli.pkl')
    
    df_raw = pd.DataFrame([sample])
    df_eng = engineer_features(df_raw) # Automatically applies engineered features
    
    pred_ha = model.predict(df_eng)[0]
    pred_kg_tree = (pred_ha * 1000) / sample['Tree_Density_Per_Ha']
    
    print("\n========================================================")
    print("   MANGOSENSE ADVANCED BANGANAPALLI YIELD PREDICTION    ")
    print("========================================================")
    print(f" Variety               : Banganapalli")
    print(f" State / District      : {sample['State']} / {sample['District']}")
    print(f" Soil Type / pH        : {sample['Soil_Type']} / {sample['Soil_pH']}")
    print(f" Tree Age / Spacing    : {sample['Tree_Age_Years']} Yrs / {sample['Tree_Density_Per_Ha']} Trees/Ha")
    print(f" Irrigation Method     : {sample['Irrigation_Method']}")
    print(f" Satellite NDVI        : {sample['NDVI_Satellite_Index']}")
    print(f" Disease Severity Index: {sample['Disease_Severity_Index']}")
    print("--------------------------------------------------------")
    print(f" Engineered Heat Index : {df_eng['THI_Heat_Index'].values[0]:.2f}")
    print(f" NPK Nutrient Balance  : {df_eng['NPK_Nutrient_Balance'].values[0]:.2f}")
    print("--------------------------------------------------------")
    print(f" PREDICTED YIELD (Ha)  : {pred_ha:.2f} Tonnes / Hectare")
    print(f" PREDICTED YIELD/TREE  : {pred_kg_tree:.2f} Kg / Tree")
    print("========================================================\n")

if __name__ == "__main__":
    orchard_sample = {
        'State': 'Andhra Pradesh',
        'District': 'CHITTOOR',
        'Soil_Type': 'Red Sandy Loam',
        'Tree_Age_Years': 16,
        'Tree_Density_Per_Ha': 100,
        'Irrigation_Method': 'Drip',
        'NDVI_Satellite_Index': 0.78,
        'Visual_Health_Score': 0.85,
        'Disease_Severity_Index': 0.10,
        'Rainfall_mm': 860.0,
        'Max_Temp_C': 34.5,
        'Min_Temp_C': 16.5,
        'Humidity_Pct': 62.0,
        'Solar_Radiation_MJ_m2': 21.5,
        'ET0_Evapotranspiration_mm': 5.2,
        'GDD_Heat_Units': 1680.0,
        'Heat_Stress_Days': 6,
        'Soil_pH': 6.8,
        'Soil_EC_dS_m': 0.45,
        'Nitrogen_kg_ha': 225.0,
        'Phosphorus_kg_ha': 38.0,
        'Potassium_kg_ha': 260.0,
        'Organic_Carbon_Pct': 0.72,
        'Boron_ppm': 0.85,
        'Zinc_ppm': 1.25,
        'Soil_Moisture_Pct': 24.5
    }
    
    predict_yield(orchard_sample)