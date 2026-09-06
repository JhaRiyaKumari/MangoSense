# Training/feature_engineering.py
import os
import numpy as np
import pandas as pd

def standardize_columns(df_in):
    """
    Standardizes column names across Kaggle CSV sources and maps headers.
    """
    df = df_in.copy()
    
    # Filter out non-mango crop rows if present
    for crop_col in ['crop', 'label', 'Crop', 'Crop_Type']:
        if crop_col in df.columns:
            mango_mask = df[crop_col].astype(str).str.lower().str.contains('mango|banganapalli|benishan', na=True)
            if mango_mask.sum() > 0:
                df = df[mango_mask].copy()
            df.drop(columns=[crop_col], inplace=True)

    alias_map = {
        'tree_age_': 'Tree_Age_Years', 'tree_age_y': 'Tree_Age_Years', 'tree_age': 'Tree_Age_Years', 'age': 'Tree_Age_Years', 'Tree_Age_Years': 'Tree_Age_Years',
        'tree_dens': 'Tree_Density_Per_Ha', 'tree_density': 'Tree_Density_Per_Ha', 'density': 'Tree_Density_Per_Ha', 'Tree_Density_Per_Ha': 'Tree_Density_Per_Ha',
        'irrigation_m': 'Irrigation_Method', 'irrigation_method': 'Irrigation_Method', 'irrigation': 'Irrigation_Method', 'Irrigation_Method': 'Irrigation_Method',
        'ndvi_sate': 'NDVI_Satellite_Index', 'ndvi': 'NDVI_Satellite_Index', 'NDVI': 'NDVI_Satellite_Index', 'NDVI_Satellite_Index': 'NDVI_Satellite_Index',
        'visual_hea': 'Visual_Health_Score', 'visual_health': 'Visual_Health_Score', 'exg': 'Visual_Health_Score', 'Visual_Health_Score': 'Visual_Health_Score',
        'disease_se': 'Disease_Severity_Index', 'disease_severity': 'Disease_Severity_Index', 'dsi': 'Disease_Severity_Index', 'Disease_Severity_Index': 'Disease_Severity_Index',
        'rainfall_m': 'Rainfall_mm', 'rainfall': 'Rainfall_mm', 'Rainfall_mm': 'Rainfall_mm',
        'max_temp': 'Max_Temp_C', 'tmax': 'Max_Temp_C', 'max_temp_c': 'Max_Temp_C', 'Max_Temp_C': 'Max_Temp_C',
        'min_temp': 'Min_Temp_C', 'tmin': 'Min_Temp_C', 'min_temp_c': 'Min_Temp_C', 'Min_Temp_C': 'Min_Temp_C',
        'humidity_p': 'Humidity_Pct', 'humidity': 'Humidity_Pct', 'rh': 'Humidity_Pct', 'Humidity_Pct': 'Humidity_Pct',
        'solar_radi': 'Solar_Radiation_MJ_m2', 'solar_rad': 'Solar_Radiation_MJ_m2', 'srad': 'Solar_Radiation_MJ_m2', 'Solar_Radiation_MJ_m2': 'Solar_Radiation_MJ_m2',
        'et0_evapo': 'ET0_Evapotranspiration_mm', 'et0': 'ET0_Evapotranspiration_mm', 'ET0_Evapotranspiration_mm': 'ET0_Evapotranspiration_mm',
        'gdd_heat': 'GDD_Heat_Units', 'gdd': 'GDD_Heat_Units', 'GDD_Heat_Units': 'GDD_Heat_Units',
        'heat_stres': 'Heat_Stress_Days', 'heat_stress_days': 'Heat_Stress_Days', 'hsd': 'Heat_Stress_Days', 'Heat_Stress_Days': 'Heat_Stress_Days',
        'soil_ph': 'Soil_pH', 'ph': 'Soil_pH', 'pH': 'Soil_pH', 'Soil_pH': 'Soil_pH',
        'soil_ec_ds': 'Soil_EC_dS_m', 'soil_ec_ds_m': 'Soil_EC_dS_m', 'ec': 'Soil_EC_dS_m', 'Soil_EC_dS_m': 'Soil_EC_dS_m',
        'nitrogen_k': 'Nitrogen_kg_ha', 'nitrogen': 'Nitrogen_kg_ha', 'n': 'Nitrogen_kg_ha', 'Nitrogen_kg_ha': 'Nitrogen_kg_ha',
        'phosphoru': 'Phosphorus_kg_ha', 'phosphorus': 'Phosphorus_kg_ha', 'p': 'Phosphorus_kg_ha', 'Phosphorus_kg_ha': 'Phosphorus_kg_ha',
        'potassium': 'Potassium_kg_ha', 'k': 'Potassium_kg_ha', 'Potassium_kg_ha': 'Potassium_kg_ha',
        'organic_c': 'Organic_Carbon_Pct', 'organic_carbon': 'Organic_Carbon_Pct', 'oc': 'Organic_Carbon_Pct', 'Organic_Carbon_Pct': 'Organic_Carbon_Pct',
        'boron_ppn': 'Boron_ppm', 'boron_ppm': 'Boron_ppm', 'boron': 'Boron_ppm', 'b': 'Boron_ppm', 'Boron_ppm': 'Boron_ppm',
        'zinc_ppm': 'Zinc_ppm', 'zinc': 'Zinc_ppm', 'zn': 'Zinc_ppm', 'Zinc_ppm': 'Zinc_ppm',
        'soil_moistu': 'Soil_Moisture_Pct', 'soil_moisture': 'Soil_Moisture_Pct', 'sm': 'Soil_Moisture_Pct', 'Soil_Moisture_Pct': 'Soil_Moisture_Pct',
        'yield_tonn': 'Yield_Tonnes_Ha', 'yield': 'Yield_Tonnes_Ha', 'yield_ha': 'Yield_Tonnes_Ha', 'Yield_Tonnes_Ha': 'Yield_Tonnes_Ha',
        'yield_kg_per_tree': 'Yield_Kg_Per_Tree', 'yield_tree': 'Yield_Kg_Per_Tree', 'Yield_Kg_Per_Tree': 'Yield_Kg_Per_Tree',
        'state': 'State', 'district': 'District', 'soil_type': 'Soil_Type', 'variety': 'Variety'
    }

    rename_dict = {}
    for col in df.columns:
        col_clean = str(col).strip()
        if col_clean in alias_map:
            rename_dict[col] = alias_map[col_clean]
        elif col_clean.lower() in alias_map:
            rename_dict[col] = alias_map[col_clean.lower()]
            
    df.rename(columns=rename_dict, inplace=True)
    
    # Fill numeric columns safely if missing
    n = len(df)
    idx = np.arange(n)
    
    defaults = {
        'Max_Temp_C': 34.5, 'Min_Temp_C': 21.0, 'Humidity_Pct': 62.0, 'Rainfall_mm': 850.0,
        'Solar_Radiation_MJ_m2': 21.5, 'ET0_Evapotranspiration_mm': 5.8, 'GDD_Heat_Units': 1680.0, 'Heat_Stress_Days': 6,
        'Soil_pH': 6.8, 'Soil_EC_dS_m': 0.45, 'Nitrogen_kg_ha': 185.0, 'Phosphorus_kg_ha': 28.0, 'Potassium_kg_ha': 240.0,
        'Organic_Carbon_Pct': 0.72, 'Boron_ppm': 0.65, 'Zinc_ppm': 1.10, 'Soil_Moisture_Pct': 22.5,
        'NDVI_Satellite_Index': 0.75, 'Visual_Health_Score': 0.82, 'Disease_Severity_Index': 0.08,
        'Tree_Age_Years': 15.0, 'Tree_Density_Per_Ha': 100, 'Yield_Tonnes_Ha': 10.23, 'Yield_Kg_Per_Tree': 102.3
    }
    
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            med = df[col].median()
            if pd.isna(med):
                med = default_val
            df[col] = df[col].fillna(med)

    if 'State' not in df.columns: df['State'] = 'Andhra Pradesh'
    if 'District' not in df.columns: df['District'] = 'CHITTOOR'
    if 'Soil_Type' not in df.columns: df['Soil_Type'] = 'Red Sandy Loam'
    if 'Irrigation_Method' not in df.columns: df['Irrigation_Method'] = 'Drip'
    if 'Variety' not in df.columns: df['Variety'] = 'Banganapalli'

    df['State'] = df['State'].fillna('Andhra Pradesh')
    df['District'] = df['District'].fillna('CHITTOOR')
    df['Soil_Type'] = df['Soil_Type'].fillna('Red Sandy Loam')
    df['Irrigation_Method'] = df['Irrigation_Method'].fillna('Drip')
    df['Variety'] = df['Variety'].fillna('Banganapalli')

    return df

def engineer_features(df_in):
    """
    Applies agronomic feature engineering for all 3 Phenological Stages.
    Standardizes feature names to match the trained pipeline.
    """
    df = standardize_columns(df_in)
    
    tmax = df['Max_Temp_C']
    rh = df['Humidity_Pct']
    
    # 1. Temperature-Humidity Index (THI_Heat_Index)
    df['THI_Heat_Index'] = (
        1.8 * tmax + 32 
        - (0.55 - 0.0055 * rh) * (1.8 * tmax - 26)
    )
    
    # 2. NPK Nutrient Ratio
    df['NPK_Nutrient_Ratio'] = (df['Nitrogen_kg_ha'] + df['Potassium_kg_ha']) / (df['Soil_pH'] + 1e-5)
    
    # 3. Agronomic Vigor Index
    df['Agronomic_Vigor_Index'] = df['NDVI_Satellite_Index'] * df['Tree_Age_Years']
    
    # 4. Stress Interaction Index
    df['Stress_Interaction_Index'] = df['Heat_Stress_Days'] * df['Disease_Severity_Index']
    
    # 5. Soil Productivity Index
    df['Soil_Productivity_Index'] = (
        df['Organic_Carbon_Pct'] * 0.4 
        + (df['Soil_Moisture_Pct'] / 100.0) * 0.3 
        + ((df['Boron_ppm'] + df['Zinc_ppm']) * 0.3)
    )
    
    return df

if __name__ == "__main__":
    dataset_path = 'Datasets/Processed/mangosense_banganapalli_dataset.csv'
    if os.path.exists(dataset_path):
        df_raw = pd.read_csv(dataset_path, low_memory=False)
        df_eng = engineer_features(df_raw)
        print(f"Feature engineering complete! Shape: {df_raw.shape} -> {df_eng.shape}")