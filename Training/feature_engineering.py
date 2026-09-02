# Training/feature_engineering.py
import os
import numpy as np
import pandas as pd

def engineer_features(df):
    """
    Applies agronomic feature engineering for all 3 Phenological Stages.
    """
    df = df.copy()
    
    # 1. Flowering Stage (Jan-Feb)
    df['THI_Heat_Index'] = (
        1.8 * df['Max_Temp_C'] + 32 
        - (0.55 - 0.0055 * df['Humidity_Pct']) * (1.8 * df['Max_Temp_C'] - 26)
    )
    df['Flowering_Night_Cooling_Index'] = np.where((df['Min_Temp_C'] >= 12.0) & (df['Min_Temp_C'] <= 20.0), 1.0, 0.65)
    df['Flowering_Fungal_Risk_Index'] = (df['Humidity_Pct'] / 100.0) * df['Disease_Severity_Index']
    
    # 2. Fruit Set Stage (Mar-Apr)
    df['FruitSet_Boron_Retention_Index'] = (df['Boron_ppm'] * df['Soil_Moisture_Pct']) / (df['Soil_pH'] + 1e-5)
    df['NPK_Nutrient_Balance'] = (df['Nitrogen_kg_ha'] + df['Potassium_kg_ha']) / (df['Soil_pH'] + 1e-5)
    
    # 3. Pulp Maturity Stage (May-June)
    df['Maturity_Heat_Stress_Penalty'] = df['Heat_Stress_Days'] * df['Disease_Severity_Index']
    df['Agronomic_Age_Vigor'] = df['NDVI_Satellite_Index'] * df['Tree_Age_Years']
    df['Soil_Productivity_Index'] = (
        df['Organic_Carbon_Pct'] * 0.4 
        + (df['Soil_Moisture_Pct'] / 100.0) * 0.3 
        + ((df['Boron_ppm'] + df['Zinc_ppm']) * 0.3)
    )
    
    return df

if __name__ == "__main__":
    dataset_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
    if os.path.exists(dataset_path):
        df_raw = pd.read_csv(dataset_path)
        df_eng = engineer_features(df_raw)
        print(f"Feature engineering complete! Total feature columns: {len(df_eng.columns)}")