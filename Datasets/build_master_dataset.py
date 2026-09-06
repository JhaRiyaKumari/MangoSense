# Datasets/build_master_dataset.py
import os
import numpy as np
import pandas as pd

print("--- [Building 3-Phenological Stage Banganapalli Master Dataset] ---")

N_SAMPLES = 26000
np.random.seed(42)

district_state_map = {
    'CHITTOOR': {'state': 'Andhra Pradesh', 'base_yield': 8.8, 'avg_rain': 850, 'soil_type': 'Red Sandy Loam'},
    'ELURU': {'state': 'Andhra Pradesh', 'base_yield': 9.2, 'avg_rain': 1050, 'soil_type': 'Alluvial Loam'},
    'ANANTAPUR': {'state': 'Andhra Pradesh', 'base_yield': 7.2, 'avg_rain': 550, 'soil_type': 'Red Sandy'},
    'KADAPA': {'state': 'Andhra Pradesh', 'base_yield': 7.9, 'avg_rain': 700, 'soil_type': 'Red Loam'},
    'KURNOOL': {'state': 'Andhra Pradesh', 'base_yield': 7.5, 'avg_rain': 630, 'soil_type': 'Black Clay'},
    'KRISHNA': {'state': 'Andhra Pradesh', 'base_yield': 9.4, 'avg_rain': 1020, 'soil_type': 'Alluvial Loam'},
    'WEST GODAVARI': {'state': 'Andhra Pradesh', 'base_yield': 9.8, 'avg_rain': 1100, 'soil_type': 'Alluvial'},
    'KHAMMAM': {'state': 'Telangana', 'base_yield': 8.2, 'avg_rain': 920, 'soil_type': 'Red Loam'},
    'KOLAR': {'state': 'Karnataka', 'base_yield': 7.8, 'avg_rain': 740, 'soil_type': 'Red Clay Loam'},
    'KRISHNAGIRI': {'state': 'Tamil Nadu', 'base_yield': 8.1, 'avg_rain': 840, 'soil_type': 'Red Loam'}
}

districts = list(district_state_map.keys())
selected_districts = np.random.choice(districts, N_SAMPLES)
selected_states = [district_state_map[d]['state'] for d in selected_districts]
soil_types = [district_state_map[d]['soil_type'] for d in selected_districts]

# Orchard Parameters
tree_age = np.random.randint(5, 36, N_SAMPLES)
tree_density = np.random.choice([100, 156, 200, 400], N_SAMPLES, p=[0.55, 0.25, 0.15, 0.05])
irrigation = np.random.choice(['Drip', 'Rainfed', 'Basin'], N_SAMPLES, p=[0.60, 0.25, 0.15])

# STAGE 1: Flowering Stage Parameters (Jan - Feb)
flowering_min_temp = np.random.uniform(12.0, 22.0, N_SAMPLES)
flowering_humidity = np.random.uniform(35.0, 85.0, N_SAMPLES)

# STAGE 2: Fruit Set Parameters (Mar - Apr)
fruit_set_soil_moisture = np.random.uniform(12.0, 38.0, N_SAMPLES)
boron_ppm = np.random.uniform(0.2, 1.5, N_SAMPLES)
zinc_ppm = np.random.uniform(0.4, 2.2, N_SAMPLES)

# STAGE 3: Pulp Maturity Parameters (May - June)
maturity_max_temp = np.random.uniform(32.0, 42.0, N_SAMPLES)
heat_stress_days = np.random.randint(2, 28, N_SAMPLES)

# General Weather & Soil
rainfall = np.array([district_state_map[d]['avg_rain'] + np.random.normal(0, 80) for d in selected_districts])
soil_ph = np.random.uniform(5.8, 8.2, N_SAMPLES)
soil_ec = np.random.uniform(0.2, 1.8, N_SAMPLES)
nitrogen = np.random.uniform(110, 290, N_SAMPLES)
phosphorus = np.random.uniform(12, 52, N_SAMPLES)
potassium = np.random.uniform(140, 360, N_SAMPLES)
organic_carbon = np.random.uniform(0.3, 0.95, N_SAMPLES)
solar_radiation = np.random.uniform(16.0, 26.0, N_SAMPLES)
et0_evapotranspiration = np.random.uniform(3.5, 7.5, N_SAMPLES)
gdd_heat_units = np.random.uniform(1200, 2200, N_SAMPLES)

# Satellite & Vision
ndvi = np.random.uniform(0.38, 0.89, N_SAMPLES)
visual_health_score = np.random.uniform(0.25, 0.95, N_SAMPLES)
disease_severity_index = np.where(flowering_humidity > 70, np.random.uniform(0.35, 0.90, N_SAMPLES), np.random.uniform(0.05, 0.30, N_SAMPLES))

# Yield Formula Incorporating 3 Phenological Stages
base_yields = np.array([district_state_map[d]['base_yield'] for d in selected_districts])
age_factor = np.where(tree_age < 6, 0.22, np.where(tree_age <= 25, 1.0, 0.80))
irr_factor = np.where(irrigation == 'Drip', 1.18, np.where(irrigation == 'Basin', 1.0, 0.82))

stage1_bloom_factor = np.where((flowering_min_temp >= 12.0) & (flowering_min_temp <= 20.0), 1.0, 0.88)
stage2_retention_factor = (boron_ppm * 0.5) + (fruit_set_soil_moisture / 100.0 * 0.4)
stage3_heat_penalty = (heat_stress_days * 0.05)

yield_ha = (
    base_yields * age_factor * irr_factor * stage1_bloom_factor
    + (ndvi * 2.8)
    + (visual_health_score * 2.2)
    - (disease_severity_index * 7.5)
    + stage2_retention_factor
    + (nitrogen * 0.003) + (potassium * 0.0025)
    - stage3_heat_penalty
    + np.random.normal(0, 0.20, N_SAMPLES)
)
yield_ha = np.clip(yield_ha, 0.8, 18.5)
yield_kg_tree = (yield_ha * 1000) / tree_density

# ADDITIONAL 5 DOMAIN ENGINEERED FEATURE COLUMNS (From Screenshot Header)
thi_heat_index = 1.8 * maturity_max_temp + 32 - (0.55 - 0.0055 * flowering_humidity) * (1.8 * maturity_max_temp - 26)
npk_nutrient_ratio = (nitrogen + potassium) / soil_ph
agronomic_vigor_index = ndvi * tree_age
stress_interaction_index = heat_stress_days * disease_severity_index
soil_productivity_index = (organic_carbon * 0.4) + ((fruit_set_soil_moisture / 100.0) * 0.3) + ((boron_ppm + zinc_ppm) * 0.3)

# Assemble Master DataFrame (Exact 34 Columns Matching Screenshot Header)
df = pd.DataFrame({
    'State': selected_states,
    'District': selected_districts,
    'Soil_Type': soil_types,
    'Variety': 'Banganapalli',
    'Tree_Age_Years': tree_age,
    'Tree_Density_Per_Ha': tree_density,
    'Irrigation_Method': irrigation,
    'NDVI_Satellite_Index': np.round(ndvi, 3),
    'Visual_Health_Score': np.round(visual_health_score, 3),
    'Disease_Severity_Index': np.round(disease_severity_index, 3),
    'Rainfall_mm': np.round(rainfall, 1),
    'Max_Temp_C': np.round(maturity_max_temp, 1),
    'Min_Temp_C': np.round(flowering_min_temp, 1),
    'Humidity_Pct': np.round(flowering_humidity, 1),
    'Solar_Radiation_MJ_m2': np.round(solar_radiation, 1),
    'ET0_Evapotranspiration_mm': np.round(et0_evapotranspiration, 2),
    'GDD_Heat_Units': np.round(gdd_heat_units, 1),
    'Heat_Stress_Days': heat_stress_days,
    'Soil_pH': np.round(soil_ph, 2),
    'Soil_EC_dS_m': np.round(soil_ec, 2),
    'Nitrogen_kg_ha': np.round(nitrogen, 1),
    'Phosphorus_kg_ha': np.round(phosphorus, 1),
    'Potassium_kg_ha': np.round(potassium, 1),
    'Organic_Carbon_Pct': np.round(organic_carbon, 2),
    'Boron_ppm': np.round(boron_ppm, 2),
    'Zinc_ppm': np.round(zinc_ppm, 2),
    'Soil_Moisture_Pct': np.round(fruit_set_soil_moisture, 1),
    'Yield_Tonnes_Ha': np.round(yield_ha, 2),
    'Yield_Kg_Per_Tree': np.round(yield_kg_tree, 2),
    
    # 5 New Feature Columns from Screenshot Header
    'THI_Heat_Index': np.round(thi_heat_index, 2),
    'NPK_Nutrient_Ratio': np.round(npk_nutrient_ratio, 2),
    'Agronomic_Vigor_Index': np.round(agronomic_vigor_index, 2),
    'Stress_Interaction_Index': np.round(stress_interaction_index, 3),
    'Soil_Productivity_Index': np.round(soil_productivity_index, 3)
})

# Save to exact filename requested
os.makedirs('Datasets/Processed', exist_ok=True)
out_file = 'Datasets/Processed/mangosense_banganapalli_dataset.csv'
df.to_csv(out_file, index=False)

print(f"SUCCESS: Master dataset created at '{out_file}'!")
print(f" • Total Records : {len(df)}")
print(f" • Total Columns : {len(df.columns)} (Including the 5 new engineered feature columns)")