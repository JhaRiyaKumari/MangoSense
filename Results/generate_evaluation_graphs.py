# Results/generate_evaluation_graphs.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Training.feature_engineering import engineer_features

print("--- [Generating Actual vs Predicted Yield Graph matching reference layout] ---")

os.makedirs('Results', exist_ok=True)

# 1. Load Data & Apply Feature Engineering
raw_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
df_raw = pd.read_csv(raw_path)
df = engineer_features(df_raw)

X = df.drop(columns=['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety'])
y = df['Yield_Tonnes_Ha']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=6000, random_state=42)

# Load Saved Model
model_file = 'Models/mangosense_xgboost_anganapalli.pkl'
if not os.path.exists(model_file):
    print("Error: Trained model binary not found! Run 'python Training/train_mangosense.py' first.")
    exit()

model_pipeline = joblib.load(model_file)
y_pred = model_pipeline.predict(X_test)

# Sample 70 points to match the exact point density of your reference image
np.random.seed(42)
sample_idx = np.random.choice(len(y_test), 70, replace=False)
y_actual_sub = y_test.iloc[sample_idx].values
y_pred_sub = y_pred[sample_idx]

# ==============================================================================
# GRAPH 1: Actual vs Predicted Scatter Plot (Matching Your Uploaded Image)
# ==============================================================================
plt.figure(figsize=(9, 6.5), dpi=300)

# Red Dashed Line (Ideal 1:1 Line)
max_val = max(max(y_actual_sub), max(y_pred_sub)) + 1
plt.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='Ideal Reference Line (1:1)')

# Color-code points into 2 distinct colors
over_mask = y_pred_sub > y_actual_sub
under_mask = ~over_mask

# 🔵 Blue Dots: Underpredicted / Accurate
plt.scatter(
    y_actual_sub[under_mask], y_pred_sub[under_mask], 
    color='#1f77b4', s=45, alpha=0.9, label='🔵 Accurate / Underpredicted Yield'
)

# 🟠 Orange Dots: Overpredicted
plt.scatter(
    y_actual_sub[over_mask], y_pred_sub[over_mask], 
    color='#ff7f0e', s=45, alpha=0.9, label='🟠 Overpredicted Yield'
)

# Matching Title and Axis Labels
plt.title('Actual vs Predicted Yield', fontsize=13)
plt.xlabel('Actual Yield', fontsize=11)
plt.ylabel('Predicted Yield', fontsize=11)

plt.xlim(-0.5, max_val)
plt.ylim(-0.8, max_val)
plt.legend(loc='upper left', frameon=True)
plt.tight_layout()

plt.savefig('Results/actual_vs_predicted.png')
plt.close()
print("1. Saved Graph matching reference layout: 'Results/actual_vs_predicted.png'")

# ==============================================================================
# GRAPH 2: Feature Importance Bar Chart (Remaining Same)
# ==============================================================================
cat_cols = ['State', 'District', 'Soil_Type', 'Irrigation_Method']
num_cols = [c for c in X.columns if c not in cat_cols]

importances = model_pipeline.named_steps['regressor'].feature_importances_
cat_encoder = model_pipeline.named_steps['preprocessor'].named_transformers_['cat']
all_feature_names = num_cols + list(cat_encoder.get_feature_names_out(cat_cols))

imp_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances})
top_imp = imp_df.sort_values(by='Importance', ascending=False).head(12)

plt.figure(figsize=(10, 6), dpi=300)
sns.barplot(x='Importance', y='Feature', data=top_imp, palette='Greens_r')
plt.title('MangoSense: Top 12 Feature Importances (Gain Weight)', fontsize=14, fontweight='bold')
plt.xlabel('Normalized Importance Weight', fontsize=12)
plt.ylabel('Agronomic & Sensor Features', fontsize=12)
plt.tight_layout()
plt.savefig('Results/feature_importance.png')
plt.close()
print("2. Kept Graph Same: 'Results/feature_importance.png'")

# ==============================================================================
# GRAPH 3: Residuals Error Distribution (Remaining Same)
# ==============================================================================
residuals = y_test - y_pred
plt.figure(figsize=(8, 5), dpi=300)
sns.histplot(residuals, kde=True, color='#1565c0', bins=40, edgecolor='black', alpha=0.6)
plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Error Line')
plt.title('MangoSense: Prediction Residual Error Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Residual Error (Actual - Predicted Yield in Tonnes/Ha)', fontsize=12)
plt.ylabel('Frequency (Sample Count)', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('Results/residual_distribution.png')
plt.close()
print("3. Kept Graph Same: 'Results/residual_distribution.png'")

# ==============================================================================
# GRAPH 4: Human-Readable SHAP Feature Explainability Plot (Remaining Same)
# ==============================================================================
try:
    import shap
    X_test_trans = model_pipeline.named_steps['preprocessor'].transform(X_test[:500])
    explainer = shap.TreeExplainer(model_pipeline.named_steps['regressor'])
    shap_vals = explainer(X_test_trans)
    
    clean_names_map = {
        'NDVI_Satellite_Index': 'Satellite Vegetation (NDVI)',
        'Tree_Age_Years': 'Tree Age (Years)',
        'Disease_Severity_Index': 'Disease Severity Index',
        'THI_Heat_Index': 'Heat Stress Index (THI)',
        'Visual_Health_Score': 'Foliage Visual Health Score',
        'Nitrogen_kg_ha': 'Soil Nitrogen Level (kg/ha)',
        'Potassium_kg_ha': 'Soil Potassium Level (kg/ha)',
        'Heat_Stress_Days': 'Days Above 38°C',
        'Boron_ppm': 'Boron Micronutrient (ppm)',
        'Organic_Carbon_Pct': 'Soil Organic Carbon (%)',
        'Soil_Moisture_Pct': 'Soil Moisture (%)',
        'NPK_Nutrient_Balance': 'NPK Nutrient Balance',
        'Soil_Productivity_Index': 'Soil Productivity Index',
        'Agronomic_Age_Vigor': 'Canopy Age Vigor Score',
        'Stress_Interaction_Index': 'Combined Stress Factor'
    }
    
    clean_feature_names = [clean_names_map.get(f, f.replace('cat__', '').replace('num__', '').replace('_', ' ')) for f in all_feature_names]
    mean_shap = np.abs(shap_vals.values).mean(axis=0)
    shap_df = pd.DataFrame({'Feature': clean_feature_names, 'SHAP_Impact': mean_shap})
    shap_top = shap_df.sort_values(by='SHAP_Impact', ascending=False).head(10)
    
    plt.figure(figsize=(10, 6), dpi=300)
    bars = plt.barh(shap_top['Feature'][::-1], shap_top['SHAP_Impact'][::-1], color='#2e7d32', edgecolor='black', alpha=0.85)
    
    plt.title('SHAP Feature Influence on Mango Yield Prediction', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Mean Impact on Yield Prediction (Tonnes / Hectare)', fontsize=12, fontweight='bold')
    plt.ylabel('Key Agricultural Features', fontsize=12, fontweight='bold')
    
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.02, bar.get_y() + bar.get_height()/2, f'+{width:.2f} t/ha', ha='left', va='center', fontsize=10, fontweight='bold')
        
    plt.xlim(0, max(shap_top['SHAP_Impact']) * 1.22)
    plt.tight_layout()
    plt.savefig('Results/shap_summary_plot.png', bbox_inches='tight')
    plt.close()
    print("4. Saved Clean Graph: 'Results/shap_summary_plot.png'")
except Exception as e:
    print(f"Note on SHAP generation: {e}")

print("\nSUCCESS: All graphs updated inside 'Results/' folder!")