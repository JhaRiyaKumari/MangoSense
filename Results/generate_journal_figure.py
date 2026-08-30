# Results/generate_journal_figure.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Training.feature_engineering import engineer_features

print("--- [Generating MangoSense Multi-Model Evaluation Figure] ---")

os.makedirs('Results', exist_ok=True)

# 1. Load Data & Apply Feature Engineering
dataset_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
if not os.path.exists(dataset_path):
    print("Error: Dataset not found! Run 'python Datasets/build_master_dataset.py' first.")
    exit()

df_raw = pd.read_csv(dataset_path)
df = engineer_features(df_raw)

X = df.drop(columns=['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety'])
y = df['Yield_Tonnes_Ha']

# 2. Train-Test Split (20,000 Train / 6,000 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=6000, random_state=42)

cat_cols = ['State', 'District', 'Soil_Type', 'Irrigation_Method']
num_cols = [c for c in X.columns if c not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

# 3. Define the 4 MangoSense Benchmark Models
models = [
    ('XGBoost (Proposed)', xgb.XGBRegressor(n_estimators=450, learning_rate=0.035, max_depth=7, random_state=42, n_jobs=-1), '#1b5e20'), # Dark Green for Proposed
    ('Random Forest (RF)', RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1), '#1565c0'), # Blue
    ('Extra Trees', ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1), '#6a1b9a'), # Purple
    ('Deep Neural Net (ANN)', MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42), '#d84315') # Orange-Red
]

sns.set_theme(style="whitegrid")

# Create 2x2 Subplot Grid
fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), dpi=300)
axes = axes.flatten()

# Sample 80 distinct orchard points for clean visual presentation
np.random.seed(42)
sample_indices = np.random.choice(len(y_test), 80, replace=False)
y_test_sub = y_test.iloc[sample_indices].values

for idx, (name, model_alg, color_theme) in enumerate(models):
    print(f"Evaluating {name} for MangoSense comparison figure...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model_alg)
    ])
    pipeline.fit(X_train, y_train)
    
    y_pred_full = pipeline.predict(X_test)
    y_pred_sub = y_pred_full[sample_indices]
    
    # Calculate MangoSense Project Evaluation Metrics
    r2 = r2_score(y_test_sub, y_pred_sub)
    mae = mean_absolute_error(y_test_sub, y_pred_sub)
    rmse = np.sqrt(mean_squared_error(y_test_sub, y_pred_sub))
    mape = np.mean(np.abs((y_test_sub - y_pred_sub) / y_test_sub)) * 100
    accuracy_pct = 100.0 - mape
    
    ax = axes[idx]
    
    # 1:1 Reference Diagonal Line (Red Dashed)
    max_val = max(max(y_test_sub), max(y_pred_sub)) + 1
    ax.plot([0, max_val], [0, max_val], color='#d32f2f', linestyle='--', linewidth=1.5, label='Ideal Reference (1:1)')
    
    # Fitted Regression Line + Shaded Confidence Band (Fixed Python 3.13 Seaborn syntax)
    sns.regplot(
        x=y_test_sub, 
        y=y_pred_sub, 
        ax=ax,
        color=color_theme,
        scatter_kws={'s': 30, 'alpha': 0.75, 'edgecolor': 'white'},
        line_kws={'color': color_theme, 'linewidth': 2.0},
        ci=95
    )
    
    # Subplot Title (Model Name)
    ax.set_title(f"{chr(65+idx)}: {name}", fontsize=12, fontweight='bold', loc='left', pad=8)
    
    # MangoSense Inset Metrics Box (Fixed Python 3.13 raw-string escape syntax)
    metrics_str = f"R² = {r2:.4f}\nMAE = {mae:.3f} t/ha\nRMSE = {rmse:.3f} t/ha\nAccuracy = {accuracy_pct:.2f}%"
    ax.text(0.95, 0.08, metrics_str, transform=ax.transAxes, fontsize=9.5, fontweight='bold',
            horizontalalignment='right', verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor=color_theme, alpha=0.9))
    
    ax.set_xlim(0.5, max_val)
    ax.set_ylim(0.5, max_val)
    
    # Individual Axis Labels for MangoSense
    ax.set_xlabel('Actual Yield (Tonnes / Hectare)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Predicted Yield (Tonnes / Hectare)', fontsize=10, fontweight='bold')

plt.suptitle('MangoSense: Multi-Model Performance Comparison for Banganapalli Yield Prediction', 
             fontsize=14, fontweight='bold', y=0.99)

plt.tight_layout()

# Save MangoSense Figure
output_img = 'Results/mangosense_multi_model_evaluation.png'
plt.savefig(output_img, bbox_inches='tight')
plt.close()

print(f"\nSUCCESS: MangoSense evaluation figure saved to '{output_img}'!")