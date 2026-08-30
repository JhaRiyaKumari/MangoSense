# Training/compare_all_models.py
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import LinearSVR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from feature_engineering import engineer_features

print("--- [Multi-Model Benchmark Evaluation with F1 Score] ---")

# 1. Load Dataset & Apply Feature Engineering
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

# 3. Yield Tier Categorization helper for F1 Score
def categorize_yield(val):
    if val < 6.0:
        return 'Low'
    elif val <= 10.0:
        return 'Medium'
    else:
        return 'High'

y_test_class = [categorize_yield(v) for v in y_test]

# 4. Define 5 Benchmark Models
models = {
    'XGBoost Regressor (Proposed)': xgb.XGBRegressor(n_estimators=450, learning_rate=0.035, max_depth=7, random_state=42, n_jobs=-1),
    'Extra Trees Regressor': ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1),
    'Random Forest (RF)': RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    'Deep Neural Net (ANN/MLP)': MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
    'Support Vector Regressor (Fast SVR)': LinearSVR(C=5.0, max_iter=2500, random_state=42, dual='auto')
}

results = []

# 5. Evaluate Each Model
for name, model_alg in models.items():
    print(f"Evaluating {name}...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model_alg)
    ])
    
    start_time = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = pipeline.predict(X_test)
    y_pred_class = [categorize_yield(v) for v in y_pred]
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    accuracy_pct = 100.0 - mape
    f1 = f1_score(y_test_class, y_pred_class, average='weighted')
    
    results.append({
        'Model Algorithm': name,
        'R2 Score': round(r2, 4),
        'MAE (t/ha)': round(mae, 4),
        'RMSE (t/ha)': round(rmse, 4),
        'Accuracy (%)': round(accuracy_pct, 2),
        'F1 Score': round(f1, 4),
        'Training Time (s)': round(train_time, 2)
    })

# 6. Display & Save Results
results_df = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False)

print("\n=========================================================================================")
print("             MANGOSENSE MULTI-MODEL BENCHMARK COMPARISON (WITH F1 SCORE)                 ")
print("=========================================================================================")
print(results_df.to_string(index=False))
print("=========================================================================================\n")

os.makedirs('Results', exist_ok=True)
results_df.to_csv('Results/model_comparison_benchmark.csv', index=False)
print("Updated comparison table with F1 Score saved to 'Results/model_comparison_benchmark.csv'!")