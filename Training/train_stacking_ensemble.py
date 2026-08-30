# Training/train_stacking_ensemble.py
import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingRegressor, ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
import xgboost as xgb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from feature_engineering import engineer_features

print("--- [Training MangoSense Stacking Ensemble Meta-Learner] ---")

# 1. Load Data & Apply Feature Engineering
dataset_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
if not os.path.exists(dataset_path):
    print("Error: Dataset missing! Run 'python Datasets/build_master_dataset.py' first.")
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

# 3. Base Estimator Models for Stacking
estimators = [
    ('xgb', xgb.XGBRegressor(n_estimators=450, learning_rate=0.035, max_depth=7, random_state=42, n_jobs=-1)),
    ('et', ExtraTreesRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)),
    ('ann', MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42))
]

# Stacking Regressor with Ridge CV Meta-Learner
stacking_model = StackingRegressor(
    estimators=estimators,
    final_estimator=RidgeCV(),
    cv=5,
    n_jobs=-1
)

stacking_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', stacking_model)
])

# 4. Train Stacking Ensemble
print("Training Stacking Ensemble (XGBoost + Extra Trees + Deep Neural Net)...")
stacking_pipeline.fit(X_train, y_train)

# 5. Evaluate Performance
y_pred = stacking_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
accuracy_pct = 100.0 - mape

print("\n========================================================")
print("     MANGOSENSE STACKING ENSEMBLE PERFORMANCE           ")
print("========================================================")
print(f" • Stacking Ensemble R² Score: {r2:.4f}")
print(f" • Mean Absolute Error (MAE) : {mae:.4f} Tonnes/Ha ({mae*1000:.1f} kg/ha)")
print(f" • Root Mean Sq Error (RMSE) : {rmse:.4f} Tonnes/Ha")
print(f" • Overall Model Accuracy    : {accuracy_pct:.2f}%")
print("========================================================\n")

# Save Stacking Model Binary
os.makedirs('Models', exist_ok=True)
model_file = 'Models/mangosense_stacking_ensemble.pkl'
joblib.dump(stacking_pipeline, model_file)
print(f"SUCCESS: Saved trained Stacking Ensemble model to '{model_file}'!")