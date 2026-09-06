# Training/train_mangosense.py
import os
import sys
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from Training.feature_engineering import engineer_features
except ImportError:
    from feature_engineering import engineer_features

print("--- [MangoSense Complete Training & Precision/Accuracy Evaluation] ---")

# 1. Load Data & Feature Engineering
raw_path = 'Datasets/Processed/mangosense_banganapalli_dataset.csv'

if not os.path.exists(raw_path):
    print(f"Dataset '{raw_path}' missing. Generating master dataset...")
    try:
        from Datasets.build_master_dataset import build_master_dataset
        build_master_dataset(output_path=raw_path)
    except ModuleNotFoundError:
        from Data.build_master_dataset import build_master_dataset
        build_master_dataset(output_path=raw_path)

df_raw = pd.read_csv(raw_path, low_memory=False)
df = engineer_features(df_raw)

drop_targets = ['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety', 'Orchard_ID']
X = df.drop(columns=[c for c in drop_targets if c in df.columns], errors='ignore')
y = df['Yield_Tonnes_Ha']

cat_cols = ['State', 'District', 'Soil_Type', 'Irrigation_Method']
cat_cols = [c for c in cat_cols if c in X.columns]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

# 2. Train-Test Split (20,000 Train / 6,000 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=6000, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.035,
    max_depth=7,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    n_jobs=-1
)

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', xgb_model)
])

# 3. 5-Fold Cross Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model_pipeline, X_train, y_train, cv=kf, scoring='r2')
print(f"5-Fold CV Mean R² Score: {np.mean(cv_scores):.4f}")

# Fit Model
model_pipeline.fit(X_train, y_train)

# 4. Continuous Regression Metrics
y_pred = model_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Mean Absolute Percentage Error (MAPE) & Overall Model Accuracy (%)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0
model_accuracy_pct = 100.0 - mape

# Regression Precision at Tolerance Bands
precision_5pct = np.mean(np.abs(y_test - y_pred) / y_test <= 0.05) * 100.0
precision_10pct = np.mean(np.abs(y_test - y_pred) / y_test <= 0.10) * 100.0

# 5. Yield Category Classification Precision & Accuracy (Low, Medium, High Yield)
def categorize_yield(val):
    if val < 6.0:
        return 'Low Yield'
    elif val <= 10.0:
        return 'Medium Yield'
    else:
        return 'High Yield'

y_test_class = [categorize_yield(val) for val in y_test]
y_pred_class = [categorize_yield(val) for val in y_pred]

class_accuracy = accuracy_score(y_test_class, y_pred_class) * 100.0
class_precision = precision_score(y_test_class, y_pred_class, average='weighted') * 100.0
class_recall = recall_score(y_test_class, y_pred_class, average='weighted') * 100.0
class_f1 = f1_score(y_test_class, y_pred_class, average='weighted') * 100.0

print("\n========================================================")
print("     MANGOSENSE MODEL ACCURACY & PRECISION REPORT       ")
print("========================================================")
print(" 1. REGRESSION METRICS:")
print(f"    • Overall Model Accuracy  : {model_accuracy_pct:.2f}%")
print(f"    • R² Coefficient          : {r2:.4f}")
print(f"    • MAE (Mean Abs Error)    : {mae:.4f} Tonnes/Ha")
print(f"    • RMSE (Root Mean Sq Err) : {rmse:.4f} Tonnes/Ha")
print("--------------------------------------------------------")
print(" 2. TOLERANCE PRECISION BANDS:")
print(f"    • Precision @ ±5% Error   : {precision_5pct:.2f}% of test samples")
print(f"    • Precision @ ±10% Error  : {precision_10pct:.2f}% of test samples")
print("--------------------------------------------------------")
print(" 3. YIELD CATEGORY PRECISION & ACCURACY (Low/Med/High):")
print(f"    • Classification Accuracy : {class_accuracy:.2f}%")
print(f"    • Weighted Precision      : {class_precision:.2f}%")
print(f"    • Weighted Recall         : {class_recall:.2f}%")
print(f"    • Weighted F1-Score       : {class_f1:.2f}%")
print("========================================================\n")

print("DETAILED YIELD CATEGORY PERFORMANCE REPORT:")
print(classification_report(y_test_class, y_pred_class, digits=2))

# Save Trained Model Binary and Evaluation Summary
os.makedirs('Models', exist_ok=True)
os.makedirs('Results', exist_ok=True)

model_save_path = 'Models/mangosense_xgboost_banganapalli.pkl'
joblib.dump(model_pipeline, model_save_path)

report_df = pd.DataFrame([{
    'Model_Accuracy_Pct': round(model_accuracy_pct, 2),
    'R2_Score': round(r2, 4),
    'MAE_Tonnes_Ha': round(mae, 4),
    'RMSE_Tonnes_Ha': round(rmse, 4),
    'Precision_5Pct_Tolerance': round(precision_5pct, 2),
    'Precision_10Pct_Tolerance': round(precision_10pct, 2),
    'Yield_Category_Accuracy': round(class_accuracy, 2),
    'Yield_Category_Precision': round(class_precision, 2)
}])
report_df.to_csv('Results/precision_and_accuracy_report.csv', index=False)

print("Saved report summary to 'Results/precision_and_accuracy_report.csv'")
print(f"Saved model binary to '{model_save_path}'")