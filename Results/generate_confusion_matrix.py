# Results/generate_confusion_matrix.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Training.feature_engineering import engineer_features

print("--- [Generating Confusion Matrix for TP, FP, FN Analysis] ---")

os.makedirs('Results', exist_ok=True)

# 1. Load Data & Apply Feature Engineering
raw_path = 'Datasets/Processed/mangosense_anganapalli_dataset.csv'
df_raw = pd.read_csv(raw_path)
df = engineer_features(df_raw)

X = df.drop(columns=['Yield_Tonnes_Ha', 'Yield_Kg_Per_Tree', 'Variety'])
y = df['Yield_Tonnes_Ha']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=6000, random_state=42)

# Load Model
model = joblib.load('Models/mangosense_xgboost_anganapalli.pkl')
y_pred = model.predict(X_test)

# Categorize Yields
def categorize_yield(val):
    if val < 6.0:
        return 'Low Yield'
    elif val <= 10.0:
        return 'Medium Yield'
    else:
        return 'High Yield'

labels = ['Low Yield', 'Medium Yield', 'High Yield']
y_test_class = [categorize_yield(val) for val in y_test]
y_pred_class = [categorize_yield(val) for val in y_pred]

# Compute Confusion Matrix
cm = confusion_matrix(y_test_class, y_pred_class, labels=labels)

# Plot Heatmap
plt.figure(figsize=(8, 6), dpi=300)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=labels, yticklabels=labels, cbar=False,
            annot_kws={"size": 13, "weight": "bold"})

plt.title('MangoSense: Confusion Matrix (TP, FP, FN Breakdown)', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Predicted Yield Category', fontsize=12, fontweight='bold')
plt.ylabel('Actual Yield Category', fontsize=12, fontweight='bold')
plt.tight_layout()

output_path = 'Results/confusion_matrix.png'
plt.savefig(output_path)
plt.close()

print(f"SUCCESS: Saved confusion matrix image to '{output_path}'!")