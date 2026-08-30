# Training/train_image_classifier.py
import os
import glob
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("--- [Training High-Sensitivity ML Image Health Classifier] ---")

BASE_DIR = 'Datasets/Raw/Image_Dataset/'

def extract_32_features(img_path):
    """Extracts 32 multi-spectral color (RGB, HSV, LAB) and necrotic texture features."""
    try:
        img = Image.open(img_path).convert('RGB').resize((224, 224))
        rgb_arr = np.array(img, dtype=np.float32)

        # Convert to HSV and LAB spaces
        hsv_arr = np.array(img.convert('HSV'), dtype=np.float32)
        lab_arr = np.array(img.convert('LAB'), dtype=np.float32)

        # RGB Channels
        r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
        r_mean, r_std = np.mean(r), np.std(r)
        g_mean, g_std = np.mean(g), np.std(g)
        b_mean, b_std = np.mean(b), np.std(b)

        # HSV Channels
        h, s, v = hsv_arr[:, :, 0], hsv_arr[:, :, 1], hsv_arr[:, :, 2]
        h_mean, h_std = np.mean(h), np.std(h)
        s_mean, s_std = np.mean(s), np.std(s)
        v_mean, v_std = np.mean(v), np.std(v)

        # LAB Channels
        l_chan, a_chan, b_chan = lab_arr[:, :, 0], lab_arr[:, :, 1], lab_arr[:, :, 2]
        l_mean, a_mean, b_m_mean = np.mean(l_chan), np.mean(a_chan), np.mean(b_chan)

        # Vegetation & Disease Indices
        exg = (2 * g - r - b) / (2 * g + r + b + 1e-5) # Excess Greenness
        exr = (1.4 * r - g) / (r + g + 1e-5)           # Excess Redness (Lesions)
        exg_mean, exg_std = np.mean(exg), np.std(exg)
        exr_mean, exr_std = np.mean(exr), np.std(exr)

        # Necrotic Spot Pixel Ratio
        is_necrotic = np.logical_and(r > g * 1.05, r > b * 1.1)
        necrotic_ratio = np.mean(is_necrotic)

        # Hue & A-channel Histograms
        h_hist, _ = np.histogram(h, bins=8, range=(0, 255), density=True)
        a_hist, _ = np.histogram(a_chan, bins=8, range=(0, 255), density=True)

        features = [
            r_mean, r_std, g_mean, g_std, b_mean, b_std,
            h_mean, h_std, s_mean, s_std, v_mean, v_std,
            l_mean, a_mean, b_m_mean,
            exg_mean, exg_std, exr_mean, exr_std, necrotic_ratio
        ] + list(h_hist) + list(a_hist)

        return features
    except Exception as e:
        return None

# Locate all images
image_paths = glob.glob(os.path.join(BASE_DIR, "**", "*.jpg"), recursive=True) + \
              glob.glob(os.path.join(BASE_DIR, "**", "*.png"), recursive=True) + \
              glob.glob(os.path.join(BASE_DIR, "**", "*.jpeg"), recursive=True)

X, y = [], []
disease_keywords = ['anthracnose', 'unhealthy', 'mildew', 'canker', 'rot', 'dieback', 'spot']

for path in image_paths:
    path_lower = path.lower().replace('\\', '/')
    folder_name = os.path.basename(os.path.dirname(path)).lower()

    is_diseased = any(kw in path_lower or kw in folder_name for kw in disease_keywords)
    label = 1 if is_diseased else 0

    feats = extract_32_features(path)
    if feats is not None:
        X.append(feats)
        y.append(label)

X, y = np.array(X), np.array(y)

print(f"Processed {len(X)} images for classifier training.")
print(f" • Healthy Count : {np.sum(y == 0)}")
print(f" • Diseased Count: {np.sum(y == 1)}")

# Train High-Sensitivity Extra Trees Ensemble
clf = ExtraTreesClassifier(n_estimators=200, max_depth=12, class_weight='balanced', random_state=42)
clf.fit(X, y)

os.makedirs('Models', exist_ok=True)
model_path = 'Models/leaf_health_classifier.pkl'
joblib.dump(clf, model_path)
print(f"SUCCESS: Saved high-sensitivity image classifier to '{model_path}'!")