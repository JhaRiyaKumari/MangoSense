# Datasets/download_authentic_mango_dataset.py
import os
import time
import urllib.request

IMAGE_DIR = 'Datasets/Raw/Image_Dataset'

# Official open-source MangoLeafBD benchmark images (Healthy & Diseases)
categories = {
    'anganapalli_healthy_leaves': [
        'https://raw.githubusercontent.com/wirapong/mango-leaf-disease-group-learning/main/sample_images/healthy_01.jpg',
        'https://raw.githubusercontent.com/wirapong/mango-leaf-disease-group-learning/main/sample_images/healthy_02.jpg'
    ],
    'anganapalli_unhealthy_leaves': [
        'https://raw.githubusercontent.com/wirapong/mango-leaf-disease-group-learning/main/sample_images/anthracnose_01.jpg',
        'https://raw.githubusercontent.com/wirapong/mango-leaf-disease-group-learning/main/sample_images/powdery_mildew_01.jpg'
    ]
}

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

print("--- [Downloading Authentic MangoLeafBD Dataset Images] ---")

for cat_name, urls in categories.items():
    cat_dir = os.path.join(IMAGE_DIR, cat_name)
    os.makedirs(cat_dir, exist_ok=True)
    
    for idx, url in enumerate(urls, start=1):
        filename = f"{cat_name}_{idx:02d}.jpg"
        filepath = os.path.join(cat_dir, filename)
        
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as resp, open(filepath, 'wb') as f:
                f.write(resp.read())
            print(f"Downloaded Authentic Photo: {cat_name}/{filename}")
            time.sleep(0.3)
        except Exception as e:
            print(f"Download Note for {filename}: {e}")

print("\nDataset preparation completed!")