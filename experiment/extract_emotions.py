
import os
import pandas as pd
import glob
from tqdm import tqdm
from PIL import Image
import concurrent.futures
import sys

# Monkeypatches for py-feat 2026 compatibility
import torchvision.io
if not hasattr(torchvision.io, 'read_video'):
    torchvision.io.read_video = lambda *args, **kwargs: (None, None, None)
import scipy.integrate
if not hasattr(scipy.integrate, 'simps'):
    from scipy.integrate import simpson
    scipy.integrate.simps = simpson

from feat import Detector

# Global detector instance for each process
detector = None

def init_worker():
    global detector
    # Each worker gets its own detector instance
    # Using 'nice' priority via os.nice
    try:
        os.nice(10)
    except:
        pass
    detector = Detector(
        face_model="retinaface",
        landmark_model="mobilefacenet",
        au_model="xgb",
        emotion_model="resmasknet",
        device="cpu"
    )

def process_single_image(img_path):
    global detector
    try:
        prediction = detector.detect_image(img_path)
        if not prediction.empty:
            emotions = prediction.emotions.iloc[0].to_dict()
            emotions['image'] = os.path.basename(img_path)
            return emotions
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
    return None

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

def main():
    image_files = sorted(glob.glob("experiment/images/trans_*.png"))
    output_path = "experiment/results/emotions.csv"
    
    print(f"Filtering valid images from {len(image_files)} files...")
    valid_files = [f for f in image_files if is_valid_image(f)]
    
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        processed_images = set(existing_df['image'].tolist())
        valid_files = [f for f in valid_files if os.path.basename(f) not in processed_images]
        results = existing_df.to_dict('records')
        print(f"Found {len(processed_images)} already processed. Remaining: {len(valid_files)}")
    else:
        results = []
        print(f"Extracting emotions from {len(valid_files)} valid images...")

    if not valid_files:
        print("No new images to process.")
        return

    # Using 8 workers because each Detector instance uses significant RAM
    # Adjust MAX_WORKERS based on your system's RAM (approx 2-3GB per detector)
    MAX_WORKERS = 8 
    
    print(f"Starting parallel extraction with {MAX_WORKERS} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker) as executor:
        # Use tqdm to monitor progress
        for result in tqdm(executor.map(process_single_image, valid_files), total=len(valid_files)):
            if result:
                results.append(result)
                # Save progress every 100 images
                if len(results) % 100 == 0:
                    pd.DataFrame(results).to_csv(output_path, index=False)
            
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"Done! Results saved to {output_path}")

if __name__ == "__main__":
    main()
