
import os
import pandas as pd
import glob
from tqdm import tqdm
from PIL import Image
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

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

def main():
    # PHASE 7 CONFIG
    INPUT_DIR = "experiment/images_phase7"
    OUTPUT_CSV = "experiment/results/emotions_phase7.csv"
    BATCH_SIZE = 32
    
    image_files = sorted(glob.glob(os.path.join(INPUT_DIR, "trans_*.png")))
    
    if os.path.exists(OUTPUT_CSV):
        existing_df = pd.read_csv(OUTPUT_CSV)
        processed_images = set(existing_df['image'].tolist())
        valid_files = [f for f in image_files if os.path.basename(f) not in processed_images and is_valid_image(f)]
        results_df = existing_df
        print(f"Phase 7: Found {len(processed_images)} already processed. Remaining: {len(valid_files)}")
    else:
        results_df = pd.DataFrame()
        print(f"Phase 7: Filtering valid images from {len(image_files)} files...")
        valid_files = [f for f in image_files if is_valid_image(f)]
        print(f"Phase 7: Extracting emotions from {len(valid_files)} fresh images using GPU...")

    if not valid_files:
        print("No new images to process.")
        return

    # Initialize Detector on GPU
    detector = Detector(
        face_model="retinaface",
        landmark_model="mobilefacenet",
        au_model="xgb",
        emotion_model="resmasknet",
        device="cuda"
    )
    
    print(f"Starting GPU batch extraction (Batch Size: {BATCH_SIZE})...")
    
    for i in tqdm(range(0, len(valid_files), BATCH_SIZE)):
        batch_paths = valid_files[i:i + BATCH_SIZE]
        try:
            predictions = detector.detect_image(batch_paths)
            if not predictions.empty:
                batch_results = predictions.emotions.copy()
                if 'input' in predictions.columns:
                    batch_results['image'] = predictions['input'].apply(os.path.basename)
                else:
                    if len(predictions) == len(batch_paths):
                        batch_results['image'] = [os.path.basename(p) for p in batch_paths]
                    else:
                        print(f"Warning: Batch {i} mismatch.")
                
                results_df = pd.concat([results_df, batch_results], ignore_index=True)
                if (i // BATCH_SIZE) % 5 == 0:
                    results_df.to_csv(OUTPUT_CSV, index=False)
        except Exception as e:
            print(f"Error processing batch starting at {valid_files[i]}: {e}")
            
    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Done! Results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
