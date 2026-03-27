
import json
import pandas as pd
import numpy as np
import os

# Configuration
WEIGHTS_FILE = "experiment/results/random_weights.json"
EMOTIONS_FILE = "experiment/results/emotions.csv"
OUTPUT_DIR = "experiment/results/reverse_correlated"
BASE_IMAGE = "img_examples/test_image.jpg"
PLUGIN_REPO_DIR = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins"
MODEL_PATH = os.path.join(PLUGIN_REPO_DIR, "face_landmarker.task")
PLUGIN_SO_DIR = os.path.join(PLUGIN_REPO_DIR, "mp-out/out/plugins")

# Same FEATURES as in main_script.py
FEATURES = {
    61:  (146, 91,  0, "L Mouth Corner"),
    291: (375, 321, 0, "R Mouth Corner"),
    0:   (11,  37,  0, "Upper Lip"),
    17:  (18,  84,  0, "Lower Lip"),
    107: (66,  108, 1, "L Inner Brow"),
    336: (296, 337, 2, "R Inner Brow"),
    70:  (63,  105, 1, "L Outer Brow"),
    300: (293, 334, 2, "R Outer Brow"),
    159: (145, 133, 1, "L Eye Aperture"),
    386: (374, 362, 2, "R Eye Aperture"),
}

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    # Load data
    with open(WEIGHTS_FILE, "r") as f:
        all_weights = json.load(f)
    
    if not os.path.exists(EMOTIONS_FILE):
        print(f"Error: {EMOTIONS_FILE} not found. Is extraction finished?")
        return
        
    emotions_df = pd.read_csv(EMOTIONS_FILE)
    
    # List of emotions in py-feat
    emotions_list = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']
    
    # For each emotion, calculate the reverse correlated deformation
    for emotion in emotions_list:
        print(f"Processing emotion: {emotion}")
        
        # Initialize averaged weights
        avg_weights = {str(idx): [0.0, 0.0] for idx in FEATURES.keys()}
        total_score = 0.0
        
        for _, row in emotions_df.iterrows():
            img_name = row['image']
            # Get index from filename trans_XXXX.png
            try:
                idx_str = str(int(img_name.split('_')[1].split('.')[0]))
                if idx_str in all_weights:
                    score = row[emotion]
                    # Simple reverse correlation: weighted sum
                    # (Can be refined with z-scores or baselining)
                    for feat_idx, weights in all_weights[idx_str].items():
                        avg_weights[feat_idx][0] += weights[0] * score
                        avg_weights[feat_idx][1] += weights[1] * score
                    total_score += score
            except:
                continue
        
        if total_score > 0:
            # Normalize by total score to get the average deformation associated with the emotion
            for feat_idx in avg_weights:
                avg_weights[feat_idx][0] /= total_score
                avg_weights[feat_idx][1] /= total_score
                
            # Create the .dfm file for this emotion
            # We apply a gain because reverse correlation signals are often subtle
            GAIN = 5.0 
            dfm_path = os.path.join(OUTPUT_DIR, f"py_feat_{emotion}.dfm")
            with open(dfm_path, "w") as f:
                f.write(f"# Reverse Correlated DFM for {emotion}\n")
                f.write("# Group, Index, T0, T1, T2, A, B, C\n")
                for idx, (a1, a2, group, desc) in FEATURES.items():
                    a = avg_weights[str(idx)][0] * GAIN
                    b = avg_weights[str(idx)][1] * GAIN
                    w_idx = 1.0 - a - b
                    f.write(f"{group}, {idx}, {idx}, {a1}, {a2}, {w_idx:.4f}, {a:.4f}, {b:.4f}\n")
            
            # Apply the transformation to the base image
            out_img = os.path.join(OUTPUT_DIR, f"result_{emotion}.png")
            
            input_dir = os.path.abspath(os.path.dirname(BASE_IMAGE))
            input_file = os.path.basename(BASE_IMAGE)
            output_dir = os.path.abspath(OUTPUT_DIR)
            output_file = f"result_{emotion}.png"
            dfm_dir = os.path.abspath(OUTPUT_DIR)
            dfm_file = f"py_feat_{emotion}.dfm"
            
            cmd = [
                "docker", "run", "--rm",
                "-v", f"{input_dir}:/in",
                "-v", f"{output_dir}:/out",
                "-v", f"{dfm_dir}:/deform",
                "-v", f"{os.path.dirname(MODEL_PATH)}:/models",
                "-v", f"{PLUGIN_SO_DIR}:/plugins",
                "-e", "GST_PLUGIN_PATH=/plugins:/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0",
                "mp_plugins_test:latest",
                "gst-launch-1.0", "-q",
                "filesrc", f"location=/in/{input_file}", "!", "jpegdec", "!", "videoconvert", "!", "video/x-raw,format=RGBA", "!",
                "mozza_mp", "model=/models/face_landmarker.task", f"deform=/deform/{dfm_file}", "alpha=1.0", "mls-alpha=1.4", "warp-mode=per-group-roi", "!",
                "videoconvert", "!", "pngenc", "!", "filesink", f"location=/out/{output_file}"
            ]
            
            print(f"Applying transformation for {emotion}...")
            import subprocess
            subprocess.run(cmd, capture_output=True)

    print("Reverse Correlation completed!")

if __name__ == "__main__":
    main()
