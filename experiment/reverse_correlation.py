
import json
import pandas as pd
import numpy as np
import os
import subprocess

# PHASE 7 CONFIG (Action-Based Kernel)
AMPLITUDES_FILE = "experiment/results/action_amplitudes_phase7.json"
EMOTIONS_FILE = "experiment/results/emotions_phase7.csv"
OUTPUT_DIR = "experiment/results/reverse_correlated_phase7"
BASE_IMAGE = "img_examples/test_image.jpg"
DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"

# Moving Landmarks
FEATURES = {
    61: (146, 91, 0), 291: (375, 321, 0), 0: (11, 37, 0), 17: (18, 84, 0), 37: (0, 72, 0), 
    267: (0, 302, 0), 84: (17, 91, 0), 314: (17, 321, 0), 107: (66, 108, 1), 336: (296, 337, 1), 
    70: (63, 105, 1), 300: (293, 334, 1), 105: (107, 52, 1), 334: (336, 282, 1), 159: (145, 133, 2), 
    145: (159, 133, 2), 386: (374, 362, 2), 374: (386, 362, 2), 123: (147, 50, 3), 352: (376, 280, 3), 
    205: (123, 116, 3), 425: (352, 345, 3), 4: (1, 5, 4), 1: (4, 197, 4), 172: (136, 150, 4), 
    397: (365, 379, 4), 152: (148, 377, 4), 10: (151, 9, 4), 67: (109, 103, 4), 297: (338, 332, 4)
}

ACTION_BASES = {
    "Smile Pull": {61: (0.5, 0.5), 291: (0.5, 0.5), 123: (0.2, 0), 352: (0.2, 0)},
    "Frown": {61: (-0.5, 0), 291: (-0.5, 0)},
    "Brow Raise": {107: (0, 0.8), 336: (0, 0.8), 70: (0, 0.8), 300: (0, 0.8), 105: (0, 0.8), 334: (0, 0.8)},
    "Brow Furrow": {107: (0.5, -0.5), 336: (0.5, -0.5)},
    "Eye Close": {159: (0, 0.8), 386: (0, 0.8), 145: (0, -0.8), 374: (0, -0.8)},
    "Jaw Drop": {17: (0.8, 0), 152: (0.8, 0), 84: (0.4, 0), 314: (0.4, 0)},
    "Upper Lip Raise": {0: (0, 0.8), 37: (0, 0.8), 267: (0, 0.8)},
    "Cheek Puff": {123: (-0.5, 0.5), 352: (-0.5, 0.5), 205: (-0.5, 0.5), 425: (-0.5, 0.5)},
}

UID, GID = os.getuid(), os.getgid()

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    with open(AMPLITUDES_FILE, "r") as f: all_amps = json.load(f)
    emotions_df = pd.read_csv(EMOTIONS_FILE)
    emotions_list = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']
    
    img_indices = sorted([int(k) for k in all_amps.keys()])
    n_images = len(img_indices)
    action_names = sorted(list(ACTION_BASES.keys()))
    n_actions = len(action_names)
    
    # Prepare Amplitude Matrix (N_images x N_actions)
    amp_matrix = np.zeros((n_images, n_actions))
    for i, idx in enumerate(img_indices):
        img_amps = all_amps[str(idx)]
        for j, act_name in enumerate(action_names):
            amp_matrix[i, j] = img_amps[act_name]
            
    # Zero-center the amplitudes
    amp_matrix = amp_matrix - np.mean(amp_matrix, axis=0)

    for emotion in emotions_list:
        print(f"Phase 7: Computing Action Recipe for {emotion}")
        scores = []
        for idx in img_indices:
            img_name = f"trans_{idx:04d}.png"
            row = emotions_df[emotions_df['image'] == img_name]
            scores.append(row[emotion].values[0] if not row.empty else 0.0)
        
        scores = np.array(scores)
        z_scores = (scores - np.mean(scores)) / np.std(scores) if np.std(scores) > 0 else scores
        
        # Correlate emotion with actions
        recipe = np.dot(z_scores, amp_matrix) / n_images
        print(f"Recipe for {emotion}: {dict(zip(action_names, np.round(recipe, 3)))}")
        
        # Reconstruct DFM
        # We use a significant GAIN because the correlation values are often small
        GAIN = 12.0 
        dfm_path = os.path.join(OUTPUT_DIR, f"py_feat_{emotion}.dfm")
        
        # Initialize final weights
        final_weights = {idx: [0.0, 0.0] for idx in FEATURES}
        for j, act_name in enumerate(action_names):
            act_strength = recipe[j] * GAIN
            for f_idx, (da, db) in ACTION_BASES[act_name].items():
                final_weights[f_idx][0] += da * act_strength
                final_weights[f_idx][1] += db * act_strength
                
        with open(dfm_path, "w") as f:
            f.write(f"# Phase 7 Action Recipe DFM for {emotion}\n")
            for idx, (a1, a2, group) in FEATURES.items():
                a, b = final_weights[idx]
                w_idx = 1.0 - a - b
                f.write(f"{group}, {idx}, {idx}, {a1}, {a2}, {w_idx:.4f}, {a:.4f}, {b:.4f}\n")
            f.write(f"4, 4, 4, 4, 4, 1.0000, 0.0000, 0.0000\n")
            f.write(f"1, 1, 1, 1, 1, 1.0000, 0.0000, 0.0000\n")
            
        # Visualize
        input_dir = os.path.abspath(os.path.dirname(BASE_IMAGE))
        input_file, output_dir_abs = os.path.basename(BASE_IMAGE), os.path.abspath(OUTPUT_DIR)
        
        cmd = [
            "nice", "-n", "10", "docker", "run", "--rm", "-u", f"{UID}:{GID}",
            "--entrypoint", "",
            "-v", f"{input_dir}:/in",
            "-v", f"{output_dir_abs}:/out",
            "-v", f"{output_dir_abs}:/deform",
            "-v", f"{MODEL_PATH_HOST}:/model.task",
            DOCKER_IMAGE, "bash", "-c",
            f"export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0 && " + 
            f"/opt/gstreamer/bin/gst-launch-1.0 -q filesrc location=/in/{input_file} ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! " + 
            f"mozza_mp model=/model.task deform=/deform/py_feat_{emotion}.dfm alpha=1.0 mls-alpha=0.5 warp-mode=per-group-roi roi-pad=64 ! " + 
            f"videoconvert ! pngenc ! filesink location=/out/result_{emotion}.png"
        ]
        print(f"Generating visualization for {emotion}...")
        subprocess.run(cmd, capture_output=True)

    print(f"Phase 7 Complete! Results in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
