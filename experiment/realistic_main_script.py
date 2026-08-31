
import os
import numpy as np
import subprocess
import json
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import time

# FINAL EXPERIMENT CONFIGURATION
DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/images_final"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_final"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
NUM_SAMPLES = 1500 
MAX_WORKERS = 16 

UID, GID = os.getuid(), os.getgid()

def is_valid_image(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0: return False
    try:
        with Image.open(path) as img: img.verify()
        return True
    except: return False

# Verified V6 Actions
# Format: (Group, Target, Anchor, BaseWeight)
SMILE_L = [(0, 61, 123, 0.5), (0, 37, 123, 0.3)]
SMILE_R = [(1, 291, 352, 0.5), (1, 267, 352, 0.3)]
FROWN_L = [(0, 61, 172, 0.4), (0, 43, 172, 0.3)]
FROWN_R = [(1, 291, 397, 0.4), (1, 273, 397, 0.3)]
BROW_L  = [(2, 107, 10, 0.6), (2, 66, 10, 0.5), (2, 105, 10, 0.5)]
BROW_R  = [(3, 336, 10, 0.6), (3, 296, 10, 0.5), (3, 334, 10, 0.5)]
BLINK_L = [(4, 160, 144, 0.9), (4, 159, 145, 0.9), (4, 158, 153, 0.9), (4, 157, 154, 0.9), (4, 173, 155, 0.9)]
BLINK_R = [(5, 387, 373, 0.9), (5, 386, 374, 0.9), (5, 385, 380, 0.9), (5, 384, 381, 0.9), (5, 398, 390, 0.9)]

ACTIONS = {
    "Smile": SMILE_L + SMILE_R,
    "Frown": FROWN_L + FROWN_R,
    "Brow_Raise": BROW_L + BROW_R,
    "Blink": BLINK_L + BLINK_R
}

# Verified V6 Static Pins
STATIC_PINS = {
    0: [4, 152, 164], 
    1: [4, 152, 164], 
    2: [8, 133, 362], 
    3: [8, 133, 362],
    4: [8, 107, 336, 123, 352], 
    5: [8, 107, 336, 123, 352]
}

def generate_dfm(filename):
    # Randomize action intensities (Standard Normal, scaled)
    # We clip to [-1.0, 1.0] to prevent extreme anatomical folding
    action_amps = {
        name: np.clip(np.random.normal(0, 0.5), -1.0, 1.0) 
        for name in ACTIONS
    }
    
    # We allow negative intensities! A negative blink is a widening. A negative smile is a slight pucker.
    # Accumulate weights for each target point
    # target_idx -> { group: { anchor_idx: weight } }
    point_rules = {}
    
    for act_name, rules in ACTIONS.items():
        intensity = action_amps[act_name]
        for g, target, anchor, base_weight in rules:
            if target not in point_rules: point_rules[target] = {}
            if g not in point_rules[target]: point_rules[target][g] = {}
            if anchor not in point_rules[target][g]: point_rules[target][g][anchor] = 0.0
            
            point_rules[target][g][anchor] += (base_weight * intensity)

    with open(filename, "w") as f:
        f.write("# Phase Final (V6 Rig) DFM\n")
        
        for target, groups in point_rules.items():
            for g, anchors in groups.items():
                # We can have up to 2 anchors per target in our simple DFM format (t0, t1)
                anchor_list = list(anchors.keys())
                if len(anchor_list) == 0:
                    continue
                elif len(anchor_list) == 1:
                    a1 = anchor_list[0]
                    a2 = anchor_list[0]
                    w1 = anchors[a1]
                    w2 = 0.0
                else:
                    a1 = anchor_list[0]
                    a2 = anchor_list[1]
                    w1 = anchors[a1]
                    w2 = anchors[a2]
                
                w_target = 1.0 - w1 - w2
                f.write(f"{g}, {target}, {a1}, {a2}, {target}, {w1:.4f}, {w2:.4f}, {w_target:.4f}\n")
                
        # Add static pins
        for g, pins in STATIC_PINS.items():
            for p in pins:
                f.write(f"{g}, {p}, {p}, {p}, {p}, 1.0000, 0.0000, 0.0000\n")
                
    return action_amps

def run_transformation(i):
    dfm_path = os.path.join(DFM_DIR, f"noise_{i:04d}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"trans_{i:04d}.png")
    
    # Skip if already perfectly valid
    if is_valid_image(out_path):
        return None # We'll collect the amps later or assume they are stored. For this clean run, we overwrite or generate fresh.

    amps = generate_dfm(dfm_path)
    
    cmd = [
        "nice", "-n", "10", "docker", "run", "--rm", "-u", f"{UID}:{GID}", "--entrypoint", "",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        "-v", f"{MODEL_PATH_HOST}:/model.task",
        DOCKER_IMAGE, "bash", "-c",
        f"export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0 && " + 
        f"/opt/gstreamer/bin/gst-launch-1.0 -q filesrc location=/in/test_image.jpg ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! " + 
        f"mozza_mp model=/model.task deform=/deform/{os.path.basename(dfm_path)} " + 
        f"alpha=1.0 mls-alpha=1.0 mls-grid=5 warp-mode=1 roi-pad=40 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    try:
        subprocess.run(cmd, capture_output=True) # removed check=True to avoid crashing ThreadPool on random docker errors
        if is_valid_image(out_path):
            return amps
    except: pass
    return None

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)
    
    print("Cleaning output directories for FINAL run...")
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith(".png"): os.remove(os.path.join(OUTPUT_DIR, f))
    
    print(f"Generating {NUM_SAMPLES} transformations with VERIFIED V6 RIG...")
    all_data = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_transformation, i): i for i in range(NUM_SAMPLES)}
        for future in futures:
            i = futures[future]
            try:
                res = future.result()
                if res: 
                    all_data[i] = res
                    completed += 1
                    if completed % 50 == 0: print(f"Progress: {completed}/{NUM_SAMPLES}")
            except Exception as e: print(f"Error {i}: {e}")
            
    with open("experiment/results/action_data_final.json", "w") as f:
        json.dump(all_data, f)
    print(f"Done! {len(all_data)} valid images in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
