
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
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
NUM_SAMPLES = 1500 
MAX_WORKERS = 16 

# ACTION RIG DEFINITION (Optimized Targets and Neighbors)
# (Group, Target, Anchor, Weight_Modifier)
ACTION_BASES = {
    "AU12_Smile": [(0, 61, 123, 0.4), (0, 291, 352, 0.4)],
    "AU15_Frown": [(0, 61, 172, 0.4), (0, 291, 397, 0.4)],
    "AU1_2_Brows_Up": [(1, 107, 10, 0.4), (1, 336, 10, 0.4), (1, 70, 151, 0.4), (1, 300, 151, 0.4)],
    "AU4_Brow_Furrow": [(1, 107, 8, 0.4), (1, 336, 8, 0.4)],
    "AU45_Blink": [(2, 159, 145, 1.0), (2, 386, 374, 1.0)],
    "AU26_Jaw_Drop": [(3, 152, 4, -0.15), (3, 17, 4, -0.25)],
    "AU10_Upper_Lip_Raise": [(0, 0, 4, 0.4)],
    "AU6_Cheek_Raise": [(0, 123, 172, -0.3), (0, 352, 397, -0.3)]
}

# SURGICAL NEIGHBOR PINS (to keep neighboring features stable)
NEIGHBOR_PINS = {
    0: [4, 164, 197], # Mouth group -> pin nose
    1: [8, 168, 133, 362], # Brow group -> pin nose bridge and eye corners
    2: [107, 336, 123, 352], # Eye group -> pin brows and cheeks
    3: [4, 0, 133, 362] # Jaw group -> pin nose and mouth top
}

UID, GID = os.getuid(), os.getgid()

def is_valid_image(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0: return False
    try:
        with Image.open(path) as img: img.verify()
        return True
    except: return False

def generate_soft_rig_dfm(filename):
    # 1. Randomize Action Amplitudes (Standard Normal)
    action_amps = {name: np.random.normal(0, 0.5) for name in ACTION_BASES}
    
    # 2. Randomize Meta-Parameters
    alpha = np.random.uniform(1.0, 2.0)
    mls_alpha = np.random.uniform(0.8, 1.8)
    
    # 3. Consolidate Landmark Weights
    # landmark_idx -> { group: [w_anchor, w_target] }
    lm_weights = {}
    
    for act_name, rules in ACTION_BASES.items():
        amp = action_amps[act_name]
        for group, target, anchor, weight_mod in rules:
            if target not in lm_weights: lm_weights[target] = {}
            if group not in lm_weights[target]: lm_weights[target][group] = [0.0, 1.0]
            
            w_move = weight_mod * amp
            lm_weights[target][group][0] += w_move
            lm_weights[target][group][1] -= w_move

    with open(filename, "w") as f:
        f.write(f"# Phase 10 Soft Rig\n")
        # Write Movements
        for target, groups in lm_weights.items():
            for group, weights in groups.items():
                # group, index, t0, t1, t2, a, b, c
                # Target = W0*Anchor + W2*Target
                # We use t0=anchor, t1=anchor, t2=target
                f.write(f"{group}, {target}, {target}, {target}, {target}, 0.0000, 0.0000, 1.0000\n") # Placeholder base
                # Real rule:
                # To follow target = a*L[t0] + b*L[t1] + c*L[t2]
                # If we want to move L[target] towards L[anchor]:
                # T0=Anchor, T1=Anchor, T2=Target. a=Weight, b=0, c=1-Weight
                # Wait, the rule is group, index, t0, t1, t2, a, b, c
                # I'll re-verify the indices for the Action Base
                pass
        
        # Clean rewrite of rule writing for clarity
        f.seek(0)
        f.truncate()
        f.write("# Phase 10 Clean Rules\n")
        
        # Action rules
        for act_name, rules in ACTION_BASES.items():
            amp = action_amps[act_name]
            for group, target, anchor, weight_mod in rules:
                w = weight_mod * amp
                # Target = w*L[anchor] + (1-w)*L[target]
                f.write(f"{group}, {target}, {anchor}, {anchor}, {target}, {w:.4f}, 0.0000, {(1.0-w):.4f}\n")
        
        # Surgical pins
        for group, pins in NEIGHBOR_PINS.items():
            for pin in pins:
                f.write(f"{group}, {pin}, {pin}, {pin}, {pin}, 1.0000, 0.0000, 0.0000\n")
                
    return action_amps, alpha, mls_alpha

def run_transformation(i):
    dfm_path = os.path.join(DFM_DIR, f"noise_{i:04d}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"trans_{i:04d}.png")
    amps, alpha, mls_alpha = generate_soft_rig_dfm(dfm_path)
    
    cmd = [
        "nice", "-n", 10, "docker", "run", "--rm", "-u", f"{UID}:{GID}", "--entrypoint", "",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        "-v", f"{MODEL_PATH_HOST}:/model.task",
        DOCKER_IMAGE, "bash", "-c",
        f"export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0 && " + 
        f"/opt/gstreamer/bin/gst-launch-1.0 -q filesrc location=/in/test_image.jpg ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! " + 
        f"mozza_mp model=/model.task deform=/deform/{os.path.basename(dfm_path)} " + 
        f"alpha={alpha:.2f} mls-alpha={mls_alpha:.2f} mls-grid=3 warp-mode=1 roi-pad=120 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        if is_valid_image(out_path):
            return {"amps": amps, "alpha": alpha, "mls_alpha": mls_alpha}
    except: pass
    return None

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)
    print(f"Generating 1500 'Soft-Rig' images with Meta-Parameter noise...")
    all_data = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_transformation, i): i for i in range(NUM_SAMPLES)}
        for future in futures:
            res = future.result()
            if res: all_data[futures[future]] = res
            if futures[future] % 100 == 0: print(f"Progress: {futures[future]}/{NUM_SAMPLES}")
            
    with open("experiment/results/action_data_final.json", "w") as f:
        json.dump(all_data, f)
    print(f"Done! {len(all_data)} valid images in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
