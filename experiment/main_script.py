
import os
import numpy as np
import subprocess
import json
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import time

# Configuration
PLUGIN_REPO_DIR = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/images"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms"
MODEL_PATH = os.path.join(PLUGIN_REPO_DIR, "face_landmarker.task")
PLUGIN_SO_DIR = os.path.join(PLUGIN_REPO_DIR, "mp-out/out/plugins")
NUM_SAMPLES = 1500 
MAX_WORKERS = 24 # Leveraging 32-core CPU
NOISE_SCALE = 0.25 

# Landmarks
FEATURES = {
    61:  (146, 91,  0, "L Mouth Corner"),
    291: (375, 321, 0, "R Mouth Corner"),
    0:   (11,  37,  0, "Upper Lip Mid"),
    17:  (18,  84,  0, "Lower Lip Mid"),
    37:  (0,   72,  0, "L Upper Lip Side"),
    267: (0,   302, 0, "R Upper Lip Side"),
    84:  (17,  91,  0, "L Lower Lip Side"),
    314: (17,  321, 0, "R Lower Lip Side"),
    107: (66,  108, 1, "L Inner Brow"),
    336: (296, 337, 2, "R Inner Brow"),
    70:  (63,  105, 1, "L Outer Brow"),
    300: (293, 334, 2, "R Outer Brow"),
    105: (107, 52,  1, "L Brow Top"),
    334: (336, 282, 2, "R Brow Top"),
    159: (145, 133, 1, "L Upper Eyelid"),
    145: (159, 133, 1, "L Lower Eyelid"),
    386: (374, 362, 2, "R Upper Eyelid"),
    374: (386, 362, 2, "R Lower Eyelid"),
    123: (147, 50,  3, "L Upper Cheek"),
    352: (376, 280, 4, "R Upper Cheek"),
    205: (123, 116, 3, "L Lower Cheek"),
    425: (352, 345, 4, "R Lower Cheek"),
    4:   (1,   5,   5, "Nose Tip"),
    1:   (4,   197, 5, "Nose Bridge"),
}

def is_valid_image(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

def generate_dfm(filename, noise_scale=NOISE_SCALE):
    if os.path.exists(filename):
        weights_data = {}
        with open(filename, "r") as f:
            for line in f:
                if line.startswith("#") or not line.strip(): continue
                parts = line.split(",")
                idx = int(parts[1])
                w_a1 = float(parts[6])
                w_a2 = float(parts[7])
                weights_data[idx] = (w_a1, w_a2)
        return weights_data

    with open(filename, "w") as f:
        f.write("# Group, Index, T0, T1, T2, A, B, C\n")
        weights_data = {}
        for idx, (a1, a2, group, desc) in FEATURES.items():
            a = np.random.normal(0, noise_scale)
            b = np.random.normal(0, noise_scale)
            w_idx = 1.0 - a - b
            f.write(f"{group}, {idx}, {idx}, {a1}, {a2}, {w_idx:.4f}, {a:.4f}, {b:.4f}\n")
            weights_data[idx] = (a, b)
    return weights_data

def run_transformation(image_idx):
    dfm_path = os.path.join(DFM_DIR, f"noise_{image_idx:04d}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"trans_{image_idx:04d}.png")
    
    weights = generate_dfm(dfm_path)
    
    input_dir = os.path.dirname(INPUT_IMAGE)
    input_file = os.path.basename(INPUT_IMAGE)
    output_dir = os.path.dirname(out_path)
    output_file = os.path.basename(out_path)
    dfm_dir = os.path.dirname(dfm_path)
    dfm_file = os.path.basename(dfm_path)
    
    for attempt in range(2):
        # Using nice -n 10 to be a good citizen on the OS
        cmd = [
            "nice", "-n", "10", "docker", "run", "--rm",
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
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            if is_valid_image(out_path):
                return weights
        except:
            time.sleep(0.5)
    return None

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)
    if not os.path.exists("experiment/results"): os.makedirs("experiment/results")
    
    print("Checking existing images...")
    to_generate = []
    all_weights = {}
    
    with ThreadPoolExecutor(max_workers=32) as executor:
        paths = [os.path.join(OUTPUT_DIR, f"trans_{i:04d}.png") for i in range(NUM_SAMPLES)]
        results = list(executor.map(is_valid_image, paths))
        
    for i, valid in enumerate(results):
        if valid:
            all_weights[i] = generate_dfm(os.path.join(DFM_DIR, f"noise_{i:04d}.dfm"))
        else:
            to_generate.append(i)
            
    print(f"Valid images: {len(all_weights)}. To generate/repair: {len(to_generate)}")
    
    if to_generate:
        print(f"Generating {len(to_generate)} transformations using {MAX_WORKERS} workers...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(run_transformation, i): i for i in to_generate}
            for future in futures:
                i = futures[future]
                try:
                    weights = future.result()
                    if weights:
                        all_weights[i] = weights
                except Exception as e:
                    print(f"Exception for index {i}: {e}")
            
    with open("experiment/results/random_weights.json", "w") as f:
        json.dump(all_weights, f)
    
    print(f"Done! Total valid images: {len(all_weights)}")

if __name__ == "__main__":
    main()
