
import os
import subprocess
import numpy as np

# Configuration
DOCKER_IMAGE = "mp_plugins_test:latest" # Returning to stable image
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_isolated"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_test"
# In this image, the model is at /mp_plugins/face_landmarker.task
MODEL_PATH_INT = "/mp_plugins/face_landmarker.task"

# CORRECTED RIG: Target is T2 (the last index in the triplet)
# Mapping: Target: (Anchor1, Anchor2, Group)
RIG = {
    61:  (146, 91,  0), # L Mouth Corner
    291: (375, 321, 1), # R Mouth Corner
    0:   (11,  37,  0), # Upper Lip Mid
    17:  (18,  84,  0), # Lower Lip Mid
    107: (66,  108, 2), # L Inner Brow
    336: (296, 337, 3), # R Inner Brow
    70:  (63,  105, 2), # L Outer Brow
    300: (293, 334, 3), # R Outer Brow
    159: (145, 133, 4), # L Upper lid
    145: (159, 133, 4), # L Lower lid
}

UID, GID = os.getuid(), os.getgid()

def run_test(name, displacements):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(f"# Isolated Test Corrected: {name}\n")
        for idx, (a1, a2, group) in RIG.items():
            # w2 is the weight for the target point itself (idx)
            # w0, w1 are weights for anchors
            # Based on smile.dfm: T0, T1, T2, A, B, C
            # Triplet is (a1, a2, idx)
            # Weights are (w0, w1, w2)
            w0, w1 = displacements.get(idx, (0.0, 0.0))
            w2 = 1.0 - w0 - w1
            f.write(f"{group}, {idx}, {a1}, {a2}, {idx}, {w0:.4f}, {w1:.4f}, {w2:.4f}\n")

    cmd = [
        "docker", "run", "--rm", "-u", f"{UID}:{GID}",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        DOCKER_IMAGE, "gst-launch-1.0", "-q",
        "filesrc", "location=/in/test_image.jpg", "!", "jpegdec", "!", "videoconvert", "!", "video/x-raw,format=RGBA", "!",
        "mozza_mp", f"model={MODEL_PATH_INT}", f"deform=/deform/{os.path.basename(dfm_path)}", 
        "alpha=1.0", "mls-alpha=0.5", "warp-mode=per-group-roi", "roi-pad=100", "!", 
        "videoconvert", "!", "pngenc", "!", "filesink", f"location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # In smile.dfm, A=-0.55, B=-0.55, C=2.10 means it's pushed AWAY from anchors
    # 1. Extreme Smile (Push AWAY from upper anchors)
    run_test("01_smile", {61: (-0.8, -0.8), 291: (-0.8, -0.8)})
    
    # 2. High Brow Raise (Push AWAY from below? No, pull TOWARDS top)
    # If anchors are above, use positive weights to pull.
    run_test("02_brows_up", {107: (0.5, 0.5), 336: (0.5, 0.5)})
    
    # 3. Wide Mouth Open
    run_test("04_mouth_open", {17: (-1.0, 0.0)})

if __name__ == "__main__":
    main()
