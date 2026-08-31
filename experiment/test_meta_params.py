
import os
import subprocess
import numpy as np

DOCKER_IMAGE = "mp_plugins_test:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_meta"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_meta"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

# FULL FACE CONTOUR (36 points to bolt the face shape)
CONTOUR_PINS = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 
    377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

def generate_dfm_with_rig(name, rules):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    with open(dfm_path, "w") as f:
        f.write(f"# Meta Test Rig: {name}\n")
        
        # 1. Write Action Rules
        for group, target, anchor, weight in rules:
            w_anchor = weight
            w_target = 1.0 - weight
            f.write(f"{group}, {target}, {anchor}, {anchor}, {target}, {w_anchor:.4f}, 0.0000, {w_target:.4f}\n")
            
        # 2. Bolt the entire contour for ALL active groups
        active_groups = set([r[0] for r in rules])
        for group in active_groups:
            for pin in CONTOUR_PINS:
                f.write(f"{group}, {pin}, {pin}, {pin}, {pin}, 1.0000, 0.0000, 0.0000\n")
            # Also pin the nose for mid-face stability
            f.write(f"{group}, 4, 4, 4, 4, 1.0000, 0.0000, 0.0000\n")
                
    return dfm_path

def run_meta_test(name, rules, alpha=1.0, mls_alpha=1.4, roi_pad=100):
    dfm_path = generate_dfm_with_rig(name, rules)
    out_path = os.path.join(OUTPUT_DIR, f"{name}_a{alpha}_ma{mls_alpha}.png")
    
    cmd = [
        "docker", "run", "--rm", "-u", f"{UID}:{GID}", "--entrypoint", "",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        "-v", f"{MODEL_PATH_HOST}:/model.task",
        DOCKER_IMAGE, "bash", "-c",
        f"export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0 && " + 
        f"/opt/gstreamer/bin/gst-launch-1.0 -q filesrc location=/in/test_image.jpg ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! " + 
        f"mozza_mp model=/model.task deform=/deform/{os.path.basename(dfm_path)} " + 
        f"alpha={alpha} mls-alpha={mls_alpha} mls-grid=3 warp-mode=1 roi-pad={roi_pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {os.path.basename(out_path)}")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # Define some core test actions
    smile_rules = [(0, 61, 123, 0.4), (0, 291, 352, 0.4)]
    brow_rules = [(1, 107, 10, 0.4), (1, 336, 10, 0.4), (1, 70, 151, 0.4), (1, 300, 151, 0.4)]
    blink_rules = [(2, 159, 145, 0.6), (2, 386, 374, 0.6), (2, 145, 159, 0.4), (2, 374, 386, 0.4)]

    # 10 Iterative Meta-parameter tests
    tests = [
        ("smile_soft", smile_rules, 1.0, 0.5, 100),   # Soft warp
        ("smile_rigid", smile_rules, 1.0, 2.5, 100),  # Stiff warp
        ("smile_intense", smile_rules, 2.5, 1.5, 100),# High alpha
        
        ("brows_bolted", brow_rules, 1.0, 1.5, 100),  # Should NOT change face shape
        ("brows_soft", brow_rules, 1.0, 0.5, 100),    
        ("brows_tight", brow_rules, 1.0, 1.5, 40),    # Small pad
        
        ("blink_natural", blink_rules, 1.0, 1.0, 80),
        ("blink_stiff", blink_rules, 1.0, 2.5, 80),
        
        ("combo_1", smile_rules + brow_rules, 1.2, 1.2, 120),
        ("combo_2", smile_rules + blink_rules, 1.5, 1.0, 120)
    ]

    for name, rules, a, ma, pad in tests:
        run_meta_test(name, rules, a, ma, pad)

if __name__ == "__main__":
    main()
