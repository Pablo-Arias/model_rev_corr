
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_surgical_v5"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_surgical_v5"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_test(name, rules, pad=24, mls_grid=5, mls_alpha=1.4):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(f"# Surgical v5: {name}\n")
        for g, idx, t0, t1, t2, a, b, c in rules:
            f.write(f"{g}, {idx}, {t0}, {t1}, {t2}, {a:.4f}, {b:.4f}, {c:.4f}\n")
    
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
        f"alpha=1.0 mls-alpha={mls_alpha} mls-grid={mls_grid} warp-mode=1 roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # 1. VERIFIED SMILE (Projection away from inner lips)
    # Using exact parameters that worked previously
    smile_rules = [
        (0, 61,  146, 91,  61,  -0.55, -0.55, 2.10),
        (1, 291, 375, 321, 291, -0.55, -0.55, 2.10)
    ]
    
    # 2. FROWN PROJECTION (Push corners away from top lip 0)
    # Target = 61 + 0.6*(61-0) => 1.6*61 - 0.6*0
    frown_rules = [
        (0, 61,  0, 0, 61,  -0.50, 0.00, 1.50),
        (1, 291, 0, 0, 291, -0.50, 0.00, 1.50)
    ]

    # 3. BROWS UP PROJECTION (Push brows away from eyelids)
    brows_rules = [
        (2, 107, 159, 159, 107, -0.60, 0.00, 1.60),
        (2, 70,  145, 145, 70,  -0.60, 0.00, 1.60),
        (3, 336, 386, 386, 336, -0.60, 0.00, 1.60),
        (3, 300, 374, 374, 300, -0.60, 0.00, 1.60)
    ]

    # 4. BLINK PROJECTION (Push upper lids away from brows, push lower lids away from cheeks)
    blink_rules = [
        # Left eye
        (4, 159, 107, 107, 159, -0.50, 0.00, 1.50), # Upper lid pushed down from brow
        (4, 145, 123, 123, 145, -0.40, 0.00, 1.40), # Lower lid pushed up from cheek
        # Right eye
        (5, 386, 336, 336, 386, -0.50, 0.00, 1.50), # Upper lid pushed down from brow
        (5, 374, 352, 352, 374, -0.40, 0.00, 1.40)  # Lower lid pushed up from cheek
    ]

    run_test("01_smile_proj", smile_rules)
    run_test("02_frown_proj", frown_rules)
    run_test("03_brows_up_proj", brows_rules)
    run_test("04_blink_proj", blink_rules)

if __name__ == "__main__":
    main()
