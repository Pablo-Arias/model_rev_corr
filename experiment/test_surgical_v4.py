
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_surgical_v4"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_surgical_v4"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_test(name, rules, pad=100, mls_grid=10, mls_alpha=1.0):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(f"# Surgical v4: {name}\n")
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

    # 1. FROWN PULL (Targeting jaw points 172, 397)
    # Target = a*t0 + b*t1 + c*t2. 
    # Here we use t0=anchor, t1=anchor, t2=target. a=w, b=0, c=1-w.
    frown = [
        (10, 61,  172, 172, 61,  0.30, 0.00, 0.70),
        (11, 291, 397, 397, 291, 0.30, 0.00, 0.70)
    ]
    
    # 2. BROWS UP (Targeting forehead points 10, 151)
    brows = [
        (20, 107, 10, 10, 107, 0.50, 0.00, 0.50),
        (21, 336, 10, 10, 336, 0.50, 0.00, 0.50),
        (22, 70, 151, 151, 70, 0.50, 0.00, 0.50),
        (23, 300, 151, 151, 300, 0.50, 0.00, 0.50)
    ]
    
    # 3. BLINK FULL (Upper lid points moving to lower lid points)
    blink = [
        (30, 160, 163, 163, 160, 0.8, 0.0, 0.2),
        (30, 159, 145, 145, 159, 0.8, 0.0, 0.2),
        (30, 158, 153, 153, 158, 0.8, 0.0, 0.2),
        (31, 387, 390, 390, 387, 0.8, 0.0, 0.2),
        (31, 386, 374, 374, 386, 0.8, 0.0, 0.2),
        (31, 385, 380, 380, 385, 0.8, 0.0, 0.2)
    ]

    run_test("01_frown_smooth", frown)
    run_test("02_brows_smooth", brows)
    run_test("03_blink_smooth", blink)

if __name__ == "__main__":
    main()
