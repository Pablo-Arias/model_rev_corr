
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_surgical_v3"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_surgical_v3"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_stabilized_test(name, rules):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(f"# Stabilized Rig: {name}\n")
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
        f"alpha=1.5 mls-alpha=1.4 mls-grid=3 warp-mode=per-group-roi roi-pad=30 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # 1. STABILIZED FROWN (Pulling corners 30% toward the jaw)
    # Target(61) -> Anchor(172). w=0.3
    frown = [
        (10, 61,  172, 172, 61,  0.30, 0.00, 0.70),
        (11, 291, 397, 397, 291, 0.30, 0.00, 0.70)
    ]
    
    # 2. STABILIZED BROW RAISE (Pulling toward forehead pins)
    # Target(107) -> Anchor(66). w=0.4
    brows = [
        (20, 107, 66, 66, 107, 0.40, 0.00, 0.60),
        (21, 336, 296, 296, 336, 0.40, 0.00, 0.60)
    ]
    
    # 3. STABILIZED BLINK (Upper lid to Lower lid)
    # 159 -> 145
    blink = [
        (30, 159, 145, 145, 159, 0.80, 0.00, 0.20),
        (31, 386, 374, 374, 386, 0.80, 0.00, 0.20)
    ]

    run_stabilized_test("01_frown_stable", frown)
    run_stabilized_test("02_brows_stable", brows)
    run_stabilized_test("03_blink_stable", blink)

if __name__ == "__main__":
    main()
