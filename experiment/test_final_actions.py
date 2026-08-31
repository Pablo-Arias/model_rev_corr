
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_final_actions"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_final_actions"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_test(name, rules, pad=64):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(f"# Final Action: {name}\n")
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
        f"alpha=2.0 mls-alpha=1.0 mls-grid=3 warp-mode=1 roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # 1. VERIFIED SMILE (Push corners away from inner lips)
    smile = [
        (0, 61,  146, 91,  61,  -0.55, -0.55, 2.10),
        (1, 291, 375, 321, 291, -0.55, -0.55, 2.10)
    ]
    
    # 2. FROWN (Push corners away from upper cheeks 123/352)
    # Target = Target + 0.6 * (Target - Anchor) -> a=-0.6, c=1.6
    frown = [
        (0, 61,  123, 123, 61,  -0.60, 0.00, 1.60),
        (1, 291, 352, 352, 291, -0.60, 0.00, 1.60)
    ]
    
    # 3. BROW RAISE (Push brows away from eyes 159/386)
    # Target = Target + 0.8 * (Target - Eye) -> a=-0.8, c=1.8
    brows_up = [
        (2, 107, 159, 159, 107, -0.80, 0.00, 1.80),
        (3, 336, 386, 386, 336, -0.80, 0.00, 1.80),
        (4, 70,  145, 145, 70,  -0.80, 0.00, 1.80), # Outer brows pushed away from lower eye
        (5, 300, 374, 374, 300, -0.80, 0.00, 1.80)
    ]

    # 4. EYE CLOSE / BLINK
    # With alpha=2.0, to reach exactly halfway between upper/lower lids, we use weight 0.5
    # Dest = Current + 2.0 * (0.5*Lower + 0.5*Upper - Upper) = Lower
    # Target = 0.5*Lower(145) + 0.5*Upper(159)
    blink = [
        (6, 159, 145, 145, 159, 0.50, 0.00, 0.50),
        (7, 386, 374, 374, 386, 0.50, 0.00, 0.50),
        (6, 160, 163, 163, 160, 0.50, 0.00, 0.50),
        (7, 387, 390, 390, 387, 0.50, 0.00, 0.50)
    ]

    # 5. EYE WIDEN
    # Push upper lids AWAY from lower lids
    # Target = Upper + 0.4*(Upper - Lower) -> a=-0.4, c=1.4
    widen = [
        (6, 159, 145, 145, 159, -0.40, 0.00, 1.40),
        (7, 386, 374, 374, 386, -0.40, 0.00, 1.40)
    ]

    run_test("01_smile", smile, pad=64)
    run_test("02_frown", frown, pad=64)
    run_test("03_brows_up", brows_up, pad=64)
    run_test("04_eye_close", blink, pad=32) # Tight pad for eyes
    run_test("05_eye_widen", widen, pad=32)

if __name__ == "__main__":
    main()
