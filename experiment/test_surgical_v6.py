
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_surgical_v6"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_surgical_v6"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_test(name, rules, pad=40, mls_grid=5, mls_alpha=1.0):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(f"# Surgical v6: {name}\n")
        # Write moving rules
        for g, target, anchor, weight in rules:
            f.write(f"{g}, {target}, {anchor}, {anchor}, {target}, {weight:.4f}, 0.0000, {(1.0-weight):.4f}\n")
            
        # Write static pins to lock the surrounding regions
        active_groups = set([r[0] for r in rules])
        pins = {
            0: [4, 152, 164], # Mouth: pin nose, chin, philtrum
            1: [4, 152, 164], 
            2: [8, 133, 362], # Brows: pin nose bridge, outer eye corners
            3: [8, 133, 362],
            4: [8, 107, 336, 123, 352], # Eyes: pin nose bridge, brows, cheeks
            5: [8, 107, 336, 123, 352]
        }
        for g in active_groups:
            if g in pins:
                for p in pins[g]:
                    f.write(f"{g}, {p}, {p}, {p}, {p}, 1.0000, 0.0000, 0.0000\n")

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

    # 1. SMILE: Pull corners to cheeks
    smile = [
        (0, 61, 123, 0.5), (0, 37, 123, 0.3), 
        (1, 291, 352, 0.5), (1, 267, 352, 0.3)
    ]
    
    # 2. FROWN: Pull corners to jaw
    frown = [
        (0, 61, 172, 0.4), (0, 43, 172, 0.3),
        (1, 291, 397, 0.4), (1, 273, 397, 0.3)
    ]

    # 3. BROW RAISE: Pull brows to forehead
    brows = [
        (2, 107, 10, 0.6), (2, 66, 10, 0.5), (2, 105, 10, 0.5),
        (3, 336, 10, 0.6), (3, 296, 10, 0.5), (3, 334, 10, 0.5)
    ]

    # 4. EYE CLOSE (Blink): Pull all upper lid points to lower lid
    blink = [
        (4, 160, 144, 0.9), (4, 159, 145, 0.9), (4, 158, 153, 0.9), (4, 157, 154, 0.9), (4, 173, 155, 0.9),
        (5, 387, 373, 0.9), (5, 386, 374, 0.9), (5, 385, 380, 0.9), (5, 384, 381, 0.9), (5, 398, 390, 0.9)
    ]

    # 5. EYE WIDEN: Pull upper lids to brows, lower lids to cheeks
    widen = [
        (4, 159, 107, 0.3), (4, 145, 123, 0.3),
        (5, 386, 336, 0.3), (5, 374, 352, 0.3)
    ]

    run_test("01_smile_v6", smile)
    run_test("02_frown_v6", frown)
    run_test("03_brows_up_v6", brows)
    run_test("04_blink_v6", blink)
    run_test("05_widen_v6", widen)

if __name__ == "__main__":
    main()
