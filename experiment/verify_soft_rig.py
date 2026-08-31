
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_soft_rig"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_soft_rig"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

# SURGICAL NEIGHBOR PINS (Pinning only what must not move)
NEIGHBOR_PINS = {
    0: [4, 164, 197], # Mouth group -> pin nose tip/bridge
    1: [8, 168, 133, 362], # Brow group -> pin nose bridge and eye corners
    2: [107, 336, 123, 352], # Eye group -> pin brows and cheeks
    3: [4, 0, 133, 362] # Jaw group -> pin nose and mouth top
}

def generate_dfm(name, rules):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    with open(dfm_path, "w") as f:
        f.write(f"# Surgical Pin Test: {name}\n")
        # 1. Action Rules: group, index, t0, t1, t2, a, b, c
        for group, target, anchor, weight in rules:
            f.write(f"{group}, {target}, {anchor}, {anchor}, {target}, {weight:.4f}, 0.0000, {(1.0-weight):.4f}\n")
        # 2. Surgical Pins
        active_groups = set([r[0] for r in rules])
        for g in active_groups:
            if g in NEIGHBOR_PINS:
                for pin in NEIGHBOR_PINS[g]:
                    f.write(f"{g}, {pin}, {pin}, {pin}, {pin}, 1.0000, 0.0000, 0.0000\n")
    return dfm_path

def run_test(name, rules, alpha=1.5, mls_alpha=1.2):
    dfm_path = generate_dfm(name, rules)
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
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
        f"alpha={alpha} mls-alpha={mls_alpha} mls-grid=3 warp-mode=1 roi-pad=120 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    test_actions = {
        "01_smile": [(0, 61, 123, 0.4), (0, 291, 352, 0.4)],
        "02_frown": [(0, 61, 172, 0.4), (0, 291, 397, 0.4)],
        "03_brow_raise": [(1, 107, 10, 0.4), (1, 336, 10, 0.4), (1, 70, 151, 0.4), (1, 300, 151, 0.4)],
        "04_brow_furrow": [(1, 107, 8, 0.4), (1, 336, 8, 0.4)],
        "05_blink": [(2, 159, 145, 1.0), (2, 386, 374, 1.0)],
        "06_jaw_drop": [(3, 152, 4, -0.15), (3, 17, 4, -0.25)],
        "07_lip_up": [(0, 0, 4, 0.4)],
        "08_cheek_raise": [(0, 123, 172, -0.3), (0, 352, 397, -0.3)],
        "09_mouth_stretch": [(0, 61, 287, 0.3), (0, 291, 57, 0.3)], # pulling corners out towards ears
        "10_pucker": [(0, 61, 13, 0.4), (0, 291, 13, 0.4)]
    }

    for name, rules in test_actions.items():
        run_test(name, rules)

if __name__ == "__main__":
    main()
