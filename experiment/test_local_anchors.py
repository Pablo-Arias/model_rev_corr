
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_local"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_local"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_local_test(name, rules, alpha=1.0, mls_alpha=1.4, pad=24):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(f"# Local Anchor Test: {name}\n")
        for g, target, a1, a2, w in rules:
            # We use the Target point itself as the third anchor (t2)
            # Target_Pos = w*L[a1] + 0.0*L[a2] + (1-w)*L[target]
            f.write(f"{g}, {target}, {a1}, {a2}, {target}, {w:.4f}, 0.0000, {(1.0-w):.4f}\n")
            # Add a local static pin in the same group for stability
            # We pin the other anchor or a nearby point
            f.write(f"{g}, {a2}, {a2}, {a2}, {a2}, 1.0000, 0.0000, 0.0000\n")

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
        f"alpha={alpha} mls-alpha={mls_alpha} mls-grid=5 warp-mode=1 roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {os.path.basename(out_path)}")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # (Group, Target, Anchor_Move, Anchor_Pin, Weight)
    actions = {
        # Smile: Corner (61) moves toward Point 91 (just above it)
        "01_smile_local": [(0, 61, 91, 146, 0.4), (1, 291, 321, 375, 0.4)],
        
        # Frown: Corner (61) moves toward Point 146 (below it)
        "02_frown_local": [(0, 61, 146, 91, 0.4), (1, 291, 375, 321, 0.4)],
        
        # Brow Raise: Brow (107) moves toward Point 66 (directly above)
        "03_brows_local": [(2, 107, 66, 108, 0.4), (3, 336, 296, 337, 0.4)],
        
        # Blink: Upper lid (159) moves toward lower lid (145)
        "04_blink_local": [(4, 159, 145, 153, 0.8), (5, 386, 374, 380, 0.8)],
        
        # Subtle variations of MLS Alpha (Rigidity)
        "05_smile_soft":  [(0, 61, 91, 146, 0.4), (1, 291, 321, 375, 0.4)], # Will run with ma=1.2
        "06_smile_rigid": [(0, 61, 91, 146, 0.4), (1, 291, 321, 375, 0.4)], # Will run with ma=1.6
    }

    # Standard defaults
    run_local_test("01_smile_local", actions["01_smile_local"])
    run_local_test("02_frown_local", actions["02_frown_local"])
    run_local_test("03_brows_local", actions["03_brows_local"])
    run_local_test("04_blink_local", actions["04_blink_local"])
    
    # Meta-param variations
    run_local_test("05_smile_soft",  actions["05_smile_soft"], mls_alpha=1.2)
    run_local_test("06_smile_rigid", actions["06_smile_rigid"], mls_alpha=1.6)

if __name__ == "__main__":
    main()
