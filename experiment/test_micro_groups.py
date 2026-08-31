
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_micro"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_micro"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_micro_test(name, rules, ma=2.0, pad=30):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_ma{ma}.png")
    
    with open(dfm_path, "w") as f:
        # Every rule has its own unique Group ID to keep ROI tiny
        for i, (target, anchor, weight) in enumerate(rules):
            group_id = 100 + i 
            w_anchor = weight
            w_target = 1.0 - weight
            f.write(f"{group_id}, {target}, {anchor}, {anchor}, {target}, {w_anchor:.4f}, 0.0000, {w_target:.4f}\n")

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
        f"alpha=1.0 mls-alpha={ma} mls-grid=3 warp-mode=1 roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {os.path.basename(out_path)}")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # Smile: Micro-isolated corners
    # (Target, Anchor, Weight)
    smile_rules = [(61, 123, 0.3), (291, 352, 0.3)]
    
    # Brows: Micro-isolated brows
    brow_rules = [(107, 10, 0.3), (336, 10, 0.3), (70, 151, 0.3), (300, 151, 0.3)]

    # Test varying rigidity (mls-alpha) with Micro-Groups
    run_micro_test("smile_micro_soft", smile_rules, ma=1.0)
    run_micro_test("smile_micro_stiff", smile_rules, ma=3.0)
    run_micro_test("brows_micro_soft", brow_rules, ma=1.0)
    run_micro_test("brows_micro_stiff", brow_rules, ma=3.0)

if __name__ == "__main__":
    main()
