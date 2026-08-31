
import os
import subprocess

# Configuration
DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/morphology_results"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_morphology"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_morph_rule(name, rules, warp_mode="global", pad=64):
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)
    
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(f"# Modular Trait: {name}\n")
        for g, idx, t0, t1, t2, a, b, c in rules:
            f.write(f"{g}, {idx}, {t0}, {t1}, {t2}, {a:.4f}, {b:.4f}, {c:.4f}\n")
        # Stability Pins
        f.write("0, 4, 4, 4, 4, 1.000, 0.000, 0.000\n")   # Nose tip
        f.write("0, 168, 168, 168, 168, 1.000, 0.000, 0.000\n") # Nose bridge
    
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
        f"alpha=1.0 mls-alpha=1.2 mls-grid=5 warp-mode={warp_mode} roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    # DOMINANT
    run_morph_rule("dominant_jaw", [(0, 172, 4, 4, 172, -0.3, 0.0, 1.3), (0, 397, 4, 4, 397, -0.3, 0.0, 1.3)], "global")
    run_morph_rule("dominant_brows", [(0, 107, 159, 159, 107, 0.5, 0.0, 0.5), (0, 336, 386, 386, 336, 0.5, 0.0, 0.5)], "per-group-roi", 64)
    run_morph_rule("dominant_lips", [(0, 0, 13, 13, 0, 0.5, 0.0, 0.5), (0, 17, 13, 13, 17, 0.5, 0.0, 0.5)], "per-group-roi", 40)
    
    # SUBMISSIVE
    run_morph_rule("submissive_jaw", [(0, 172, 4, 4, 172, 0.2, 0.0, 0.8), (0, 397, 4, 4, 397, 0.2, 0.0, 0.8)], "global")
    run_morph_rule("submissive_brows", [(0, 107, 10, 10, 107, 0.5, 0.0, 0.5), (0, 336, 10, 10, 336, 0.5, 0.0, 0.5)], "per-group-roi", 64)
    # Refined Eye Widening (away from center of pupil)
    run_morph_rule("submissive_eyes", [
        (0, 159, 145, 145, 159, -0.3, 0.0, 1.3), # L Upper up
        (0, 145, 159, 159, 145, -0.2, 0.0, 1.2), # L Lower down
        (1, 386, 374, 374, 386, -0.3, 0.0, 1.3), # R Upper up
        (1, 374, 386, 386, 374, -0.2, 0.0, 1.2)  # R Lower down
    ], "per-group-roi", 32)

if __name__ == "__main__":
    main()
