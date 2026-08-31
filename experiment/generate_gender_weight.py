
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/morphology_results"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_morphology"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_morph_v6(name, rules, warp_mode="global", pad=64, ma=1.2):
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)
    
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(f"# Subtle Social Perception Axis: {name}\n")
        for g, idx, t0, t1, t2, a, b, c in rules:
            f.write(f"{g}, {idx}, {t0}, {t1}, {t2}, {a:.4f}, {b:.4f}, {c:.4f}\n")
        # Identity Pins
        f.write("0, 4, 4, 4, 4, 1.000, 0.000, 0.000\n")
        f.write("0, 168, 168, 168, 168, 1.000, 0.000, 0.000\n")
        f.write("0, 133, 133, 133, 133, 1.000, 0.000, 0.000\n")
        f.write("0, 362, 362, 362, 362, 1.000, 0.000, 0.000\n")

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
        f"alpha=1.0 mls-alpha={ma} mls-grid=5 warp-mode={warp_mode} roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    # 1. SLIMMER (Refined - more subtle)
    # Pull jaw/cheeks toward nose midline (reduced weights)
    slimmer_subtle = [
        (0, 172, 4, 4, 172, 0.08, 0.0, 0.92), # Jaw in (from 0.12)
        (0, 397, 4, 4, 397, 0.08, 0.0, 0.92),
        (0, 123, 168, 168, 123, 0.07, 0.0, 0.93), # Cheek in (from 0.10)
        (0, 352, 168, 168, 352, 0.07, 0.0, 0.93)
    ]
    
    # 2. MASCULINE (Refined - more subtle)
    masculine_subtle = [
        (0, 172, 4, 4, 172, -0.06, 0.0, 1.06), # Jaw out (from -0.08)
        (0, 397, 4, 4, 397, -0.06, 0.0, 1.06),
        (0, 152, 4, 4, 152, -0.07, 0.0, 1.07), # Prominent chin (from -0.10)
        (0, 107, 159, 159, 107, 0.20, 0.0, 0.80), # Lower brow (from 0.25)
        (0, 336, 386, 386, 336, 0.20, 0.0, 0.80)
    ]

    run_morph_v6("face_slimmer_subtle", slimmer_subtle)
    run_morph_v6("face_masculine_subtle", masculine_subtle)

if __name__ == "__main__":
    main()
