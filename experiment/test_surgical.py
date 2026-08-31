
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_surgical"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_surgical"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_surgical_test(name, rules, pad, ma):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}_p{pad}_ma{ma}.png")
    
    with open(dfm_path, "w") as f:
        # Add moving rules
        for g, t, a, w in rules:
            f.write(f"{g}, {t}, {a}, {a}, {t}, {w:.4f}, 0.0000, {(1.0-w):.4f}\n")
        # Add immediate neighborhood pins for the cage
        # For Mouth (0): pin philtrum (164) and chin (152)
        f.write("0, 164, 164, 164, 164, 1.0, 0.0, 0.0\n")
        f.write("0, 152, 152, 152, 152, 1.0, 0.0, 0.0\n")
        # For Brows (1): pin eye corners (133, 362) and mid-forehead (10)
        f.write("1, 133, 133, 133, 133, 1.0, 0.0, 0.0\n")
        f.write("1, 362, 362, 362, 362, 1.0, 0.0, 0.0\n")
        f.write("1, 10, 10, 10, 10, 1.0, 0.0, 0.0\n")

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

    smile = [(0, 61, 123, 0.3), (0, 291, 352, 0.3)]
    brows = [(1, 107, 10, 0.3), (1, 336, 10, 0.3)]

    # Test extreme containment
    run_surgical_test("smile_tight", smile, pad=20, ma=2.0)
    run_surgical_test("smile_balanced", smile, pad=40, ma=1.5)
    run_surgical_test("brows_tight", brows, pad=25, ma=2.0)
    run_surgical_test("brows_balanced", brows, pad=45, ma=1.5)

if __name__ == "__main__":
    main()
