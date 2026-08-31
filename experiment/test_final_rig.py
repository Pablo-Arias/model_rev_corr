
import os
import subprocess

# Configuration
DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_final_rig"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_final_rig"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"

UID, GID = os.getuid(), os.getgid()

def run_transformation(name, dfm_lines):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    with open(dfm_path, "w") as f:
        f.write(dfm_lines)

    # Using warp-mode=1 (per-group-roi)
    cmd = [
        "docker", "run", "--rm", "-u", f"{UID}:{GID}", "--entrypoint", "",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        "-v", f"{MODEL_PATH_HOST}:/model.task",
        DOCKER_IMAGE, "bash", "-c",
        f"export GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0:/opt/gstreamer/lib/x86_64-linux-gnu/gstreamer-1.0 && " + 
        f"/opt/gstreamer/bin/gst-launch-1.0 -q filesrc location=/in/test_image.jpg ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! " + 
        f"mozza_mp model=/model.task deform=/deform/{name}.dfm alpha=1.5 mls-alpha=0.5 warp-mode=1 roi-pad=100 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{name}.png"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # 1. Broad Smile (Corners pulled out and up)
    smile = """
0, 61, 146, 91, 61, -0.5, -0.5, 2.0
0, 291, 375, 321, 291, -0.5, -0.5, 2.0
"""
    run_transformation("01_broad_smile", smile)

    # 2. Real Blink (Upper lids down to lower lids)
    # Target = 1.0 * LowerLid + 0.0 * UpperLid
    blink = """
1, 159, 145, 159, 159, 1.0, 0.0, 0.0
1, 386, 374, 386, 386, 1.0, 0.0, 0.0
"""
    run_transformation("02_blink", blink)

    # 3. Brow Raise (Inner and Outer brows up)
    brows = """
2, 107, 10, 107, 107, 0.5, 0.5, 0.0
2, 336, 10, 336, 336, 0.5, 0.5, 0.0
"""
    run_transformation("03_brows_up", brows)

    # 4. Jaw Drop
    jaw = """
3, 17, 152, 17, 17, 0.8, 0.2, 0.0
"""
    run_transformation("04_jaw_drop", jaw)

    # 5. Frown
    frown = """
0, 61, 172, 61, 61, 0.5, 0.5, 0.0
0, 291, 397, 291, 291, 0.5, 0.5, 0.0
"""
    run_transformation("05_frown", frown)

if __name__ == "__main__":
    main()
