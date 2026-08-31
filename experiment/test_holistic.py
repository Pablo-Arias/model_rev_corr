
import os
import subprocess

# Configuration
DOCKER_IMAGE = "mp_plugins_test:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_holistic"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_holistic"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"

UID, GID = os.getuid(), os.getgid()

def run_transformation(name, dfm_lines):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(dfm_lines)

    cmd = [
        "docker", "run", "--rm", "-u", f"{UID}:{GID}",
        "-v", f"{os.path.abspath(os.path.dirname(INPUT_IMAGE))}:/in",
        "-v", f"{os.path.abspath(OUTPUT_DIR)}:/out",
        "-v", f"{os.path.abspath(DFM_DIR)}:/deform",
        "-v", f"{MODEL_PATH_HOST}:/model.task",
        DOCKER_IMAGE, "gst-launch-1.0", "-q",
        "filesrc", "location=/in/test_image.jpg", "!", "jpegdec", "!", "videoconvert", "!", "video/x-raw,format=RGBA", "!",
        "mozza_mp", "model=/model.task", f"deform=/deform/{name}.dfm", 
        "alpha=2.0", "mls-alpha=0.5", "warp-mode=per-group-roi", "roi-pad=100", "show-landmarks=true", "!", 
        "videoconvert", "!", "pngenc", "!", "filesink", f"location=/out/{name}.png"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    # SMILE (From smile.dfm rules)
    # 61 pushed AWAY from 146, 91
    # 291 pushed AWAY from 375, 321
    smile_rules = """
0, 61, 146, 91, 61, -0.8, -0.8, 2.6
1, 291, 375, 321, 291, -0.8, -0.8, 2.6
"""
    run_transformation("01_smile_fixed", smile_rules)

    # BLINK (Closing eyes)
    # Upper lid (159) pushed TOWARDS lower lid (145)
    # Upper lid (386) pushed TOWARDS lower lid (374)
    blink_rules = """
2, 159, 145, 145, 159, 0.5, 0.5, 0.0
3, 386, 374, 374, 386, 0.5, 0.5, 0.0
"""
    run_transformation("02_blink_fixed", blink_rules)

    # BROWS UP (Raising eyebrows)
    # Brow (107) pushed TOWARDS top (10)
    # Brow (336) pushed TOWARDS top (10)
    brows_rules = """
4, 107, 10, 10, 107, 0.5, 0.5, 0.0
5, 336, 10, 10, 336, 0.5, 0.5, 0.0
"""
    run_transformation("03_brows_fixed", brows_rules)

if __name__ == "__main__":
    main()
