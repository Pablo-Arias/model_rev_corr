
import os
import subprocess

DOCKER_IMAGE = "mp_plugins_test:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/test_refined"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_refined"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins_gpu_test/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

# Group Definitions: 0=Mouth, 1=Brows, 2=Eyes, 3=Jaw
STATIC_PINS = {
    0: [4, 164, 197], # Nose tip/philtrum pins for mouth
    1: [8, 168, 6, 133, 362], # Nose bridge and eye corners pins for brows
    2: [107, 336, 123, 352], # Brow and cheek pins for eyes
    3: [4, 0, 133, 362] # Nose and upper mouth pins for jaw
}

def generate_dfm_from_rules(name, rules):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    with open(dfm_path, "w") as f:
        f.write(f"# Refined Action with Static Pins: {name}\n")
        
        # 1. Write Moving Rules
        for group, target, anchor, weight in rules:
            w_anchor = weight
            w_target = 1.0 - weight
            # Format: group, index, t0, t1, t2, a, b, c
            f.write(f"{group}, {target}, {anchor}, {anchor}, {target}, {w_anchor:.4f}, 0.0000, {w_target:.4f}\n")
            
        # 2. Write Static Pins (Zero displacement)
        for group, pins in STATIC_PINS.items():
            for pin_idx in pins:
                # Target = 1.0*L[pin] + 0.0*L[pin] + 0.0*L[pin]
                f.write(f"{group}, {pin_idx}, {pin_idx}, {pin_idx}, {pin_idx}, 1.0000, 0.0000, 0.0000\n")
                
    return dfm_path

def run_transformation(name, rules):
    dfm_path = generate_dfm_from_rules(name, rules)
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
        f"alpha=1.0 mls-alpha=2.0 mls-grid=3 warp-mode=1 roi-pad=100 ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    if not os.path.exists(DFM_DIR): os.makedirs(DFM_DIR)

    actions = {
        "01_smile_au12": [
            (0, 61, 123, 0.4), (0, 291, 352, 0.4),
            (0, 37, 123, 0.3), (0, 267, 352, 0.3)
        ],
        "02_frown_au15": [
            (0, 61, 172, 0.4), (0, 291, 397, 0.4)
        ],
        "03_brow_raise_au1_2": [
            (1, 107, 10, 0.4), (1, 336, 10, 0.4),
            (1, 70, 151, 0.4), (1, 300, 151, 0.4)
        ],
        "04_brow_furrow_au4": [
            (1, 107, 8, 0.4), (1, 336, 8, 0.4)
        ],
        "05_eye_close_au45": [
            (2, 159, 145, 1.0), (2, 386, 374, 1.0)
        ],
        "06_eye_widen_au5": [
            (2, 159, 145, -0.5), (2, 386, 374, -0.5)
        ],
        "07_jaw_drop_au26": [
            (3, 152, 4, -0.15),
            (3, 17, 4, -0.25),
            (3, 314, 4, -0.2),
            (3, 84, 4, -0.2)
        ],
        "08_upper_lip_raise_au10": [
            (0, 0, 4, 0.4), (0, 37, 4, 0.3), (0, 267, 4, 0.3)
        ],
        "09_cheek_raise_au6": [
            (0, 123, 172, -0.3), (0, 352, 397, -0.3)
        ],
        "10_lip_pucker_au18": [
            (0, 61, 13, 0.4), (0, 291, 13, 0.4)
        ]
    }

    for name, rules in actions.items():
        run_transformation(name, rules)

if __name__ == "__main__":
    main()
