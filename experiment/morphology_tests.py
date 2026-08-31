
import os
import subprocess

DOCKER_IMAGE = "ducksouplab/mp_plugins:latest"
INPUT_IMAGE = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
OUTPUT_DIR = "/home/pabloas/repos/rev_corr/experiment/morphology_results"
DFM_DIR = "/home/pabloas/repos/rev_corr/experiment/dfms_morphology"
MODEL_PATH_HOST = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
UID, GID = os.getuid(), os.getgid()

def run_morph_v4(name, rules, warp_mode="per-group-roi", pad=30, ma=1.8):
    dfm_path = os.path.join(DFM_DIR, f"{name}.dfm")
    out_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    
    with open(dfm_path, "w") as f:
        f.write(f"# Final Morphology v4: {name}\n")
        for g, idx, t0, t1, t2, a, b, c in rules:
            f.write(f"{g}, {idx}, {t0}, {t1}, {t2}, {a:.4f}, {b:.4f}, {c:.4f}\n")
        # Surgical pins
        for g in set([r[0] for r in rules]):
            f.write(f"{g}, 4, 4, 4, 4, 1.000, 0.000, 0.000\n")
            f.write(f"{g}, 168, 168, 168, 168, 1.000, 0.000, 0.000\n")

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
        f"alpha=1.0 mls-alpha={ma} mls-grid=3 warp-mode={warp_mode} roi-pad={pad} ! " + 
        f"videoconvert ! pngenc ! filesink location=/out/{os.path.basename(out_path)}"
    ]
    subprocess.run(cmd, capture_output=True)
    print(f"Generated: {name}.png")

def main():
    # Final Weights for Dominance (Subtle)
    # Jaw: -0.06 (Very subtle expansion)
    # Brows: 0.35 (Verified V3 level)
    dom_jaw = [(10, 172, 4, 4, 172, -0.06, 0.0, 1.06), (11, 397, 4, 4, 397, -0.06, 0.0, 1.06)]
    dom_brows = [(20, 107, 159, 159, 107, 0.35, 0.0, 0.65), (21, 336, 386, 386, 336, 0.35, 0.0, 0.65)]
    
    # 1. FINAL DOMINANT SUITE
    run_morph_v4("dominant_jaw_v4", dom_jaw, "global")
    run_morph_v4("dominant_face_v4", dom_jaw + dom_brows, "global")
    
    # Note: Submissive V3 is already perfect, keeping them as reference
    print("Keeping submissive_face_v3 as the gold standard.")

if __name__ == "__main__":
    main()
