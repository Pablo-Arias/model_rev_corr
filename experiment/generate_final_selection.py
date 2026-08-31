
import os
import subprocess
import glob
import sys

def transform_file(
    input_path,
    output_path,
    mode="cpu",
    model_path="face_landmarker.task",
    deform=None,
    alpha=1.0,
    mls_alpha=1.4,
    mls_grid=5,
    warp_mode="global",
    roi_pad=24,
    overlay=False,
    drop=False,
    show_landmarks=True,
    landmark_radius=2,
    landmark_color="0x0066CCFF",
    max_faces=1,
    threads=4,
    gpu_id=0,
    log_every=60,
    no_warp=False,
    smooth=0.5,
    docker_image="ducksouplab/mp_plugins:latest",
    verbose=False
):
    """
    Programmatic interface to run the MediaPipe GStreamer plugins via Docker.
    """
    input_abs = os.path.abspath(input_path)
    output_abs = os.path.abspath(output_path)
    input_dir = os.path.dirname(input_abs)
    input_file = os.path.basename(input_abs)
    output_file = os.path.basename(output_abs)
    docker_workdir = "/work"
    
    plugin_props = []
    model_abs = os.path.abspath(model_path)
    model_dir = os.path.dirname(model_abs)
    model_file = os.path.basename(model_abs)
    docker_model_path = f"/models/{model_file}"
    
    if deform:
        deform_abs = os.path.abspath(deform)
        deform_dir = os.path.dirname(deform_abs)
        deform_file = os.path.basename(deform_abs)
        docker_deform_path = f"/deform/{deform_file}"
    
    def to_gst_bool(val):
        if isinstance(val, str):
            return "true" if val.lower() == "true" else "false"
        return "true" if val else "false"

    if mode == "cpu":
        element = "mozza_mp"
        plugin_props.append(f"model={docker_model_path}")
        if deform: plugin_props.append(f"deform={docker_deform_path}")
        plugin_props.append(f"alpha={alpha}")
        plugin_props.append(f"mls-alpha={mls_alpha}")
        plugin_props.append(f"mls-grid={mls_grid}")
        plugin_props.append(f"warp-mode={warp_mode}")
        plugin_props.append(f"roi-pad={roi_pad}")
        plugin_props.append(f"show-landmarks={to_gst_bool(show_landmarks)}")

    props_str = " ".join(plugin_props)
    output_dir = os.path.dirname(output_abs)
    
    pipeline = f"filesrc location={docker_workdir}/{input_file} ! jpegdec ! videoconvert ! video/x-raw,format=RGBA ! {element} {props_str} ! videoconvert ! pngenc ! filesink location=/output_dir/{output_file}"

    docker_cmd = [
        "docker", "run", "--rm",
        "-v", f"{input_dir}:{docker_workdir}",
        "-v", f"{output_dir}:/output_dir",
        "-v", f"{model_dir}:/models",
        "-v", f"{deform_dir}:/deform",
        "--entrypoint", "/opt/gstreamer/bin/gst-launch-1.0",
        docker_image, "-q"
    ]
    docker_cmd.extend(pipeline.split())
    subprocess.run(docker_cmd, check=True)
    return True

# --- MAIN EXECUTION LOGIC ---

input_img = "/home/pabloas/repos/rev_corr/img_examples/test_image.jpg"
model_path = "/home/pabloas/repos/mp_plugins/face_landmarker.task"
dfm_dir = "/home/pabloas/repos/rev_corr/experiment/final_morphology_selection"
output_dir = "/home/pabloas/repos/rev_corr/experiment/final_morphology_results"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Group 1: Precision Features (Brows and Eyes)
precision_features = ["submissive_brows_v3.dfm", "submissive_brows.dfm", "submissive_eyes_v3.dfm", "submissive_eyes.dfm"]
for dfm in precision_features:
    print(f"Generating: {dfm}")
    transform_file(
        input_path=input_img, output_path=os.path.join(output_dir, dfm + ".png"),
        mode="cpu", deform=os.path.join(dfm_dir, dfm),
        alpha=1.0, mls_alpha=1.8, mls_grid=3, warp_mode="per-group-roi", roi_pad=30,
        show_landmarks=False, model_path=model_path
    )

# Group 2: Global Structural Shapes (Jaw and Masculinity)
global_shapes = ["dominant_jaw_v4.dfm", "submissive_jaw_v3.dfm", "face_masculine.dfm", "submissive_face_v3.dfm"]
for dfm in global_shapes:
    print(f"Generating: {dfm}")
    transform_file(
        input_path=input_img, output_path=os.path.join(output_dir, dfm + ".png"),
        mode="cpu", deform=os.path.join(dfm_dir, dfm),
        alpha=1.0, mls_alpha=1.4, mls_grid=5, warp_mode="global", roi_pad=64,
        show_landmarks=False, model_path=model_path
    )

# Group 3: Soft Structural Variations
soft_variants = ["dominant_brows_soft.dfm", "submissive_face_soft.dfm"]
for dfm in soft_variants:
    print(f"Generating: {dfm}")
    transform_file(
        input_path=input_img, output_path=os.path.join(output_dir, dfm + ".png"),
        mode="cpu", deform=os.path.join(dfm_dir, dfm),
        alpha=1.0, mls_alpha=1.2, mls_grid=5, 
        warp_mode="global" if "face" in dfm else "per-group-roi", roi_pad=64,
        show_landmarks=False, model_path=model_path
    )

print(f"\nAll final transformations generated in: {output_dir}")
