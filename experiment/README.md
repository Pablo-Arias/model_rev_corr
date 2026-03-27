# Reverse Correlation Experiment with Face Transformation Plugin

## Overview
Probing the internal representations of emotion recognition models (py-feat) by using a face transformation plugin based on Moving Least Squares (MLS).

## Steps
1.  **Plugin Exploration**: Access and understand the face transformation plugin at `/home/pabloas/repos/mp_plugins_gpu_test`.
2.  **Environment Setup**: 
    - Installed `miniconda3`.
    - Created `feat-env` with `py-feat` and dependencies.
    - Applied monkeypatches for `torchvision.io.read_video` and `scipy.integrate.simps` for compatibility with 2026-era libraries.
3.  **Image Generation**: 
    - Designed a "smart" randomization strategy using 10 facial features and anchor-based transformations in the `.dfm` file.
    - Script `experiment/main_script.py` generates 1500 variations of the input image.
4.  **Emotion Extraction**: (Pending) Run `py-feat` on the generated images.
5.  **Reverse Correlation**: (Pending) Analyze the results to find the internal representation of each emotion.
6.  **Final Results**: (Pending) Apply the reverse correlated deformations to the base image.

## Landmarks Used for Randomization
- Mouth corners (61, 291)
- Lips (0, 17)
- Eyebrows (107, 336, 70, 300)
- Eye Apertures (159, 386)

Each landmark is perturbed relative to local anchors to maintain realism.
