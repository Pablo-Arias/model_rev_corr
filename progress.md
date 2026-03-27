# Progress Report - Reverse Correlation Experiment

## Completed Tasks
1.  **Environment Setup**: 
    - Installed `miniconda3` and created `feat-env`.
    - Installed `py-feat` 0.6.2 and dependencies.
    - Applied monkeypatches for `torchvision.io.read_video` and `scipy.integrate.simps` to ensure compatibility with 2026-era libraries.
2.  **Optimized Image Generation**:
    - Developed a script to generate 1500 images using the `mozza_mp` plugin via Docker.
    - Expanded to 24 landmarks (cheeks, nose, lips, brows) with improved 2D normal sampling.
    - Leveraged 32-core CPU with 24 parallel workers and `nice` priority.
    - Implemented image validation and retry logic; verified all 1500 images are valid.
3.  **High-Throughput Emotion Extraction Pipeline**:
    - Created `extract_emotions.py` using `ProcessPoolExecutor` with multiple `Detector` instances.
    - Currently running extraction on all 1500 images using 8 parallel processes.
4.  **Reverse Correlation Script**:
    - Created `reverse_correlation.py` to calculate the weighted-average internal representations for each emotion.

## Current status & Improvements (March 26, 2026)
- **Image Quality**: Confirmed 1500 valid transformations with noticeable, "smart" facial movements.
- **Processing**: Emotion extraction is in progress. With 8 workers, processing time is estimated to be significantly reduced (approx. 10-15 minutes).

## Next Steps
1.  Wait for emotion extraction to complete.
2.  Perform the reverse correlation analysis to generate emotional "templates" (`.dfm` files).
3.  Apply templates to the base image and visualize the "internal representations" of the py-feat model.
