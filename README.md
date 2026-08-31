# Reverse Correlation Experiment: Probing Emotion Recognition Models

## Project Overview
This project uses a custom GStreamer plugin (`mozza_mp`) to perform Reverse Correlation on the `py-feat` emotion recognition model. By generating 1,500 random but anatomically realistic facial transformations and correlating the model's predictions with the applied noise, we uncover the model's "internal representations" (prototypes) for various emotions.

## System Architecture
- **Transformation Engine**: `mozza_mp` GStreamer plugin based on MediaPipe and Moving Least Squares (MLS) warping.
- **Analysis Model**: `py-feat` 0.6.2 (running on GPU via NVIDIA RTX A5000).
- **Environment**: Python 3.10 (Conda), patched for 2026 library compatibility.
- **Hardware**: 32-core CPU, 24GB VRAM GPU.

## The "Anatomical Action Rig" Approach
After multiple iterations, we developed a rig that ensures visible and realistic deformations:
1.  **Rule-Based Displacements**: Landmarks are moved using Barycentric rules ($Target = a*L_{t0} + b*L_{t1} + c*L_{t2}$).
2.  **Holistic Actions**: Instead of independent point jitter, we define coordinated **Actions** (Smile, Blink, Brow Raise) where groups of landmarks move together.
3.  **Stability Anchors**: To prevent digital artifacts and "folding," every action group includes static landmarks (e.g., the Nose Tip) to anchor the skin stretch.
4.  **Optimized Warping**: Using `per-group-roi` with a large `roi-pad=100` and `mls-alpha=0.5` for natural, elastic skin movement.

## Statistical Kernel Computation
The "Internal Prototype" for each emotion is calculated using Z-scored correlation:
- We standardize the model's confidence scores ($Z = \frac{x - \mu}{\sigma}$).
- The final deformation kernel is the dot product of these Z-scores and the noise matrix.
- This creates high-contrast templates that show both what the model *prefers* and what it *rejects* for a specific emotion.

---

# Project Progress Log

### Phase 1: Initial Setup
- Created `feat-env` and installed `py-feat`.
- **Challenge**: 2026-era libraries (SciPy 1.15+, TorchVision 0.26+) broke `py-feat` 0.6.2.
- **Fix**: Implemented `fix_pyfeat.py` to monkeypatch `scipy.integrate.simps` and `torchvision.io.read_video`.

### Phase 2: Basic Randomization
- Generated 1,500 images using random landmark jitter.
- **Findings**: Results were too subtle; movements were local to the eyes/lips and didn't change face morphology.

### Phase 3: Global Morphing
- Switched to `warp-mode=global` and expanded to 30 landmarks (jaw, forehead).
- **Findings**: Significant background artifacts and head-warping occurred because the image wasn't "pinned" down.

### Phase 4: Stabilization (Over-correction)
- Added 36 static control points to the face contour.
- **Findings**: Faces appeared completely unchanged because the static points were too close to the moving ones, negating the warp.

### Phase 5: High Gain Attempt
- Pushed `GAIN` to 45.0.
- **Findings**: Caused extreme digital artifacts and skin "folding." Images were no longer realistic.

### Phase 6: ROI Optimization & GPU Acceleration
- Returned to `per-group-roi` with large padding.
- **Performance**: Implemented GPU batch processing (32 images/batch), reducing extraction time from hours to **18 minutes**.

### Phase 7: Action-Based Basis
- Moved from landmark noise to **Action Amplitude** noise.
- **Findings**: Discovered a formatting error in the `.dfm` file (Target index was in the wrong position) causing zero movement.

### Phase 8: Final Rigging (Current)
- Corrected `.dfm` rule format: `group, index, t0, t1, t2, a, b, c` where `t2` is the target.
- Implemented **External Anchors** (e.g., mouth corners pulling toward the cheeks).
- **Status**: Verified 3 isolated test cases (`smile`, `brows_up`, `blink`) with clear, visible, and realistic deformations. Ready for full dataset generation.
