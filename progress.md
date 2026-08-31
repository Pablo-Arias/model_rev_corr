# Progress Report - Reverse Correlation Experiment

## Completed Tasks
1.  **Environment & Rigging**: Patched `py-feat`, verified stable ROI and Projection rigging.
2.  **Facial Expressions**: Verified realistic Smile, Frown, Blink, and Brow Raise.
3.  **Phase 11: Morphological Social Perception (New)**:
    - **Dominance Traits**: Successfully modeled wider jawlines, lowered brows, and thinner lips using 3-anchor extrapolation.
    - **Submissiveness Traits**: Successfully modeled rounder jawlines and higher brows. Refined the "Large Eyes" effect to reduce artifacts.
    - **Global Stability**: Verified that face shape manipulations can be performed using `warp-mode=global` without destroying identity, provided central pins (nose bridge) are used.

## Current status & Improvements (April 3, 2026)
- **Problem**: Need to separate these social trait manipulations into individual files for modular research.
- **Solution**: Created a suite of 6 modular `.dfm` files covering individual morphological traits (Jaw, Brows, Lips, Eyes).

## Next Steps
1.  Verify individual morphological PNGs.
2.  Integrate these traits into the final 1,500-image generator if desired, or proceed with the verified expressive rig.
