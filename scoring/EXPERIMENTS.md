# Experiment Overview

## synthetic_room0_dual_feature_localization
Measures whether a visual localization system can recover held-out camera poses accurately from query-image observations and a compact scene representation. The scene intentionally contains repeated local evidence, so a useful method must resolve ambiguous candidate correspondences rather than rely on a single nearest-neighbor cue.

## synthetic_room0_map_efficiency
Measures whether the scene representation remains small while still being usable for localization. It separately accounts for explicit per-point feature storage, preventing improvements that only work by carrying a large lookup table.

## Paper Reference Entries
The Replica, 12-Scenes, and Office2/manolis entries in `reference.json` preserve the paper's reported table values for comparison. The current runnable reproduction reports the scaled synthetic experiments above.
