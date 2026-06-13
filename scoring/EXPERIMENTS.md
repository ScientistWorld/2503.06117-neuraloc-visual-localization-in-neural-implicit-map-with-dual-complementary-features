# Experiment Overview

## synthetic_room0_dual_feature_localization
Measures whether a visual localization system can recover camera poses accurately from query-image observations and a compact scene representation. The benchmark is designed so local descriptors alone are ambiguous, which tests the paper's central claim that complementary contextual features improve 2D-3D correspondence and pose estimation.

## synthetic_room0_map_efficiency
Measures the resource side of the paper's claim: whether the scene representation remains small while still being usable for localization. It separately accounts for explicit per-point descriptor/context storage, preventing improvements that only work by carrying a large explicit feature map.

## Paper Reference Entries
The Replica, 12-Scenes, and Office2/manolis entries in `reference.json` preserve the paper's reported table values for comparison. The current runnable reproduction reports the scaled synthetic experiments above.
