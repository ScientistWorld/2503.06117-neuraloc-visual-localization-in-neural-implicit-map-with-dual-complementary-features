# Research Direction

## Research Problem
6-DoF visual localization in a known indoor scene: establish reliable 2D-3D correspondences between a query image and a compact scene map, then estimate the camera pose.

## Core Contribution
The paper studies compact neural scene maps for feature-based localization: storing 3D descriptors and semantic contextual features implicitly instead of per point, and matching with both feature types. Improvements should show better pose accuracy or robustness at the same or smaller map size, or the same accuracy with a smaller map.

## Approach Scope
In bounds: the scene representation (implicit fields, compressed or hybrid maps), feature supervision and alignment, retrieval and candidate selection, the matching objective and graph solver, robust pose estimation and refinement, and handling of repetitive or large scenes. Any method is welcome as long as it localizes from its own measured map directory.

## Out of Bounds
- Using the hidden-test generator, its seeds, or anything else from `eval/test/`.
- Reading the training data or other unmeasured files at localization time.
- Changing the benchmark data or the evaluator.
- Pose regression that bypasses the provided map/localizer interface is allowed only if its model lives in the measured map directory.
