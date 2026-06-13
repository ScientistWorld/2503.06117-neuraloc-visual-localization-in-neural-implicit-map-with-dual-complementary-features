# Research Direction

## Research Problem
The task is 6-DoF visual localization in a known RGB-D scene: estimate a query camera pose by establishing reliable 2D-3D correspondences against a compact map.

## Core Contribution
The paper studies compact neural scene maps for feature-based localization. Improvements should focus on how a scene representation supplies discriminative 3D features and how those features are matched to query-image observations for robust pose estimation.

## Approach Scope
In-bounds work may change the implicit feature representation, feature supervision, matching objective, candidate filtering, or pose-estimation integration, as long as the system remains a feature-based 2D-3D localization method using a compact learned scene map.

## Out of Bounds
- Replacing the task with direct pose regression from a query image.
- Storing a full explicit descriptor for every map point without accounting for the storage cost.
- Using test poses, test correspondences, or generated labels from the held-out frames for training.
- Changing the benchmark data or evaluator to make the task easier.
