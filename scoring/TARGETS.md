# Evaluation Targets

## Primary: synthetic_room0_dual_feature_localization
Tests whether the system can estimate 6-DoF camera pose from 2D observations against a prebuilt RGB-D scene map.
- **Metric**: `median_translation_cm` (lower is better)
- **Secondary metric**: `median_rotation_deg` (lower is better)
- **Constraint metric**: `success_rate` (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.

## Constraint: synthetic_room0_map_efficiency
Tests whether the localization system keeps the learned scene representation compact while using a bounded training-iteration budget.
- **Metric**: `model_storage_mb` (lower is better)
- **Secondary metric**: `train_iterations` (lower is better)
- **Constraint metric**: `explicit_map_storage_mb` (lower is better)
- **How to run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.

## Paper Reference Context
`reference.json` also includes the paper's Replica Room0, 12-Scenes Office2/5b, and Office2/manolis efficiency table entries. Those are not directly scored by this scaled gym unless a future agent adds the real datasets and matching artifacts.
