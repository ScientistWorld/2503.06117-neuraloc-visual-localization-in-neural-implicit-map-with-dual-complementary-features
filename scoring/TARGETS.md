# Evaluation Targets

All targets are read from `scoring/scores_test.json` (hidden queries); `scores_train.json` gives the same metrics on the public validation queries. Reference = NeuraLoc as reproduced here (`checkpoints/neuraloc`).

## Primary: room_localization
6-DoF localization of hidden query views in three rooms.
- **Metric**: `median_translation_cm` (lower is better). Reference 0.676; explicit per-point feature map 0.501; descriptor-only matching 3.14.
- **Secondary**: `median_rotation_deg` (lower), `p90_translation_cm` (lower), `success_rate` (higher; within 5 cm and 5 degrees). Reference 0.138 / 2.10 / 0.970.
- **Constraint**: `log10_map_storage_mb` (lower). Reference -0.036 (0.92 MB per room); explicit map 0.814 (6.5 MB).

## Headroom target: large_scene_localization
Large repetitive office, the paper's stated limitation.
- **Metric**: `success_rate` (higher is better). Reference 0.640; explicit map 0.847; descriptor-only 0.047.
- **Secondary**: `median_translation_cm` (reference 2.60), `median_rotation_deg` (reference 0.359).
- **Constraint**: `log10_map_storage_mb` (reference 0.039 = 1.09 MB; explicit map 1.019 = 10.5 MB).

## Component targets (paper ablations, measured in `HARDENING.md`)
- Removing the contextual features from matching collapses localization (rooms 50% success, office 9%).
- Removing the contextual-similarity filter lowers office success (64% -> 56%).

## How to run
`bash scripts/reproduce.sh` (baselines, NeuraLoc training, train/test scoring), or for an existing method directory `bash scripts/evaluate_test.sh`.

## Paper Reference Context
The paper's Replica / 12-Scenes / Office2-manolis values are kept under `_paper_reported` in `reference.json` and are not scored.
