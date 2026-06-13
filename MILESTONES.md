# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 21:17] - core_claim
- Implemented the NeuraLoc pipeline: separate geometry and semantic hash fields, descriptor/context distillation, descriptor similarity distribution alignment, dual-feature graph matching, and RANSAC/PnP pose estimation.
- Ran the scaled descriptor-ambiguous RGB-D localization benchmark. Descriptor-only matching fails under repeated local descriptors, while NeuraLoc's contextual graph matching localizes held-out views.
- Packaged method, baseline, evaluator, scripts, scoring targets, and environment files for reuse.

### [2026-06-13 21:17] - core_claim
- Continuation audit found and fixed an honesty issue in the scoring contract: paper-scale scores were replaced with raw artifact-derived scores for explicit synthetic benchmark experiments.
- `python validate.py --compare` passes with the corrected `reference.json` and `scores.json`.

### [2026-06-13 21:23] - core_claim
- Job `3718ee34-b66` reran the full reproduction path and passed validation.
- Descriptor-only matching fails on the ambiguous benchmark, while NeuraLoc localizes all held-out views with `1.69` cm median translation error and `0.234` degree median rotation error.

## Stop Justification
- Current verified milestone is `core_claim`; higher milestones would require adding additional scene variants or real Replica/12-Scenes data.
