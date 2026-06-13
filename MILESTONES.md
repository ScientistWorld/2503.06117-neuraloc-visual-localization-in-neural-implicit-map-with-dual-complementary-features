# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 21:17] - core_claim
- Implemented the NeuraLoc pipeline: separate geometry and semantic hash fields, descriptor/context distillation, descriptor similarity distribution alignment, dual-feature graph matching, and RANSAC/PnP pose estimation.
- Ran the scaled descriptor-ambiguous RGB-D localization benchmark. Descriptor-only matching fails under repeated local descriptors, while NeuraLoc's contextual graph matching localizes held-out views.
- Packaged method, baseline, evaluator, scripts, scoring targets, and environment files for reuse.

## Stop Justification
- Current verified milestone is `core_claim`; higher milestones would require adding additional scene variants or real Replica/12-Scenes data.
