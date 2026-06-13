# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 21:28] - method_runs
- Audited the previous scaled implementation against the paper and found that direct point-feature fitting was missing the paper's SDF volume-rendered reconstruction step.
- Reworked `method/neuraloc.py` so training samples posed RGB-D rays, renders color/depth/descriptor/context features with SDF bell weights, and optimizes distillation, KL alignment, depth, SDF, and free-space losses.
- Keeping the current milestone at `method_runs` until the updated ray-rendered implementation completes a scheduled end-to-end run and writes fresh scores.

### [2026-06-13 21:30] - method_runs
- Continuation audit found that the existing checkpoint and `scores.json` are still from the earlier direct point-feature run: `run_args.json` lacks the new ray-rendering fields and `train_log.json` lacks geometry loss terms.
- Structural validation still passes, so the next step is a resubmission of `scripts/run.sh` to regenerate artifacts with the patched method.

### [2026-06-13 21:37] - core_claim
- Job `8ec7ba1e-3e8` completed `scripts/run.sh` successfully after removing stale score files.
- The regenerated NeuraLoc checkpoint uses the patched SDF ray-rendered training path: `run_args.json` includes `samples_per_ray` and `truncation`, and `train_log.json` records color, depth, SDF, and free-space losses.
- The scaled descriptor-ambiguous benchmark supports the core claim: descriptor-only matching fails at 24.40 cm / 179.98 deg with 0.0 success, while NeuraLoc reaches 1.69 cm / 0.234 deg with 1.0 success and 16.21 MB scene storage.
- `python validate.py --compare` passed with method/eval/data separation checks.

## Stop Justification
- Reached `core_claim` on a non-trivial scaled benchmark with the paper's recognizable SDF-rendered implicit-map, dual-feature matching, Hungarian, and PnP/RANSAC pipeline.
