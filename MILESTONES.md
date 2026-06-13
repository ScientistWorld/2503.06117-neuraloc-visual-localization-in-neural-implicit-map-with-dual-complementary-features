# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-13 21:28] - method_runs
- Audited the previous scaled implementation against the paper and found that direct point-feature fitting was missing the paper's SDF volume-rendered reconstruction step.
- Reworked `method/neuraloc.py` so training samples posed RGB-D rays, renders color/depth/descriptor/context features with SDF bell weights, and optimizes distillation, KL alignment, depth, SDF, and free-space losses.
- Keeping the current milestone at `method_runs` until the updated ray-rendered implementation completes a scheduled end-to-end run and writes fresh scores.

### [2026-06-13 21:30] - method_runs
- Continuation audit found that the existing checkpoint and `scores.json` are still from the earlier direct point-feature run: `run_args.json` lacks the new ray-rendering fields and `train_log.json` lacks geometry loss terms.
- Structural validation still passes, so the next step is a resubmission of `scripts/run.sh` to regenerate artifacts with the patched method.

## Stop Justification
- Not stopped; next action is a scheduled verification run for the updated method.
