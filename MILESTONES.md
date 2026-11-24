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

### [2026-06-13 21:59] - core_claim
- Hardened the standard `scripts/evaluate.sh` path so `eval/evaluate.py` recomputes pose errors from estimated and ground-truth pose matrices instead of trusting method-reported error fields.
- Regenerated `scoring/scores.json` with p90, pose-validity, and storage-adjusted metrics matching the synthetic benchmark targets in `reference.json`.
- Updated `scripts/run.sh` to delete stale artifacts, run `scripts/reproduce.sh` from scratch, compute canonical/train/test scores, and run `python validate.py --compare` in the submitted job.

### [2026-06-13 22:09] - core_claim
- Final verification confirmed `python validate.py --compare` passes, method/problem separation is intact, and the scoring rubric covers both localization accuracy and compact-map constraints.
- No additional implementation or scoring fixes were needed; the remaining limitation is the documented procedural substitute benchmark.

### [2026-11-24] - core_claim (hardening, iteration 11)
- Rebuilt the gym: private procedural scene builder in `eval/test/`, public mapping views and validation queries in `data/scenes/`, hidden queries generated in memory at test time; the hidden test runs each method's own localizer from its declared map directory (training data withheld), measures map size, validates poses and scores failures as worst.
- Restored paper settings (10k iterations, SDF/free-space weights 5000/10, single-frame KL alignment, separate SDF/colour decoders, 2 cm finest level, retrieval frustum + volume-rendered candidate features, camera-centre error).
- Hidden test: NeuraLoc 0.68 cm / 97% success in rooms and 2.60 cm / 64% in the large office with ~1 MB maps; explicit per-point map 0.50 cm / 85% at 6.5-10.5 MB; descriptor-only matching and the no-context ablation fail. LM refinement ranks above the reference by ~6x the seed spread. Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
