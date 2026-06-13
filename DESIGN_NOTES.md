# Design Notes

## Checks

- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` side by side for copy-paste errors, output paths, method discovery, and train/test leakage.
- Checked both evaluation shell entry points with `bash -n`.
- Grepped for cross-imports between `eval/train/` and `eval/test/`, hardcoded method defaults, wrong score output names, and stale `scoring/scores_{train,test}.json` stubs.
- Reviewed `scoring/reference.json` for paper-agreement metrics and missing metric metadata.

## Changes

- Fixed a metric-gaming hole: both train and test slices now recompute translation and rotation errors from `estimated_pose_wc` and `gt_pose_wc` instead of trusting method-reported scalar error fields.
- Replaced reported `success` with a deterministic success definition: pose error within 5 cm and 5 degrees after recomputation.
- Added localization triangulation metrics: `p90_translation_cm`, `p90_rotation_deg`, and `pose_valid_rate`. These make it harder to optimize only the median or omit valid pose matrices.
- Added required `description` fields to metric definitions in `scoring/reference.json`, including the new train/test metrics.
- Kept train/test calibrated: both slices use the same artifact interface, recomputation logic, thresholds, and metrics; only the held-out frame parity differs.

## Runtime Concerns For Next Iteration

- The train/test split is still parity-based over the same synthetic test trajectory. It catches frame-specific tuning, but it is not a domain-shift split.
- `pose_valid_rate` assumes future methods emit finite 4x4 `estimated_pose_wc` and `gt_pose_wc` matrices in `predictions.json`; methods that omit poses will now be scored with invalid-pose penalties.
- The new p90 metrics are defined in `reference.json` and will be emitted by future train/test score files, but historical reference-result entries do not include p90 values. The validator permits this, and no paper target was invented.
