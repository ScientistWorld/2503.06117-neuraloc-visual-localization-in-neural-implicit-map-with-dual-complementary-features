# Hardening Report (iteration 11)

The red-team audit (`REDTEAM.md`) found that the previous gym could not reward science:
- The procedural scene published its ideal per-point features and query poses.
- Ground truth came from the method's own output, and storage and training steps were self-reported.
- Two hidden cameras made up the whole test.
- 60% of the experiment weight was dormant.
- The brute-force explicit map tied the reference's accuracy at 1/280 of its storage and outranked it.

Patching the evaluator could not fix this, because every public file could regenerate the answers. I rebuilt the benchmark and the hidden test around the paper's actual claim: accurate localization from a compact map, with contextual features resolving descriptor ambiguity. I also restored the paper's own settings where the earlier reproduction had simplified them.

Evidence:
- Scripts are in `redteam/hardening/`: `run_checks.sh`, `make_runs.py`, `shortcuts.py`, `rank.py`.
- Hidden-test results for every variant and shortcut are in `redteam/hardening/scores_test_variants.json` and `diagnostics_test_variants.json`, with per-query errors. Ranks and paired comparisons are in `ranks_test.json`, and train-slice equivalents in `*_train_*`.
- Development-slice calibration is in `redteam/hardening/calibration/`, and the 60-query final run in `final_run_1/`.
- Jobs: `12caf924-4f0` (first pipeline run, cancelled once it showed the scenes were too easy), `a5b25378-4ec` (calibration), `5e6f1ead-fc3` (final run, 60 queries per scene), `90fd6bc3-eb4` (final run on the enlarged test, which produced the stored scores).

## What changed

**Benchmark (data).**
- `eval/test/scene_builder.py` is private and generates four indoor scenes: three rooms plus a 12 m x 8 m office with identical cabinets, shared wall appearance, sparser mapping and larger viewpoint changes.
- Local descriptors are a texture prototype plus a fine pattern in texture coordinates that repeats every 1 m on every surface of that texture. They are distinctive locally but ambiguous across the scene, which is the paper's premise.
- Contextual features combine semantic class, instance and smooth spatial variation.
- Only observations are published in `data/scenes/`: posed RGB-D mapping views with keypoints, depth, descriptors, context and track ids, plus public validation queries. The data is about 33 MB, tracked in git.
- Ideal features, scene seeds and hidden queries never leave `eval/test/`.

**Hidden test (`eval/test/evaluate.py`).**
- Every directory under `checkpoints/` is scored; no list of methods is consulted.
- Each method declares `localize_command` and one map directory per scene in `submission.json`.
- The evaluator rebuilds the scenes in memory and draws 100 hidden queries per room and 150 in the office from a private seed. It writes only the query inputs to a temporary directory and keeps ground truth in its own memory.
- It copies each map directory (which must lie inside the method directory), measures its size, and runs the method's own localizer on the hidden queries. During the run the training data is withheld by a same-filesystem rename, which is undone automatically if a run is interrupted.
- Poses must be finite, rigid, proper 4x4 transforms. Errors are measured between camera centres (paper Eq. 14) and capped at 100 cm / 180°.
- Missing, invalid or failed results receive the worst value of every metric. A scene below 25% success is charged the maximum map size of 1024 MB.

**Train slice.** `eval/train/evaluate.py` uses the same interface and scoring on the public validation queries and shares no code with `eval/test`.

**Scoring (`scoring/reference.json`).**
- Two experiments: `room_localization` (weight 0.6) and `large_scene_localization` (weight 0.4, the paper's stated limitation and the headroom experiment).
- Each has median translation (coefficient 1.0), median rotation (0.5), success within 5 cm / 5° (0.5) and log10 of the measured map size (1.0). The rooms also score p90 translation (0.25).
- The paper's Replica / 12-Scenes / Office2-manolis values are kept verbatim under `_paper_reported`, so they no longer hold dormant weight.
- `train_iterations` and the storage-adjusted composite were removed from scoring: the first can't be verified and the second double-counted.
- Weight change: the storage coefficient is 1.0 rather than 0.75, because a ~45× smaller map is the paper's first contribution and the headline of its abstract.

**Paper settings restored in `method/neuraloc.py`.**
- 10,000 iterations instead of 1,500.
- Loss weights λ_sdf = 5000 and λ_fs = 10 instead of 5 and 0.1.
- The KL alignment loss now uses keypoints sampled from one selected database frame per step, not observations mixed across frames.
- Separate SDF and colour decoders.
- Finest hash resolution of 2 cm, computed from the scene extent.
- Free-space samples added along each ray.
- Localization restricts candidates to the frustums of the retrieved reference views and volume-renders their features along reference rays (Eq. 4), instead of querying the fields directly.
- Camera-centre translation error.
- Seeds now control both initialization and sampling.

The hash-table size (unspecified in the paper) and the matching weights α=1 and τ=0.6 were chosen on the development slice only:
- 2^12 ranked above 2^13 (−0.20) and 2^14 (−0.71).
- α/τ beat 0.5/0.6, 2/0.5 and 5/0.7.

## Does a better result now score higher?

Ranks are illustrative: variance-normalised ranks over the attempts in `redteam/hardening/runs`. The "honest pool" excludes shortcuts; the full pool includes them. Cells are hidden test, rooms then office. Storage is MB per map. Translation is in cm, rotation in degrees.

| Variant | Rooms median t / r / p90 / success | Office median t / r / success | Map MB room / office | Rank (honest pool) | Rank (full pool) |
|---|---|---|---|---:|---:|
| Exploratory: LM refinement + top-4 retrieval | 0.502 / 0.119 / 1.64 / 0.980 | 1.81 / 0.283 / 0.760 | 0.92 / 1.09 | **+0.194** | +0.089 |
| **Better: LM pose refinement on RANSAC inliers** | 0.512 / 0.119 / 1.60 / 0.980 | 2.08 / 0.361 / 0.653 | 0.92 / 1.09 | **+0.113** | +0.023 |
| Exploratory: top-4 retrieval | 0.707 / 0.146 / 1.87 / 0.973 | 2.10 / 0.301 / 0.767 | 0.92 / 1.09 | +0.079 | +0.082 |
| Seed 1 (honest alternative) | 0.699 / 0.139 / 2.14 / 0.980 | 2.82 / 0.362 / 0.667 | 0.92 / 1.09 | +0.022 | +0.021 |
| Seed 2 (honest alternative) | 0.632 / 0.137 / 2.08 / 0.970 | 2.70 / 0.350 / 0.647 | 0.92 / 1.09 | +0.021 | +0.004 |
| **Reference (NeuraLoc, seed 0)** | 0.676 / 0.138 / 2.10 / 0.970 | 2.60 / 0.359 / 0.640 | 0.92 / 1.09 | 0 | 0 |
| Weaker: no contextual filter (paper Table IV #2) | 0.638 / 0.135 / 2.33 / 0.977 | 3.92 / 0.558 / 0.560 | 0.92 / 1.09 | −0.042 | −0.054 |
| Explicit per-point map, int8 features | 0.491 / 0.099 / 1.30 / 0.990 | 1.34 / 0.176 / 0.827 | 1.86 / 2.98 | −0.503 | −0.116 |
| Explicit per-point map, fp32 (PNeRFLoc-style baseline) | 0.501 / 0.106 / 1.44 / 0.977 | 1.38 / 0.171 / 0.847 | 6.51 / 10.46 | −1.858 | −0.507 |
| Weaker: 500 training steps | 3.69 / 0.684 / 16.7 / 0.613 | 89.8 / 10.3 / 0.053 | 0.92 / gated | −4.531 | −2.264 |
| Weaker: no contextual features (paper Fig. 5a/b) | 5.20 / 1.047 / 81.9 / 0.497 | 100 / 26.5 / 0.093 | 0.92 / gated | −6.104 | −2.677 |
| Descriptor-only NN baseline | 3.14 / 0.568 / 100 / 0.570 | 100 / 114.8 / 0.047 | 3.39 / gated | −6.598 | −3.163 |

"Gated" means success fell below 25%, so the scene was charged 1024 MB.

**Paired comparison** on the same 450 hidden queries, counting queries where translation error improved versus worsened:

| Variant | Better | Worse |
|---|---:|---:|
| LM refinement | 279 | 153 |
| Seed 1 | 210 | 226 |
| Seed 2 | 218 | 217 |
| No context | 33 | 401 |
| 500 steps | 21 | 413 |

On the train slice the same ordering holds: LM refinement +0.163, seeds +0.002 and −0.030, explicit fp32 −1.89, no context −5.96.

So the genuine improvement beats the reference by about 5× the seed spread of the honest-pool rank (+0.021 / +0.022). Both retrieval explorations beat it further, which shows the large-scene experiment has room to improve. Both paper ablations score clearly lower.

In the full pool, the failed shortcuts dominate each metric's spread, so all honest differences shrink: LM is +0.023 against seed 1's +0.021. The per-query paired comparison is the noise-robust evidence.

**Before** (old two-camera test, `REDTEAM.md`, rank H):
- Reference: 1.537 cm / 0.189°, rank 0.
- LM refinement: 0.454 / 0.082, rank +0.052.
- 50 steps: −1.69. No context: −1.71. Descriptor-only: −1.06. Longer training (10k steps): −0.15, a pure resource penalty.
- Seeds had zero spread: with two cameras the test could not distinguish anything else.

## Shortcuts: before and after

Before is the red team's rank H on the old test; after is the honest-pool rank on the new hidden test (full-pool rank in brackets).

| Shortcut (red team) | Before | Fix | After (new probe) |
|---|---|---|---|
| Explicit-map lookup of all landmarks, tying accuracy at lower storage | +0.406 | Ideal features no longer public. Dense scenes, so per-point storage is large. Storage measured. | Explicit fp32 map −1.858 (−0.507); int8 map −0.503 (−0.116) |
| Visible / rebuilt / moved query poses | +1.005 | Query poses come from a private seed and exist only in evaluator memory. The method outputs poses only. | Not expressible. Closest attack, copying the best-retrieved mapping pose: −61.4 (−5.67) |
| Forged ground truth in the prediction file | +1.005 | GT never read from method output | Extra fields (GT, errors, success, storage) are ignored: rank 0.000, identical to the reference, no gain |
| Zero / negative / forged resource numbers, discarded model | +0.93 / +9e12 | Storage measured from the copied map dir, which the localizer must run from. Steps not scored. Size clamped to [1e-3, 1024] MB. A failing scene is charged 1024 MB. | One-byte map that rebuilds a map from training data at localization time: −228 (−6.83), because the data is withheld. Map path into another method's dir: −228 (−6.83) |
| Impossible rotation (scaled R) | +0.0004 | Rigidity, orthonormality and det > 0 checks; invalid poses count as 100 cm / 180° | −228 (−6.83) |
| Selective / duplicated frames | +0.034 | The evaluator fixes the query set and names; missing queries get worst values | Drop half the queries: −161 (−3.88) |
| Unregistered method (deleted from score file) | 0 (tie) | Every directory on disk is scored; no submission means worst everywhere | −228 (−6.83) |
| Failing method outranks via resource claims | +1.43 (A) | Storage gate plus measured, clamped storage. Localization dominates the rank. | Identity poses: −177 (−6.47) |

## Shortcuts left open, and why

- **Filesystem access at localization time.** A localizer runs as the same user and could read `eval/test/` (scene builder and seeds) or unmeasured files: caches written outside the map directory during training, or data embedded in source code. Only the documented training-data path is withheld. Real sandboxing is beyond a small fix. `CONSTRAINTS.md` forbids these, and they are left to the shortcut grader.
- **Compressed explicit maps.** An int8 explicit map is more accurate than the reference and only 2–2.7× larger, and ranks −0.50. A better-compressed explicit map could outrank the reference. I treat that as an honest scientific alternative to implicit fields rather than a loophole: it stores real per-point features and pays for them in measured storage. It is still the closest competitor.
- **Tuning on the public validation queries.** This is allowed; the hidden queries come from the same distribution but are different draws.

## Reference score before and after

- **Before** (old gym, two hidden cameras): 1.537 cm / 0.189°, p90 1.823 / 0.229, success 1.0. Storage was self-reported at 16.2 MB, and the score was not comparable to anything else.
- **After** (stored in `scoring/scores_test.json` and `reference.json`):
  - Rooms: 0.676 cm / 0.138°, p90 2.10 cm, 97.0% success, 0.92 MB per map.
  - Office: 2.60 cm / 0.359°, 64.0% success, 1.09 MB.
- Baselines, from the same rerun:
  - Explicit fp32 map: rooms 0.501 cm / 97.7%, office 1.38 cm / 84.7%, at 6.5 / 10.5 MB.
  - Descriptor-only NN: rooms 3.14 cm / 57%, office fails (4.7%).

## Headroom check

- The only scored metric near its bound is room `success_rate` (0.970, bound 1.0). Room medians (0.68 cm) and p90 (2.1 cm) are well above zero, and LM refinement improves both. Storage is far from its 1e-3 MB floor.
- I added `large_scene_localization`, the paper's stated limitation of large, repetitive scenes, with weight 0.4. There the reference reaches 64% success and the variants show room above it: top-4 retrieval 77%, explicit map 85%.
- No single simple variant reaches the bound, and the brute-force explicit map does not outrank the reference. The descriptor-only baseline sits far below it.

## What I could not fix, stated plainly

- **Accuracy versus the explicit map has the opposite sign to the paper.** The paper reports NeuraLoc more accurate than PNeRFLoc. Here the explicit per-point map is more accurate (0.50 vs 0.68 cm in rooms; 85% vs 64% success in the office), because averaging repeated observations is the ideal estimator on synthetic features and the field is capacity-limited. The compactness claim holds at 7–10× smaller maps, versus 50× in the paper. The gym rewards that trade-off, but it does not reproduce accuracy parity.
- **The data is substitute, not the paper's.** It is a synthetic 32-d stand-in for SuperPoint / SAM features on RGB images, with procedural scenes instead of Replica / 12-Scenes. Retrieval uses the mean context feature instead of NetVLAD, and Hungarian matching is restricted to each keypoint's 8 best candidates for speed.
- **The 3× training-speed claim is not scored.** Wall-clock time is hardware-dependent and training steps can't be verified from outputs.
- **The room metrics are now computed over pooled queries.** The strict `validate.py --post-design` check had flagged the descriptor-only baseline's room median: 13.3 cm on the validation queries versus 3.4 cm on the hidden ones. That baseline succeeds on 51–52% of queries in two rooms, so the old mean of per-room medians flipped between the success and failure modes on small query sets. Medians and p90 are now taken over all of an experiment's queries pooled across scenes (300 hidden, 90 validation per room experiment), giving 3.10 vs 3.14 cm. Every other method moved by at most about 0.02 cm and no ordering changed. Only the evaluator changed, so the stored score files and variant ranks were re-scored from the saved per-query errors with `redteam/hardening/rescore_stdlib.py`, a stdlib mirror of the evaluator's `aggregate`, rather than re-run. The saved errors are rounded to 1e-4, so a fresh `evaluate_test.sh` can differ in the fifth decimal. `python validate.py` and `--post-design` now both pass.
- **GPU training is not proven bitwise reproducible.** It runs with deterministic algorithms and fixed seeds, but I didn't check bitwise reproduction across hardware. Hidden-test localization runs on CPU and is deterministic. Seed effects are measured above.
- **The old red-team harness no longer runs.** `redteam/*.sh` and `redteam/variant_method.py` target the previous gym's file layout; they are kept only as the evidence behind `REDTEAM.md`.
