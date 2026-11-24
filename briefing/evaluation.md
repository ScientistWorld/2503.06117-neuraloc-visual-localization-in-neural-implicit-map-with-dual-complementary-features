# Evaluation

## Interface

Every sub-directory of `checkpoints/` is one method, keyed by its directory name. It must contain

```json
submission.json = {
  "localize_command": ["python", "my_method/localize.py"],
  "maps": {"room_a": "maps/room_a", "room_b": "maps/room_b", "room_c": "maps/room_c", "office_large": "maps/office_large"}
}
```

For every scene the evaluator copies the declared map directory (it must lie inside the method directory) to a temporary location, measures its size, and runs

```
<localize_command> --map <copy of map dir> --queries <queries.npz> --output <poses.json>
```

from the workspace root. `queries.npz` has the format of `data/scenes/<scene>/val_queries.npz` without ground truth. The localizer must write `{"poses": {"<query name>": [[4x4 world-to-camera matrix]], ...}}`. Nothing else in the output is read. While localizers run, the public training data (`data/scenes`) is withheld, so a map directory must contain everything the localizer needs.

- `bash scripts/evaluate_train.sh` - public validation queries -> `scoring/scores_train.json`
- `bash scripts/evaluate_test.sh` - hidden queries (100 per room, 150 in the office) generated at test time -> `scoring/scores_test.json`
- `bash scripts/evaluate.sh` - same as the train slice, written to `scoring/scores.json`

Train and test use the same scoring code and the same query distribution; only the query draws differ.

## Pose Validation and Errors

- A pose is valid only if it is a finite 4x4 matrix with last row `[0, 0, 0, 1]` and a proper rotation block (`R^T R = I` within 1e-3, `det R > 0`). Missing, malformed or invalid poses count as 100 cm / 180 degrees.
- Translation error: distance between estimated and true camera centres, in cm, capped at 100 cm.
- Rotation error: `arccos((trace(R_gt^T R_est) - 1) / 2)` in degrees.
- Success: within 5 cm and 5 degrees.

## Scored Experiments

| Experiment | Weight | Scenes | Metrics (coefficient, direction) |
|---|---:|---|---|
| `room_localization` | 0.6 | room_a, room_b, room_c | median translation cm (1.0, lower), median rotation deg (0.5, lower), p90 translation cm (0.25, lower), success rate (0.5, higher), log10 map MB (1.0, lower) |
| `large_scene_localization` | 0.4 | office_large | median translation cm (1.0, lower), median rotation deg (0.5, lower), success rate (0.5, higher), log10 map MB (1.0, lower) |

Medians, p90 and success rate are computed over all of the experiment's queries pooled across its scenes (each room contributes the same number of queries); per-scene values are in the diagnostics files.

**Map size** is the total size of the files in the declared map directory, as measured by the evaluator, clamped to [1e-3, 1024] MB and averaged in log10 over scenes. A scene whose success rate is below 0.25, or whose run fails, is charged 1024 MB, so a method cannot trade away localization for a small map.

**Failures.** A method directory without a valid `submission.json`, a missing map, a crashing localizer or an unreadable output receives the worst value of every metric for the affected scenes. Timing is recorded in the diagnostics for information only and is never scored.

## Ranking

A method's rank is the sum over experiments and metrics of `weight x |coefficient| x improvement over the reference / spread of that metric across ranked attempts`, with improvements taken in each metric's better direction. Only `scoring/scores_test.json` is ranked.

## Paper Context

The paper reports median translation / rotation error on Replica (8 scenes) and 12-Scenes, and map storage / training time on Office2/manolis. Those values are kept in `scoring/reference.json` under `_paper_reported`. They are on a different scale from this benchmark and are not targets.
