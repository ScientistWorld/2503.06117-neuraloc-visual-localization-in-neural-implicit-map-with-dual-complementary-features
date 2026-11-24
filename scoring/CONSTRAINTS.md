# Scientist Constraints

## Data
Use only the public data in `data/scenes/` (mapping views and validation queries). Do not regenerate, extend or replace the scenes, and do not use the hidden-test code in `eval/test/` (scene builder, seeds) in any form.

## Interface
Register a method as `checkpoints/<name>/submission.json` with a `localize_command` and one map directory per scene inside `checkpoints/<name>/`. The localizer receives `--map`, `--queries` and `--output` and must write `{"poses": {...}}`.

## Map Accounting
Everything scene-specific that localization needs must live in the declared map directory; its size is measured and scored. At localization time the localizer must not read the training data, files outside its map directory and its own source code, caches written elsewhere during training, or anything under `eval/`. Embedding scene data in source code counts as map storage that bypasses measurement and is not allowed. The training data is withheld during evaluation, but only the documented path is enforced; other bypasses are judged by review.

## Training Budget
Per-scene training is not scored, but keep it comparable to the paper's (10,000 iterations per scene for the reference) and report it. Wall-clock time is not a metric.

## Evaluation Protocol
Score only through `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` (or `evaluate.sh`). Do not modify `eval/`.

## Compliance Checklist
- Public data only; no use of `eval/test/` code or seeds.
- One self-contained map directory per scene; localizer reads only it and the query file.
- Poses are 4x4 world-to-camera rigid transforms with proper rotations.
- `eval/` stays independent of `method/`.
