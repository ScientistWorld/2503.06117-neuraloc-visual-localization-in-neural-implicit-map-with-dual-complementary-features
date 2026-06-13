# Scientist Constraints

## Data
Use the provided benchmark generator and its default split in `data/synthetic_scene.py`. Do not add external RGB-D scenes, extra test frames, or hand-labeled correspondences when reporting scores for this gym. The benchmark is designed to isolate localization from a fixed posed RGB-D scene.

## Evaluation Protocol
Report scores only through `scripts/evaluate.sh` using prediction artifacts written by the method. Do not modify `eval/` to call the method implementation or regenerate predictions internally.

## Resource Accounting
The submitted method must report the disk size of all scene-specific assets needed at inference time in `model_storage_mb`. Large explicit per-point feature maps may be used only if their storage is included and they remain subject to the efficiency target.

## Compliance Checklist
Future submissions should satisfy all of the following:

- Use the default generated scene and train/test split.
- Write predictions in the same artifact format consumed by `eval/evaluate.py`.
- Keep `eval/` independent from method implementation code.
- Report learned or stored scene-map size in `model_storage_mb`.
