from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE = "train"
SPLIT_PARITY = 0
SUCCESS_TRANSLATION_CM = 5.0
SUCCESS_ROTATION_DEG = 5.0
INVALID_TRANSLATION_CM = 1_000_000.0
INVALID_ROTATION_DEG = 180.0


def method_name(raw: str) -> str:
    return "neuraloc" if raw == "neuraloc_full" else raw


def frame_index(pred: dict[str, object]) -> int:
    frame = str(pred.get("frame", ""))
    try:
        return int(frame.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def select_predictions(predictions: list[dict[str, object]]) -> list[dict[str, object]]:
    selected = [p for p in predictions if frame_index(p) % 2 == SPLIT_PARITY]
    if not selected:
        raise ValueError(f"{SLICE} slice selected no predictions")
    return selected


def pose_matrix(value: object) -> np.ndarray | None:
    try:
        pose = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        return None
    return pose


def pose_errors(pred: dict[str, object]) -> tuple[float, float, float]:
    est = pose_matrix(pred.get("estimated_pose_wc"))
    gt = pose_matrix(pred.get("gt_pose_wc"))
    if est is None or gt is None:
        return INVALID_TRANSLATION_CM, INVALID_ROTATION_DEG, 0.0
    rot = est[:3, :3] @ gt[:3, :3].T
    val = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    translation_cm = float(np.linalg.norm(est[:3, 3] - gt[:3, 3]) * 100.0)
    rotation_deg = float(np.degrees(np.arccos(val)))
    if not np.isfinite(translation_cm) or not np.isfinite(rotation_deg):
        return INVALID_TRANSLATION_CM, INVALID_ROTATION_DEG, 0.0
    return translation_cm, rotation_deg, 1.0


def discover_runs(search_root: Path) -> list[Path]:
    if not search_root.exists():
        return []
    return sorted(path.parent for path in search_root.glob("*/predictions.json"))


def summarize(path: Path) -> tuple[str, dict[str, float]]:
    data = json.loads((path / "predictions.json").read_text())
    preds = select_predictions(data["predictions"])
    recomputed = [pose_errors(p) for p in preds]
    trans = np.asarray([item[0] for item in recomputed], dtype=np.float64)
    rot = np.asarray([item[1] for item in recomputed], dtype=np.float64)
    valid = np.asarray([item[2] for item in recomputed], dtype=np.float64)
    inliers = np.asarray([p["inliers"] for p in preds], dtype=np.float64)
    success = (trans <= SUCCESS_TRANSLATION_CM) & (rot <= SUCCESS_ROTATION_DEG)
    artifacts = data.get("artifacts", {})
    return method_name(data["method"]), {
        "median_translation_cm": float(np.median(trans)),
        "median_rotation_deg": float(np.median(rot)),
        "p90_translation_cm": float(np.percentile(trans, 90)),
        "p90_rotation_deg": float(np.percentile(rot, 90)),
        "mean_inliers": float(np.mean(inliers)),
        "success_rate": float(np.mean(success)),
        "pose_valid_rate": float(np.mean(valid)),
        "model_storage_mb": float(artifacts.get("model_storage_mb", 0.0)),
        "explicit_map_storage_mb": float(artifacts.get("explicit_map_storage_mb", 0.0)),
        "num_predictions": float(len(preds)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", type=Path, default=None)
    parser.add_argument("--search-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--diagnostics-output", type=Path, default=Path("scoring/diagnostics_train.json"))
    args = parser.parse_args()

    runs = args.runs if args.runs else discover_runs(args.search_root)
    if not runs:
        raise SystemExit("No run directories supplied and none discovered under checkpoints/")

    localization: dict[str, dict[str, float]] = {}
    efficiency: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    for run in runs:
        method, metrics = summarize(run)
        diagnostics[method] = metrics
        localization[method] = {
            "median_translation_cm": metrics["median_translation_cm"],
            "median_rotation_deg": metrics["median_rotation_deg"],
            "p90_translation_cm": metrics["p90_translation_cm"],
            "p90_rotation_deg": metrics["p90_rotation_deg"],
            "success_rate": metrics["success_rate"],
            "pose_valid_rate": metrics["pose_valid_rate"],
        }
        args_path = run / "run_args.json"
        if method == "descriptor_only":
            train_iterations = 0.0
        else:
            train_iterations = float(json.loads(args_path.read_text()).get("steps", 0)) if args_path.exists() else 0.0
        efficiency[method] = {
            "train_iterations": train_iterations,
            "model_storage_mb": metrics["model_storage_mb"],
            "explicit_map_storage_mb": metrics["explicit_map_storage_mb"],
        }

    payload = {
        "experiments": {
            "synthetic_room0_dual_feature_localization": {"results": localization},
            "synthetic_room0_map_efficiency": {"results": efficiency},
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_output.write_text(json.dumps({"slice": SLICE, "localization_runs": diagnostics}, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
