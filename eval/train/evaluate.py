from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE = "train"
SPLIT_PARITY = 0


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


def discover_runs(search_root: Path) -> list[Path]:
    if not search_root.exists():
        return []
    return sorted(path.parent for path in search_root.glob("*/predictions.json"))


def summarize(path: Path) -> tuple[str, dict[str, float]]:
    data = json.loads((path / "predictions.json").read_text())
    preds = select_predictions(data["predictions"])
    trans = np.asarray([p["translation_error_cm"] for p in preds], dtype=np.float64)
    rot = np.asarray([p["rotation_error_deg"] for p in preds], dtype=np.float64)
    inliers = np.asarray([p["inliers"] for p in preds], dtype=np.float64)
    success = np.asarray([p["success"] for p in preds], dtype=np.float64)
    artifacts = data.get("artifacts", {})
    return method_name(data["method"]), {
        "median_translation_cm": float(np.median(trans)),
        "median_rotation_deg": float(np.median(rot)),
        "mean_inliers": float(np.mean(inliers)),
        "success_rate": float(np.mean(success)),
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
            "success_rate": metrics["success_rate"],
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
