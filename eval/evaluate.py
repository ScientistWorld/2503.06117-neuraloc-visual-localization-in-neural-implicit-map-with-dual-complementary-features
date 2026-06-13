from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path: Path) -> tuple[str, dict[str, float]]:
    data = json.loads((path / "predictions.json").read_text())
    preds = data["predictions"]
    trans = np.asarray([p["translation_error_cm"] for p in preds], dtype=np.float64)
    rot = np.asarray([p["rotation_error_deg"] for p in preds], dtype=np.float64)
    inliers = np.asarray([p["inliers"] for p in preds], dtype=np.float64)
    success = np.asarray([p["success"] for p in preds], dtype=np.float64)
    artifacts = data.get("artifacts", {})
    method = "neuraloc" if data["method"] == "neuraloc_full" else data["method"]
    return method, {
        "median_translation_cm": float(np.median(trans)),
        "median_rotation_deg": float(np.median(rot)),
        "mean_inliers": float(np.mean(inliers)),
        "success_rate": float(np.mean(success)),
        "model_storage_mb": float(artifacts.get("model_storage_mb", 0.0)),
        "explicit_map_storage_mb": float(artifacts.get("explicit_map_storage_mb", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--diagnostics-output", type=Path, default=Path("scoring/diagnostics.json"))
    args = parser.parse_args()
    localization = {}
    efficiency = {}
    diagnostics = {}
    for run in args.runs:
        method, metrics = summarize(run)
        diagnostics[method] = metrics
        localization[method] = {
            "median_translation_cm": metrics["median_translation_cm"],
            "median_rotation_deg": metrics["median_rotation_deg"],
            "success_rate": metrics["success_rate"],
        }
        if method == "neuraloc":
            args_path = run / "run_args.json"
            efficiency[method] = {
                "train_iterations": float(json.loads(args_path.read_text()).get("steps", 0)) if args_path.exists() else 0.0,
                "model_storage_mb": metrics["model_storage_mb"],
                "explicit_map_storage_mb": metrics["explicit_map_storage_mb"],
            }
        elif method == "descriptor_only":
            efficiency[method] = {
                "train_iterations": 0.0,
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
    args.diagnostics_output.write_text(json.dumps({"localization_runs": diagnostics}, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
