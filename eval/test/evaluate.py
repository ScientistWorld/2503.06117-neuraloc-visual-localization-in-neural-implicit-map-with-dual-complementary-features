from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


SLICE = "test"
SPLIT_PARITY = 1
SUCCESS_TRANSLATION_CM = 5.0
SUCCESS_ROTATION_DEG = 5.0
INVALID_TRANSLATION_CM = 1_000_000.0
INVALID_ROTATION_DEG = 180.0
MODEL_STORAGE_CM_PENALTY = 0.02
EXPLICIT_STORAGE_CM_PENALTY = 0.10
TRAIN_ITERATION_CM_PENALTY = 0.0001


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


def pose_matrix(value: object) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    pose: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 4:
            return None
        try:
            parsed = [float(item) for item in row]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(item) for item in parsed):
            return None
        pose.append(parsed)
    return pose


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def translation_norm_cm(est: list[list[float]], gt: list[list[float]]) -> float:
    return 100.0 * math.sqrt(sum((est[i][3] - gt[i][3]) ** 2 for i in range(3)))


def rotation_error_deg(est: list[list[float]], gt: list[list[float]]) -> float:
    trace = 0.0
    for i in range(3):
        for k in range(3):
            trace += est[i][k] * gt[i][k]
    val = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(val))


def pose_errors(pred: dict[str, object]) -> tuple[float, float, float]:
    est = pose_matrix(pred.get("estimated_pose_wc"))
    gt = pose_matrix(pred.get("gt_pose_wc"))
    if est is None or gt is None:
        return INVALID_TRANSLATION_CM, INVALID_ROTATION_DEG, 0.0
    translation_cm = translation_norm_cm(est, gt)
    rotation_deg = rotation_error_deg(est, gt)
    if not math.isfinite(translation_cm) or not math.isfinite(rotation_deg):
        return INVALID_TRANSLATION_CM, INVALID_ROTATION_DEG, 0.0
    return translation_cm, rotation_deg, 1.0


def expected_methods(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    data = json.loads(path.read_text())
    methods: set[str] = set()
    for experiment in data.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return methods


def discover_runs(search_root: Path, required_methods: set[str]) -> list[Path]:
    if not search_root.exists():
        return []
    runs: list[Path] = []
    seen: set[str] = set()
    for predictions_path in sorted(search_root.glob("*/predictions.json")):
        data = json.loads(predictions_path.read_text())
        name = method_name(data["method"])
        if required_methods and name not in required_methods:
            continue
        runs.append(predictions_path.parent)
        seen.add(name)
    missing = required_methods - seen
    if missing:
        names = ", ".join(sorted(missing))
        raise SystemExit(f"Missing run directories for methods from scoring/scores_train.json: {names}")
    return runs


def summarize(path: Path) -> tuple[str, dict[str, float]]:
    data = json.loads((path / "predictions.json").read_text())
    preds = select_predictions(data["predictions"])
    recomputed = [pose_errors(p) for p in preds]
    trans = [item[0] for item in recomputed]
    rot = [item[1] for item in recomputed]
    valid = [item[2] for item in recomputed]
    inliers = [float(p["inliers"]) for p in preds]
    success = [
        1.0 if t <= SUCCESS_TRANSLATION_CM and r <= SUCCESS_ROTATION_DEG else 0.0
        for t, r in zip(trans, rot)
    ]
    artifacts = data.get("artifacts", {})
    return method_name(data["method"]), {
        "median_translation_cm": median(trans),
        "median_rotation_deg": median(rot),
        "p90_translation_cm": percentile(trans, 90),
        "p90_rotation_deg": percentile(rot, 90),
        "mean_inliers": mean(inliers),
        "success_rate": mean(success),
        "pose_valid_rate": mean(valid),
        "model_storage_mb": float(artifacts.get("model_storage_mb", 0.0)),
        "explicit_map_storage_mb": float(artifacts.get("explicit_map_storage_mb", 0.0)),
        "num_predictions": float(len(preds)),
    }


def storage_adjusted_translation(metrics: dict[str, float], train_iterations: float) -> float:
    return float(
        metrics["median_translation_cm"]
        + MODEL_STORAGE_CM_PENALTY * metrics["model_storage_mb"]
        + EXPLICIT_STORAGE_CM_PENALTY * metrics["explicit_map_storage_mb"]
        + TRAIN_ITERATION_CM_PENALTY * train_iterations
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", type=Path, default=None)
    parser.add_argument("--search-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--diagnostics-output", type=Path, default=Path("scoring/diagnostics_test.json"))
    args = parser.parse_args()

    required_methods = expected_methods(args.train_scores)
    runs = args.runs if args.runs else discover_runs(args.search_root, required_methods)
    if not runs:
        raise SystemExit("No run directories supplied and none discovered under checkpoints/")

    localization: dict[str, dict[str, float]] = {}
    efficiency: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    for run in runs:
        method, metrics = summarize(run)
        if required_methods and method not in required_methods:
            continue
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
            "storage_adjusted_translation_cm": storage_adjusted_translation(metrics, train_iterations),
            "train_iterations": train_iterations,
            "model_storage_mb": metrics["model_storage_mb"],
            "explicit_map_storage_mb": metrics["explicit_map_storage_mb"],
        }
    missing = required_methods - set(localization)
    if missing:
        names = ", ".join(sorted(missing))
        raise SystemExit(f"Missing test scores for methods from scoring/scores_train.json: {names}")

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
