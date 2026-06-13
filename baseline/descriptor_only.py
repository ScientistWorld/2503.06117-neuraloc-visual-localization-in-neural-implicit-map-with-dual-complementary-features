from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def pose_errors(pose_est: np.ndarray, pose_gt: np.ndarray) -> tuple[float, float]:
    rot = pose_est[:3, :3] @ pose_gt[:3, :3].T
    val = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.linalg.norm(pose_est[:3, 3] - pose_gt[:3, 3]) * 100.0), float(np.degrees(np.arccos(val)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/scenes/synthetic_room0"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/descriptor_only"))
    args = parser.parse_args()
    scene = json.loads((args.data / "scene.json").read_text())
    points = np.asarray(scene["points"], dtype=np.float32)
    map_desc = np.asarray(scene["map_descriptors"], dtype=np.float32)
    k = np.asarray(scene["intrinsics"], dtype=np.float32)
    predictions = []
    for frame in [f for f in scene["frames"] if f["split"] == "test"]:
        q_desc = np.asarray(frame["descriptors"], dtype=np.float32)
        keypoints = np.asarray(frame["keypoints"], dtype=np.float32)
        rows, cols = linear_sum_assignment(-(q_desc @ map_desc.T))
        gt_ids = np.asarray(frame["point_ids"], dtype=np.int64)
        match_accuracy = float(np.mean(cols == gt_ids[rows])) if len(rows) else 0.0
        ok, rvec, tvec, inlier_idx = cv2.solvePnPRansac(
            points[cols].astype(np.float32),
            keypoints[rows].astype(np.float32),
            k,
            None,
            iterationsCount=250,
            reprojectionError=4.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        pose = np.eye(4, dtype=np.float32)
        if ok:
            pose[:3, :3] = cv2.Rodrigues(rvec)[0].astype(np.float32)
            pose[:3, 3] = tvec[:, 0].astype(np.float32)
        gt = np.asarray(frame["pose_wc"], dtype=np.float32)
        te, re = pose_errors(pose, gt)
        predictions.append(
            {
                "frame": frame["name"],
                "success": bool(ok),
                "translation_error_cm": te,
                "rotation_error_deg": re,
                "matches": int(len(rows)),
                "inliers": 0 if inlier_idx is None else int(len(inlier_idx)),
                "match_accuracy": match_accuracy,
                "estimated_pose_wc": pose.tolist(),
                "gt_pose_wc": gt.tolist(),
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    explicit_mb = (points.nbytes + map_desc.nbytes) / (1024 * 1024)
    (args.output / "predictions.json").write_text(
        json.dumps(
            {
                "experiment": "synthetic_room0_localization",
                "method": "descriptor_only",
                "predictions": predictions,
                "artifacts": {"model_storage_mb": explicit_mb, "explicit_map_storage_mb": explicit_mb},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
