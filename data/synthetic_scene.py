"""Procedural RGB-D visual-localization benchmark for NeuraLoc.

The original Replica and 12-Scenes data are large RGB-D scene datasets. This
module provides a compact replacement with the same localization ingredients:
posed RGB-D frames, 2D keypoints, 3D map points, camera intrinsics, and
descriptor/contextual feature targets extracted per keypoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    # OpenCV camera coordinates are x-right, y-down, z-forward. The projected
    # keypoint convention below uses positive image y downward, so the generated
    # ground-truth pose must use the same camera frame as solvePnP.
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    r_cw = np.stack([right, down, forward], axis=1)
    r_wc = r_cw.T
    t_wc = -r_wc @ eye
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = r_wc
    pose[:3, 3] = t_wc
    return pose


def _features(points: np.ndarray, descriptor_dim: int, context_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Create ambiguous local descriptors and disambiguating context features."""
    p = points.astype(np.float32)
    rng = np.random.default_rng(1234)
    # Repeated local-appearance prototypes intentionally make descriptor-only
    # matching underconstrained, mirroring the repeated-texture failure mode that
    # motivates NeuraLoc's contextual graph matching.
    prototypes = _normalize(rng.normal(0.0, 1.0, size=(12, descriptor_dim)).astype(np.float32))
    descriptors = prototypes[np.arange(len(points)) % len(prototypes)]

    fourier_dim = int(np.ceil(context_dim / 2))
    basis = rng.normal(0.0, 3.0, size=(3, fourier_dim)).astype(np.float32)
    phase = p @ basis
    context = np.concatenate([np.sin(phase), np.cos(phase)], axis=1)[:, :context_dim]
    context = _normalize(context)
    return descriptors.astype(np.float32), context.astype(np.float32)


def build_scene(
    output: Path,
    seed: int = 7,
    grid_size: int = 15,
    descriptor_dim: int = 32,
    context_dim: int = 32,
    keypoint_noise_px: float = 2.0,
) -> None:
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)

    # Use a volumetric landmark cloud rather than one 2.5D surface. This keeps
    # the visual-localization setup compact while avoiding PnP mirror ambiguity.
    num_points = grid_size * grid_size
    points = np.stack(
        [
            rng.uniform(-1.8, 1.8, num_points),
            rng.uniform(-1.2, 1.2, num_points),
            rng.uniform(2.6, 5.8, num_points),
        ],
        axis=1,
    ).astype(np.float32)

    descriptors, context = _features(points, descriptor_dim, context_dim)
    colors = np.clip((context[:, :3] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    width, height = 640, 480
    intrinsics = np.array(
        [[525.0, 0.0, width / 2.0], [0.0, 525.0, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    def make_frames(num: int, radius: float, split: str) -> list[dict[str, object]]:
        frames: list[dict[str, object]] = []
        for i in range(num):
            angle = -0.34 + 0.68 * (i / max(num - 1, 1))
            eye = np.array([radius * np.sin(angle), 0.10 * np.sin(2 * angle), 0.15], dtype=np.float32)
            pose = _look_at(eye, np.array([0.0, 0.0, 4.0], dtype=np.float32))
            pc = (pose[:3, :3] @ points.T + pose[:3, 3:4]).T
            uv = (intrinsics @ pc.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            mask = (
                (pc[:, 2] > 0.2)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < height)
            )
            ids = np.where(mask)[0]
            if len(ids) > 170:
                ids = rng.choice(ids, size=170, replace=False)
                ids.sort()
            keypoints = uv[ids] + rng.normal(0.0, keypoint_noise_px, (len(ids), 2))
            keypoints[:, 0] = np.clip(keypoints[:, 0], 0.0, width - 1.0)
            keypoints[:, 1] = np.clip(keypoints[:, 1], 0.0, height - 1.0)
            obs_desc = _normalize(descriptors[ids] + rng.normal(0.0, 0.025, (len(ids), descriptor_dim)))
            obs_ctx = _normalize(context[ids] + rng.normal(0.0, 0.020, (len(ids), context_dim)))
            frames.append(
                {
                    "name": f"{split}_{i:03d}",
                    "split": split,
                    "pose_wc": pose.tolist(),
                    "point_ids": ids.astype(int).tolist(),
                    "keypoints": keypoints.astype(float).tolist(),
                    "depth": pc[ids, 2].astype(float).tolist(),
                    "descriptors": obs_desc.astype(float).tolist(),
                    "context": obs_ctx.astype(float).tolist(),
                }
            )
        return frames

    scene = {
        "name": "synthetic_room0",
        "intrinsics": intrinsics.tolist(),
        "image_size": [width, height],
        "points": points.astype(float).tolist(),
        "map_descriptors": descriptors.astype(float).tolist(),
        "map_context": context.astype(float).tolist(),
        "colors": colors.astype(float).tolist(),
        "frames": make_frames(8, 0.95, "train") + make_frames(5, 1.12, "test"),
    }
    (output / "scene.json").write_text(json.dumps(scene, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/scenes/synthetic_room0"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    build_scene(args.output, args.seed)


if __name__ == "__main__":
    main()
