"""Loader for the indoor visual-localization benchmark data.

Each scene directory ``data/scenes/<scene>/`` contains:

``train_views.npz`` (mapping data: posed RGB-D views with extracted 2D features)
    intrinsics   (3, 3)  float32   pinhole intrinsics shared by all images
    image_size   (2,)    int32     width, height in pixels
    poses_wc     (V,4,4) float32   world-to-camera extrinsics, OpenCV camera axes
    obs_offsets  (V+1,)  int64     observations of view v are rows offsets[v]:offsets[v+1]
    keypoints    (M, 2)  float32   detected keypoint pixel coordinates (u, v)
    depth        (M,)    float32   sensor depth (camera z, metres) at each keypoint
    track_id     (M,)    int32     multi-view track (same 3D landmark) of each keypoint
    descriptors  (M,32)  int8      local keypoint descriptors, quantised (x / 127)
    context      (M,32)  int8      semantic contextual features, quantised (x / 127)
    colors       (M, 3)  uint8     RGB at each keypoint

``val_queries.npz`` (public development queries, same format as hidden ones)
    intrinsics, image_size
    query_names  (Q,)    str
    kp_offsets   (Q+1,)  int64
    keypoints    (N, 2)  float32
    descriptors  (N,32)  int8
    context      (N,32)  int8
    gt_poses_wc  (Q,4,4) float64   ground truth (validation file only)

Query keypoints include spurious detections that do not belong to any mapped
landmark. Features must be divided by 127 and L2-normalised before use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SCENES = ["room_a", "room_b", "room_c", "office_large"]


def dequantize(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float32) / 127.0
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_train_views(scene_dir: Path) -> dict[str, np.ndarray]:
    return load_npz(Path(scene_dir) / "train_views.npz")


def load_queries(path: Path) -> dict[str, np.ndarray]:
    return load_npz(Path(path))
