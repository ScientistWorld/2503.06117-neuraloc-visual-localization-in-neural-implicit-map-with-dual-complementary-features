"""Explicit point-feature map baselines.

``explicit_map``  : stores, for every mapped 3D landmark, its position and the
                    multi-view average of its 2D descriptor and contextual
                    feature (float32), i.e. the explicit per-point feature
                    storage that the implicit map is designed to avoid. It is
                    localized with the same retrieval, dual-feature matching
                    graph, Hungarian assignment and RANSAC-PnP as NeuraLoc, so
                    the only difference is how features are stored.
``descriptor_nn`` : stores positions and averaged descriptors only and matches
                    query descriptors to the whole map by mutual nearest
                    neighbours before RANSAC-PnP (no context, no graph).

Commands:
  build --scene S --mode {dual,descriptor} --output DIR [--dtype float32|float16|int8]
  localize --map DIR --queries FILE --output FILE [--mode ...]
  submission --output DIR --name NAME [--mode ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SCENES = ["room_a", "room_b", "room_c", "office_large"]


def dequantize(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float32) / 127.0
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def centres(poses: np.ndarray) -> np.ndarray:
    return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])


def per_track_mean(values: np.ndarray, track: np.ndarray, n: int) -> np.ndarray:
    sums = np.zeros((n, values.shape[1]), dtype=np.float64)
    np.add.at(sums, track, values)
    return sums / np.maximum(np.bincount(track, minlength=n), 1)[:, None]


def encode(x: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "int8":
        return np.clip(np.round(x * 127), -127, 127).astype(np.int8)
    return x.astype(dtype)


def build(args: argparse.Namespace) -> None:
    v = load_npz(args.data / args.scene / "train_views.npz")
    poses = v["poses_wc"].astype(np.float64)
    off = v["obs_offsets"]
    view = np.repeat(np.arange(len(poses)), np.diff(off))
    kp = v["keypoints"].astype(np.float64)
    rays = np.concatenate([kp, np.ones((len(kp), 1))], 1) @ np.linalg.inv(v["intrinsics"].astype(np.float64)).T
    xyz = centres(poses)[view] + np.einsum("nji,nj->ni", poses[view, :3, :3], rays) * v["depth"][:, None]
    track = v["track_id"]
    n = int(track.max()) + 1
    out = {
        "points_xyz": per_track_mean(xyz, track, n).astype(np.float32),
        "descriptors": encode(normalize(per_track_mean(dequantize(v["descriptors"]), track, n)), args.dtype),
        "intrinsics": v["intrinsics"].astype(np.float32),
        "image_size": v["image_size"].astype(np.int32),
    }
    if args.mode == "dual":
        ctx = dequantize(v["context"])
        out["context"] = encode(normalize(per_track_mean(ctx, track, n)), args.dtype)
        glob = np.stack([ctx[off[i]:off[i + 1]].mean(0) for i in range(len(poses))])
        out["db_global"] = normalize(glob).astype(np.float16)
        out["db_poses_wc"] = poses.astype(np.float32)
    map_dir = args.output / "maps" / args.scene
    map_dir.mkdir(parents=True, exist_ok=True)
    np.savez(map_dir / "map.npz", **out)


def in_frustum(points, pose, k, size):
    pc = points @ pose[:3, :3].T + pose[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[0, 0] * pc[:, 0] / z + k[0, 2]
        w = k[1, 1] * pc[:, 1] / z + k[1, 2]
    return (z > 0.1) & (z < 12.0) & (u >= 0) & (u < size[0]) & (w >= 0) & (w < size[1])


def pnp(obj, img, k, iters, reproj):
    if len(obj) < 6:
        return None, 0
    cv2.setRNGSeed(1234)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, k, None, iterationsCount=iters,
                                             reprojectionError=reproj, confidence=0.9999,
                                             flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None, 0
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = tvec[:, 0]
    return pose, int(len(inl))


def localize(args: argparse.Namespace) -> None:
    m = load_npz(args.map / "map.npz")
    q = load_npz(args.queries)
    k = q["intrinsics"].astype(np.float64)
    size = q["image_size"]
    pts = m["points_xyz"].astype(np.float64)
    g3 = normalize(m["descriptors"].astype(np.float32))
    dual = "context" in m
    if dual:
        f3 = normalize(m["context"].astype(np.float32))
        db_poses = m["db_poses_wc"].astype(np.float64)
        db_global = normalize(m["db_global"].astype(np.float32))
    names = [str(n) for n in q["query_names"]]
    off = q["kp_offsets"]
    kp_all = q["keypoints"].astype(np.float64)
    d_all = dequantize(q["descriptors"])
    c_all = dequantize(q["context"])
    poses = {}
    for i, name in enumerate(names):
        a, b = int(off[i]), int(off[i + 1])
        kp, desc, ctx = kp_all[a:b], d_all[a:b], c_all[a:b]
        pose = np.eye(4)
        if dual:
            g = normalize(ctx.mean(0)[None])[0]
            top = np.argsort(-(db_global @ g))[: args.retrieval_topk]
            pose = db_poses[top[0]]
            mask = np.zeros(len(pts), dtype=bool)
            for v in top:
                mask |= in_frustum(pts, db_poses[v], k, size)
            cand = np.where(mask)[0]
            if len(cand) >= 6:
                cs = ctx @ f3[cand].T
                score = desc @ g3[cand].T + args.alpha * cs
                score[cs < args.context_threshold] = -np.inf
                topk = min(args.prune_topk, score.shape[1])
                best = np.argpartition(-score, topk - 1, axis=1)[:, :topk]
                cols = np.unique(best[np.isfinite(np.take_along_axis(score, best, axis=1))])
                if len(cols) >= 6:
                    sub = score[:, cols]
                    r, c = linear_sum_assignment(np.where(np.isfinite(sub), -sub, 1e6))
                    ok = np.isfinite(sub[r, c])
                    est, _ = pnp(pts[cand[cols[c[ok]]]], kp[r[ok]], k, args.ransac_iters, args.reprojection_px)
                    if est is not None:
                        pose = est
        else:
            sim = desc @ g3.T
            nn12 = sim.argmax(1)
            nn21 = sim.argmax(0)
            mutual = nn21[nn12] == np.arange(len(desc))
            est, _ = pnp(pts[nn12[mutual]], kp[mutual], k, args.ransac_iters, args.reprojection_px)
            if est is not None:
                pose = est
        poses[name] = pose.tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"poses": poses}))


def submission(args: argparse.Namespace) -> None:
    maps = {d.name: f"maps/{d.name}" for d in sorted((args.output / "maps").iterdir()) if (d / "map.npz").exists()}
    cmd = ["python", "baseline/explicit_map.py", "localize"]
    payload = {"method": args.name, "localize_command": cmd, "maps": maps}
    (args.output / "submission.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--scene", required=True)
    p.add_argument("--data", type=Path, default=Path("data/scenes"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["dual", "descriptor"], default="dual")
    p.add_argument("--dtype", choices=["float32", "float16", "int8"], default="float32")
    p.set_defaults(func=build)
    p = sub.add_parser("localize")
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--context-threshold", type=float, default=0.6)
    p.add_argument("--retrieval-topk", type=int, default=2)
    p.add_argument("--prune-topk", type=int, default=8)
    p.add_argument("--ransac-iters", type=int, default=2000)
    p.add_argument("--reprojection-px", type=float, default=3.0)
    p.set_defaults(func=localize)
    p = sub.add_parser("submission")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.set_defaults(func=submission)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
