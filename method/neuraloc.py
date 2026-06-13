"""Scaled NeuraLoc implementation.

This implements the paper's core computation: separate multi-resolution hash
encodings for geometry and semantic features, semantic descriptor/context
decoders, descriptor distillation, similarity-distribution alignment, graph
matching with dual complementary features, and PnP pose estimation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class HashEncoding(nn.Module):
    def __init__(self, levels: int = 16, features_per_level: int = 2, log2_hash_size: int = 16):
        super().__init__()
        self.levels = levels
        self.features_per_level = features_per_level
        self.hash_size = 2**log2_hash_size
        if levels == 1:
            self.resolutions = [8]
        else:
            self.resolutions = [int(round(8 * (76 / 8) ** (i / (levels - 1)))) for i in range(levels)]
        self.tables = nn.Parameter(torch.empty(levels, self.hash_size, features_per_level))
        nn.init.uniform_(self.tables, -1e-4, 1e-4)
        self.register_buffer("primes", torch.tensor([1, 2654435761, 805459861], dtype=torch.long))

    def _hash(self, idx: torch.Tensor) -> torch.Tensor:
        x = idx.long()
        return torch.remainder((x * self.primes).sum(dim=-1), self.hash_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        outputs = []
        offsets = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            device=x.device,
        )
        for level, resolution in enumerate(self.resolutions):
            scaled = x * (resolution - 1)
            base = torch.floor(scaled).long()
            frac = scaled - base.float()
            corner_idx = base[:, None, :] + offsets[None, :, :]
            corner_idx = corner_idx.clamp(0, resolution - 1)
            h = self._hash(corner_idx)
            vals = self.tables[level, h]
            wx = torch.where(offsets[:, 0] == 1, frac[:, None, 0], 1.0 - frac[:, None, 0])
            wy = torch.where(offsets[:, 1] == 1, frac[:, None, 1], 1.0 - frac[:, None, 1])
            wz = torch.where(offsets[:, 2] == 1, frac[:, None, 2], 1.0 - frac[:, None, 2])
            outputs.append((vals * (wx * wy * wz).unsqueeze(-1)).sum(dim=1))
        return torch.cat(outputs, dim=-1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuraLocField(nn.Module):
    def __init__(self, descriptor_dim: int, context_dim: int):
        super().__init__()
        self.geo_encoding = HashEncoding()
        self.sem_encoding = HashEncoding()
        enc_dim = self.sem_encoding.levels * self.sem_encoding.features_per_level
        self.geo_decoder = MLP(enc_dim, 5, 32)
        self.descriptor_decoder = MLP(enc_dim, descriptor_dim, 128)
        self.context_decoder = MLP(enc_dim, context_dim, 128)

    def semantic(self, xyz01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.sem_encoding(xyz01)
        desc = F.normalize(self.descriptor_decoder(feat), dim=-1)
        ctx = F.normalize(self.context_decoder(feat), dim=-1)
        return desc, ctx

    def geometry(self, xyz01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.geo_decoder(self.geo_encoding(xyz01))
        color = torch.sigmoid(out[:, :3])
        sdf = torch.tanh(out[:, 3:4])
        return color, sdf


def load_scene(path: Path) -> dict:
    return json.loads((path / "scene.json").read_text())


def bounds_for(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = points.min(axis=0) - 0.1
    hi = points.max(axis=0) + 0.1
    return lo.astype(np.float32), hi.astype(np.float32)


def normalize_points(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return ((points - lo) / (hi - lo)).astype(np.float32)


def build_observations(scene: dict) -> dict[str, np.ndarray]:
    points = np.asarray(scene["points"], dtype=np.float32)
    colors = np.asarray(scene["colors"], dtype=np.float32)
    k = np.asarray(scene["intrinsics"], dtype=np.float32)
    inv_k = np.linalg.inv(k).astype(np.float32)
    rays_o = []
    rays_d = []
    depths = []
    desc = []
    ctx = []
    obs_color = []
    for frame in [f for f in scene["frames"] if f["split"] == "train"]:
        pose_wc = np.asarray(frame["pose_wc"], dtype=np.float32)
        r_wc = pose_wc[:3, :3]
        t_wc = pose_wc[:3, 3]
        keypoints = np.asarray(frame["keypoints"], dtype=np.float32)
        point_ids = np.asarray(frame["point_ids"], dtype=np.int64)
        homog = np.concatenate([keypoints, np.ones((len(keypoints), 1), dtype=np.float32)], axis=1)
        dirs_c = (inv_k @ homog.T).T
        origins_w = np.repeat((-r_wc.T @ t_wc)[None, :], len(keypoints), axis=0)
        dirs_w = (r_wc.T @ dirs_c.T).T
        rays_o.append(origins_w)
        rays_d.append(dirs_w)
        depths.append(np.asarray(frame["depth"], dtype=np.float32))
        desc.append(np.asarray(frame["descriptors"], dtype=np.float32))
        ctx.append(np.asarray(frame["context"], dtype=np.float32))
        obs_color.append(colors[point_ids])
    return {
        "rays_o": np.concatenate(rays_o, axis=0).astype(np.float32),
        "rays_d": np.concatenate(rays_d, axis=0).astype(np.float32),
        "depths": np.concatenate(depths, axis=0).astype(np.float32),
        "descriptors": np.concatenate(desc, axis=0).astype(np.float32),
        "context": np.concatenate(ctx, axis=0).astype(np.float32),
        "colors": np.concatenate(obs_color, axis=0).astype(np.float32),
    }


def render_rays(
    model: NeuraLocField,
    origins: torch.Tensor,
    directions: torch.Tensor,
    depths: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    offsets: torch.Tensor,
    truncation: float,
    bell_temperature: float,
) -> dict[str, torch.Tensor]:
    sample_depths = torch.clamp(depths[:, None] + offsets[None, :], min=0.05)
    points_w = origins[:, None, :] + directions[:, None, :] * sample_depths[:, :, None]
    flat_world = points_w.reshape(-1, 3)
    flat_xyz01 = ((flat_world - lo) / (hi - lo)).clamp(0.0, 1.0)
    color, sdf = model.geometry(flat_xyz01)
    desc, ctx = model.semantic(flat_xyz01)
    color = color.reshape(origins.shape[0], offsets.numel(), -1)
    sdf = sdf.reshape(origins.shape[0], offsets.numel())
    desc = desc.reshape(origins.shape[0], offsets.numel(), -1)
    ctx = ctx.reshape(origins.shape[0], offsets.numel(), -1)
    weights = torch.sigmoid(sdf / bell_temperature) * torch.sigmoid(-sdf / bell_temperature)
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
    return {
        "color": (weights[..., None] * color).sum(dim=1),
        "depth": (weights * sample_depths).sum(dim=1),
        "desc": F.normalize((weights[..., None] * desc).sum(dim=1), dim=-1),
        "ctx": F.normalize((weights[..., None] * ctx).sum(dim=1), dim=-1),
        "sdf": sdf,
        "sample_depths": sample_depths,
        "surface_mask": (torch.abs(sample_depths - depths[:, None]) <= truncation),
        "free_mask": (torch.abs(sample_depths - depths[:, None]) > truncation),
    }


def train(args: argparse.Namespace) -> None:
    scene = load_scene(args.data)
    points = np.asarray(scene["points"], dtype=np.float32)
    observations = build_observations(scene)
    lo, hi = bounds_for(points)
    rays_o = torch.tensor(observations["rays_o"], device=args.device)
    rays_d = torch.tensor(observations["rays_d"], device=args.device)
    depths = torch.tensor(observations["depths"], device=args.device)
    desc = torch.tensor(observations["descriptors"], device=args.device)
    ctx = torch.tensor(observations["context"], device=args.device)
    colors_t = torch.tensor(observations["colors"], device=args.device)
    lo_t = torch.tensor(lo, device=args.device)
    hi_t = torch.tensor(hi, device=args.device)
    offsets = torch.linspace(-2.0 * args.truncation, 2.0 * args.truncation, args.samples_per_ray, device=args.device)

    model = NeuraLocField(desc.shape[1], ctx.shape[1]).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    losses = []
    for step in range(args.steps):
        idx = torch.randint(0, rays_o.shape[0], (args.batch_size,), generator=gen, device=args.device)
        rendered = render_rays(
            model,
            rays_o[idx],
            rays_d[idx],
            depths[idx],
            lo_t,
            hi_t,
            offsets,
            args.truncation,
            args.bell_temperature,
        )
        dis = (1.0 - (rendered["desc"] * desc[idx]).sum(dim=-1)).mean() + (1.0 - (rendered["ctx"] * ctx[idx]).sum(dim=-1)).mean()
        color_loss = F.mse_loss(rendered["color"], colors_t[idx])
        depth_loss = F.mse_loss(rendered["depth"], depths[idx])
        sdf_residual = rendered["sample_depths"] + rendered["sdf"] * args.truncation - depths[idx, None]
        sdf_loss = (sdf_residual[rendered["surface_mask"]] ** 2).mean()
        fs_loss = ((rendered["sdf"][rendered["free_mask"]] - 1.0) ** 2).mean()

        sim_2d = desc[idx] @ desc[idx].T / args.temperature
        sim_3d = rendered["desc"] @ desc[idx].T / args.temperature
        kl = F.kl_div(F.log_softmax(sim_3d, dim=-1), F.softmax(sim_2d, dim=-1), reduction="batchmean")
        loss = dis + args.kl_weight * kl + args.color_weight * color_loss + args.depth_weight * depth_loss + args.sdf_weight * sdf_loss + args.free_space_weight * fs_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0 or step == 0:
            losses.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach().cpu()),
                    "distill": float(dis.detach().cpu()),
                    "kl": float(kl.detach().cpu()),
                    "color": float(color_loss.detach().cpu()),
                    "depth": float(depth_loss.detach().cpu()),
                    "sdf": float(sdf_loss.detach().cpu()),
                    "free_space": float(fs_loss.detach().cpu()),
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
            "descriptor_dim": int(desc.shape[1]),
            "context_dim": int(ctx.shape[1]),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
        args.output / "neuraloc_field.pt",
    )
    (args.output / "run_args.json").write_text(
        json.dumps(
            {
                "steps": args.steps,
                "batch_size": args.batch_size,
                "samples_per_ray": args.samples_per_ray,
                "kl_weight": args.kl_weight,
                "truncation": args.truncation,
            },
            indent=2,
        )
    )
    (args.output / "train_log.json").write_text(json.dumps(losses, indent=2))


def predict_features(model: NeuraLocField, points: np.ndarray, lo: np.ndarray, hi: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        xyz = torch.tensor(normalize_points(points, lo, hi), device=device)
        desc, ctx = model.semantic(xyz)
    return desc.cpu().numpy(), ctx.cpu().numpy()


def pose_errors(pose_est: np.ndarray, pose_gt: np.ndarray) -> tuple[float, float]:
    r_est = pose_est[:3, :3]
    t_est = pose_est[:3, 3]
    r_gt = pose_gt[:3, :3]
    t_gt = pose_gt[:3, 3]
    rot = r_est @ r_gt.T
    val = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(val)))
    trans_cm = float(np.linalg.norm(t_est - t_gt) * 100.0)
    return trans_cm, rot_deg


def localize(args: argparse.Namespace) -> None:
    scene = load_scene(args.data)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = NeuraLocField(ckpt["descriptor_dim"], ckpt["context_dim"]).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    points = np.asarray(scene["points"], dtype=np.float32)
    lo = np.asarray(ckpt["bounds"]["lo"], dtype=np.float32)
    hi = np.asarray(ckpt["bounds"]["hi"], dtype=np.float32)
    map_desc, map_ctx = predict_features(model, points, lo, hi, args.device)
    k = np.asarray(scene["intrinsics"], dtype=np.float32)

    predictions = []
    for frame in [f for f in scene["frames"] if f["split"] == "test"]:
        q_desc = np.asarray(frame["descriptors"], dtype=np.float32)
        q_ctx = np.asarray(frame["context"], dtype=np.float32)
        keypoints = np.asarray(frame["keypoints"], dtype=np.float32)
        desc_score = q_desc @ map_desc.T
        ctx_score = q_ctx @ map_ctx.T
        score = desc_score + args.alpha * ctx_score
        score[ctx_score < args.context_threshold] = -1e6
        rows, cols = linear_sum_assignment(-score)
        valid = score[rows, cols] > -1e5
        rows, cols = rows[valid], cols[valid]
        gt_ids = np.asarray(frame["point_ids"], dtype=np.int64)
        match_accuracy = float(np.mean(cols == gt_ids[rows])) if len(rows) else 0.0
        if len(rows) < 6:
            success = False
            pose_est = np.eye(4, dtype=np.float32)
            inliers = 0
        else:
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
            success = bool(ok)
            pose_est = np.eye(4, dtype=np.float32)
            if ok:
                rmat, _ = cv2.Rodrigues(rvec)
                pose_est[:3, :3] = rmat.astype(np.float32)
                pose_est[:3, 3] = tvec[:, 0].astype(np.float32)
            inliers = 0 if inlier_idx is None else int(len(inlier_idx))
        gt = np.asarray(frame["pose_wc"], dtype=np.float32)
        trans_cm, rot_deg = pose_errors(pose_est, gt)
        predictions.append(
            {
                "frame": frame["name"],
                "success": success,
                "translation_error_cm": trans_cm,
                "rotation_error_deg": rot_deg,
                "matches": int(len(rows)),
                "inliers": inliers,
                "match_accuracy": match_accuracy,
                "estimated_pose_wc": pose_est.tolist(),
                "gt_pose_wc": gt.tolist(),
            }
        )

    args.output.mkdir(parents=True, exist_ok=True)
    storage_mb = args.checkpoint.stat().st_size / (1024 * 1024)
    explicit_mb = (points.nbytes + np.asarray(scene["map_descriptors"], dtype=np.float32).nbytes + np.asarray(scene["map_context"], dtype=np.float32).nbytes) / (1024 * 1024)
    (args.output / "predictions.json").write_text(
        json.dumps(
            {
                "experiment": "synthetic_room0_localization",
                "method": "neuraloc_full",
                "predictions": predictions,
                "artifacts": {"model_storage_mb": storage_mb, "explicit_map_storage_mb": explicit_mb},
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--data", type=Path, default=Path("data/scenes/synthetic_room0"))
    p_train.add_argument("--output", type=Path, default=Path("checkpoints/neuraloc_synthetic"))
    p_train.add_argument("--steps", type=int, default=1500)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=2e-3)
    p_train.add_argument("--kl-weight", type=float, default=0.01)
    p_train.add_argument("--temperature", type=float, default=0.1)
    p_train.add_argument("--samples-per-ray", type=int, default=9)
    p_train.add_argument("--truncation", type=float, default=0.08)
    p_train.add_argument("--bell-temperature", type=float, default=0.1)
    p_train.add_argument("--color-weight", type=float, default=0.5)
    p_train.add_argument("--depth-weight", type=float, default=1.0)
    p_train.add_argument("--sdf-weight", type=float, default=5.0)
    p_train.add_argument("--free-space-weight", type=float, default=0.1)
    p_train.add_argument("--seed", type=int, default=5)
    p_train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_train.set_defaults(func=train)

    p_loc = sub.add_parser("localize")
    p_loc.add_argument("--data", type=Path, default=Path("data/scenes/synthetic_room0"))
    p_loc.add_argument("--checkpoint", type=Path, default=Path("checkpoints/neuraloc_synthetic/neuraloc_field.pt"))
    p_loc.add_argument("--output", type=Path, default=Path("checkpoints/neuraloc_synthetic"))
    p_loc.add_argument("--alpha", type=float, default=5.0)
    p_loc.add_argument("--context-threshold", type=float, default=0.70)
    p_loc.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_loc.set_defaults(func=localize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
