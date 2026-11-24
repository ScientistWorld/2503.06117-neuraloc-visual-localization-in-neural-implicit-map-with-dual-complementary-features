"""NeuraLoc: visual localization in a neural implicit map with dual complementary features.

Scaled reproduction of the paper's pipeline:
  * separate multi-resolution hash encodings for the geometry branch and the
    semantic branch (16 levels x 2 features, finest resolution 2 cm);
  * geometry branch: SDF decoder and appearance decoder (2-layer MLPs, 32 hidden);
  * semantic branch: descriptor decoder and contextual-feature decoder
    (2-layer MLPs, 128 hidden);
  * SDF bell-shaped rendering weights (Eq. 2) and volume rendering of colour,
    depth, descriptors and context features (Eqs. 3-4);
  * losses: RGB, depth, SDF, free space (weights 0.5, 1, 5000, 10), feature
    distillation (Eq. 9, weight 1) and descriptor similarity distribution
    alignment on keypoints sampled from one selected database frame
    (Eq. 10, weight 0.01, temperature-scaled);
  * localization: retrieve reference database views, take map points in their
    frustum, volume-render their descriptors / context features, build the
    dual-feature matching graph (Eq. 12) with context-similarity filtering,
    solve it with the Hungarian algorithm (Eq. 13), then RANSAC + PnP.

Commands:
  train       train the implicit map of one scene and export its map directory
  localize    localize a query file with one exported map (evaluator interface)
  submission  write submission.json describing the exported maps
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

SCENES = ["room_a", "room_b", "room_c", "office_large"]
PRIMES = (1, 2654435761, 805459861)


def dequantize(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float32) / 127.0
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


# ----------------------------------------------------------------------------
# Neural implicit map
# ----------------------------------------------------------------------------

class HashEncoding(nn.Module):
    """Multi-resolution hash encoding (Mueller et al. 2022)."""

    def __init__(self, levels: int, features: int, log2_size: int, base_res: int, finest_res: int):
        super().__init__()
        self.levels = levels
        self.features = features
        self.size = 2 ** log2_size
        growth = math.exp((math.log(finest_res) - math.log(base_res)) / max(levels - 1, 1))
        self.resolutions = [int(math.floor(base_res * growth ** l)) for l in range(levels)]
        self.tables = nn.Parameter(torch.empty(levels, self.size, features).uniform_(-1e-4, 1e-4))
        self.register_buffer(
            "offsets",
            torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=torch.long),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        outs = []
        for level, res in enumerate(self.resolutions):
            scaled = x * res
            base = torch.floor(scaled).long()
            frac = scaled - base.float()
            corners = (base[:, None, :] + self.offsets[None]).clamp(0, res)
            if (res + 1) ** 3 <= self.size:
                idx = corners[..., 0] + (res + 1) * (corners[..., 1] + (res + 1) * corners[..., 2])
            else:
                idx = (corners[..., 0] * PRIMES[0]) ^ (corners[..., 1] * PRIMES[1]) ^ (corners[..., 2] * PRIMES[2])
                idx = idx & (self.size - 1)
            vals = self.tables[level][idx]
            w = torch.where(self.offsets[None].bool(), frac[:, None, :], 1.0 - frac[:, None, :]).prod(dim=-1)
            outs.append((vals * w[..., None]).sum(dim=1))
        return torch.cat(outs, dim=-1)


def mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


class NeuraLocField(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        enc = dict(levels=cfg["levels"], features=cfg["features_per_level"], log2_size=cfg["log2_hashmap_size"],
                   base_res=cfg["base_resolution"], finest_res=cfg["finest_resolution"])
        self.geo_encoding = HashEncoding(**enc)
        self.sem_encoding = HashEncoding(**enc)
        enc_dim = cfg["levels"] * cfg["features_per_level"]
        self.sdf_decoder = mlp(enc_dim, 1, cfg["geo_hidden"])
        self.color_decoder = mlp(enc_dim, 3, cfg["geo_hidden"])
        self.descriptor_decoder = mlp(enc_dim, cfg["descriptor_dim"], cfg["sem_hidden"])
        self.context_decoder = mlp(enc_dim, cfg["context_dim"], cfg["sem_hidden"])

    def forward(self, x01: torch.Tensor):
        g = self.geo_encoding(x01)
        s = self.sem_encoding(x01)
        sdf = torch.tanh(self.sdf_decoder(g)[:, 0])
        color = torch.sigmoid(self.color_decoder(g))
        return sdf, color, self.descriptor_decoder(s), self.context_decoder(s)


def render(model: NeuraLocField, origins: torch.Tensor, dirs: torch.Tensor, t: torch.Tensor,
           lo: torch.Tensor, scale: float, bell: float) -> dict[str, torch.Tensor]:
    """SDF-weighted volume rendering along rays; t holds per-ray sample distances (R, S)."""
    pts = origins[:, None, :] + dirs[:, None, :] * t[..., None]
    x01 = (pts.reshape(-1, 3) - lo) / scale
    sdf, color, desc, ctx = model(x01)
    r, s = t.shape
    sdf = sdf.reshape(r, s)
    w = torch.sigmoid(sdf / bell) * torch.sigmoid(-sdf / bell)
    w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
    return {
        "sdf": sdf,
        "color": (w[..., None] * color.reshape(r, s, 3)).sum(1),
        "depth": (w * t).sum(1),
        "desc": (w[..., None] * desc.reshape(r, s, -1)).sum(1),
        "ctx": (w[..., None] * ctx.reshape(r, s, -1)).sum(1),
    }


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def camera_centres(poses_wc: np.ndarray) -> np.ndarray:
    r = poses_wc[:, :3, :3]
    t = poses_wc[:, :3, 3]
    return -np.einsum("nji,nj->ni", r, t)


def build_rays(views: dict[str, np.ndarray]):
    k_inv = np.linalg.inv(views["intrinsics"].astype(np.float64))
    poses = views["poses_wc"].astype(np.float64)
    offsets = views["obs_offsets"]
    view_of_obs = np.repeat(np.arange(len(poses)), np.diff(offsets))
    centres = camera_centres(poses)
    kp = views["keypoints"].astype(np.float64)
    homog = np.concatenate([kp, np.ones((len(kp), 1))], axis=1)
    dirs_c = homog @ k_inv.T  # camera z = 1
    r_wc = poses[view_of_obs, :3, :3]
    dirs_w = np.einsum("nji,nj->ni", r_wc, dirs_c)  # R^T d
    origins = centres[view_of_obs]
    depth = views["depth"].astype(np.float64)
    xyz = origins + dirs_w * depth[:, None]
    return origins, dirs_w, depth, xyz, view_of_obs


def track_points(xyz: np.ndarray, track_id: np.ndarray) -> np.ndarray:
    n = int(track_id.max()) + 1
    sums = np.zeros((n, 3))
    np.add.at(sums, track_id, xyz)
    counts = np.bincount(track_id, minlength=n)[:, None]
    return (sums / np.maximum(counts, 1)).astype(np.float32)


def database_globals(views: dict[str, np.ndarray]) -> np.ndarray:
    ctx = dequantize(views["context"])
    offsets = views["obs_offsets"]
    out = np.stack([ctx[offsets[v]:offsets[v + 1]].mean(0) for v in range(len(offsets) - 1)])
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    views = load_npz(args.data / args.scene / "train_views.npz")
    origins, dirs, depth, xyz, view_of_obs = build_rays(views)
    points = track_points(xyz, views["track_id"])
    lo = points.min(0) - 0.15
    scale = float((points.max(0) + 0.15 - lo).max())
    cfg = {
        "levels": 16, "features_per_level": 2, "log2_hashmap_size": args.log2_hashmap_size,
        "base_resolution": 16, "finest_resolution": int(math.ceil(scale / args.finest_cell_m)),
        "geo_hidden": 32, "sem_hidden": 128,
        "descriptor_dim": int(views["descriptors"].shape[1]), "context_dim": int(views["context"].shape[1]),
        "truncation": args.truncation, "bell": args.bell, "render_samples": args.near_samples,
    }
    model = NeuraLocField(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.lr_final_ratio ** (1.0 / max(args.steps, 1)))

    t_o = torch.tensor(origins, dtype=torch.float32, device=device)
    t_d = torch.tensor(dirs, dtype=torch.float32, device=device)
    t_depth = torch.tensor(depth, dtype=torch.float32, device=device)
    t_desc = torch.tensor(dequantize(views["descriptors"]), device=device)
    t_ctx = torch.tensor(dequantize(views["context"]), device=device)
    t_col = torch.tensor(views["colors"].astype(np.float32) / 255.0, device=device)
    t_lo = torch.tensor(lo, dtype=torch.float32, device=device)
    offsets = views["obs_offsets"]
    n_obs = len(depth)
    n_views = len(offsets) - 1
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    tr = args.truncation
    near = torch.linspace(-2 * tr, 2 * tr, args.near_samples, device=device)
    spacing = 4 * tr / max(args.near_samples - 1, 1)
    log = []
    for step in range(args.steps):
        rand_idx = torch.randint(0, n_obs, (args.batch_rays,), generator=gen)
        v = int(torch.randint(0, n_views, (1,), generator=gen))
        lo_v, hi_v = int(offsets[v]), int(offsets[v + 1])
        perm = torch.randperm(hi_v - lo_v, generator=gen)[: args.kl_keypoints] + lo_v
        idx = torch.cat([rand_idx, perm]).to(device)
        n_kl = len(perm)
        d = t_depth[idx]
        r = len(idx)
        jit = (torch.rand((r, args.near_samples), generator=gen) - 0.5).to(device) * spacing
        t_near = d[:, None] + near[None] + jit
        far_hi = (d - 2 * tr).clamp(min=0.25)
        u = (torch.arange(args.free_samples, device=device)[None] +
             torch.rand((r, args.free_samples), generator=gen).to(device)) / args.free_samples
        t_free = 0.2 + (far_hi[:, None] - 0.2) * u
        t = torch.cat([t_free, t_near], dim=1).clamp(min=0.05)
        out = render(model, t_o[idx], t_d[idx], t, t_lo, scale, args.bell)

        g3 = F.normalize(out["desc"], dim=-1)
        f3 = F.normalize(out["ctx"], dim=-1)
        dis = (1 - (g3 * t_desc[idx]).sum(-1)).mean() + (1 - (f3 * t_ctx[idx]).sum(-1)).mean()
        l_c = ((out["color"] - t_col[idx]) ** 2).sum(-1).mean()
        l_d = ((out["depth"] - d) ** 2).mean()
        resid = t - d[:, None]
        in_tr = resid.abs() < tr
        free = resid < -tr
        sdf_err = (t + out["sdf"] * tr - d[:, None]) ** 2
        l_sdf = ((sdf_err * in_tr).sum(1) / in_tr.sum(1).clamp(min=1)).mean()
        l_fs = ((((out["sdf"] - 1.0) ** 2) * free).sum(1) / free.sum(1).clamp(min=1)).mean()
        g2 = t_desc[idx[-n_kl:]]
        sim2 = g2 @ g2.T / args.kl_temperature
        sim3 = g3[-n_kl:] @ g2.T / args.kl_temperature
        l_kl = F.kl_div(F.log_softmax(sim3, dim=-1), F.softmax(sim2, dim=-1), reduction="batchmean")
        loss = (args.w_color * l_c + args.w_depth * l_d + args.w_sdf * l_sdf + args.w_fs * l_fs
                + args.w_dis * dis + args.w_kl * l_kl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step == 0 or (step + 1) % 250 == 0:
            entry = {"step": step + 1, "loss": float(loss), "distill": float(dis), "kl": float(l_kl),
                     "color": float(l_c), "depth": float(l_d), "sdf": float(l_sdf), "free_space": float(l_fs)}
            log.append(entry)
            if (step + 1) % 2500 == 0 or step == 0:
                print(f"[train {args.scene}] " + json.dumps(entry), flush=True)

    map_dir = args.output / "maps" / args.scene
    map_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}
    torch.save({"config": cfg, "lo": lo.tolist(), "scale": scale, "state": state}, map_dir / "field.pt")
    np.savez(
        map_dir / "database.npz",
        points_xyz=points.astype(np.float32),
        db_poses_wc=views["poses_wc"].astype(np.float32),
        db_global=database_globals(views).astype(np.float16),
        intrinsics=views["intrinsics"].astype(np.float32),
        image_size=views["image_size"].astype(np.int32),
    )
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{args.scene}_train_log.json").write_text(json.dumps(log, indent=1))
    run_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}
    (logs / f"{args.scene}_run_args.json").write_text(json.dumps(run_args, indent=2))


# ----------------------------------------------------------------------------
# Localization (evaluator interface: --map DIR --queries FILE --output FILE)
# ----------------------------------------------------------------------------

def load_map(map_dir: Path, device: torch.device):
    ckpt = torch.load(map_dir / "field.pt", map_location="cpu", weights_only=False)
    model = NeuraLocField(ckpt["config"])
    model.load_state_dict({k: v.float() for k, v in ckpt["state"].items()})
    model.to(device).eval()
    db = load_npz(map_dir / "database.npz")
    return model, ckpt, db


def in_frustum(points: np.ndarray, pose: np.ndarray, k: np.ndarray, size: np.ndarray) -> np.ndarray:
    pc = points @ pose[:3, :3].T + pose[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[0, 0] * pc[:, 0] / z + k[0, 2]
        v = k[1, 1] * pc[:, 1] / z + k[1, 2]
    return (z > 0.1) & (z < 12.0) & (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])


@torch.no_grad()
def render_point_features(model, ckpt, centres: np.ndarray, pts: np.ndarray, device, chunk: int = 4096):
    """Volume-render descriptor/context features of 3D points along rays from reference cameras."""
    cfg = ckpt["config"]
    tr = cfg["truncation"]
    offs = torch.linspace(-2 * tr, 2 * tr, cfg["render_samples"], device=device)
    lo = torch.tensor(ckpt["lo"], dtype=torch.float32, device=device)
    descs, ctxs = [], []
    for s in range(0, len(pts), chunk):
        o = torch.tensor(centres[s:s + chunk], dtype=torch.float32, device=device)
        p = torch.tensor(pts[s:s + chunk], dtype=torch.float32, device=device)
        ray = p - o
        dist = ray.norm(dim=1, keepdim=True).clamp(min=1e-6)
        t = (dist + offs[None]).clamp(min=0.05)
        out = render(model, o, ray / dist, t, lo, ckpt["scale"], cfg["bell"])
        descs.append(F.normalize(out["desc"], dim=-1).cpu().numpy())
        ctxs.append(F.normalize(out["ctx"], dim=-1).cpu().numpy())
    return np.concatenate(descs), np.concatenate(ctxs)


def localize(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    model, ckpt, db = load_map(args.map, device)
    q = load_npz(args.queries)
    k = q["intrinsics"].astype(np.float64)
    size = q["image_size"]
    points = db["points_xyz"].astype(np.float64)
    db_poses = db["db_poses_wc"].astype(np.float64)
    db_centres = camera_centres(db_poses)
    db_global = db["db_global"].astype(np.float32)
    db_global /= np.linalg.norm(db_global, axis=1, keepdims=True) + 1e-12
    names = [str(n) for n in q["query_names"]]
    offsets = q["kp_offsets"]
    all_kp = q["keypoints"].astype(np.float64)
    all_desc = dequantize(q["descriptors"])
    all_ctx = dequantize(q["context"])
    poses, info = {}, {}
    for i, name in enumerate(names):
        a, b = int(offsets[i]), int(offsets[i + 1])
        kp, desc, ctx = all_kp[a:b], all_desc[a:b], all_ctx[a:b]
        g = ctx.mean(0)
        g /= np.linalg.norm(g) + 1e-12
        top = np.argsort(-(db_global @ g))[: args.retrieval_topk]
        fallback = db_poses[top[0]]
        assigned = np.full(len(points), -1, dtype=np.int64)
        for v in top:
            m = in_frustum(points, db_poses[v], k, size) & (assigned < 0)
            assigned[m] = v
        cand = np.where(assigned >= 0)[0]
        pose, n_matches, n_inliers = fallback, 0, 0
        if len(cand) >= 6 and len(kp) >= 6:
            g3, f3 = render_point_features(model, ckpt, db_centres[assigned[cand]], points[cand], device)
            ctx_sim = ctx @ f3.T
            score = desc @ g3.T + args.alpha * ctx_sim
            score[ctx_sim < args.context_threshold] = -np.inf
            topk = min(args.prune_topk, score.shape[1])
            best = np.argpartition(-score, topk - 1, axis=1)[:, :topk]
            keep_cols = np.unique(best[np.isfinite(np.take_along_axis(score, best, axis=1))])
            if len(keep_cols) >= 6:
                sub = score[:, keep_cols]
                cost = np.where(np.isfinite(sub), -sub, 1e6)
                rows, cols = linear_sum_assignment(cost)
                ok = np.isfinite(sub[rows, cols])
                rows, cols = rows[ok], cols[ok]
                n_matches = int(len(rows))
                if n_matches >= 6:
                    obj = points[cand[keep_cols[cols]]]
                    img = kp[rows]
                    cv2.setRNGSeed(1234)
                    found, rvec, tvec, inl = cv2.solvePnPRansac(
                        obj, img, k, None, iterationsCount=args.ransac_iters,
                        reprojectionError=args.reprojection_px, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
                    if found and inl is not None and len(inl) >= 6:
                        n_inliers = int(len(inl))
                        if args.refine_lm:
                            inl = inl[:, 0]
                            rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], k, None, rvec, tvec)
                        pose = np.eye(4)
                        pose[:3, :3] = cv2.Rodrigues(rvec)[0]
                        pose[:3, 3] = tvec[:, 0]
        poses[name] = pose.tolist()
        info[name] = {"candidates": int(len(cand)), "matches": n_matches, "inliers": n_inliers}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"poses": poses, "info": info}))


def write_submission(args: argparse.Namespace) -> None:
    maps = {d.name: f"maps/{d.name}" for d in sorted((args.output / "maps").iterdir()) if (d / "field.pt").exists()}
    command = ["python", "method/neuraloc.py", "localize"] + args.localize_args.split()
    payload = {"method": "neuraloc", "localize_command": command, "maps": maps}
    (args.output / "submission.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--scene", required=True)
    p.add_argument("--data", type=Path, default=Path("data/scenes"))
    p.add_argument("--output", type=Path, default=Path("checkpoints/neuraloc"))
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-rays", type=int, default=768)
    p.add_argument("--kl-keypoints", type=int, default=256)
    p.add_argument("--near-samples", type=int, default=11)
    p.add_argument("--free-samples", type=int, default=6)
    p.add_argument("--truncation", type=float, default=0.05)
    p.add_argument("--bell", type=float, default=0.1)
    p.add_argument("--log2-hashmap-size", type=int, default=12)
    p.add_argument("--finest-cell-m", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-final-ratio", type=float, default=0.1)
    p.add_argument("--w-color", type=float, default=0.5)
    p.add_argument("--w-depth", type=float, default=1.0)
    p.add_argument("--w-sdf", type=float, default=5000.0)
    p.add_argument("--w-fs", type=float, default=10.0)
    p.add_argument("--w-dis", type=float, default=1.0)
    p.add_argument("--w-kl", type=float, default=0.01)
    p.add_argument("--kl-temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.set_defaults(func=train)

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
    p.add_argument("--refine-lm", action="store_true")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=localize)

    p = sub.add_parser("submission")
    p.add_argument("--output", type=Path, default=Path("checkpoints/neuraloc"))
    p.add_argument("--localize-args", default="", help="extra localize flags, space separated")
    p.set_defaults(func=write_submission)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
