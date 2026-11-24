"""Private scene builder for the indoor visual-localization benchmark.

This module lives on the hidden-test side on purpose. It defines the procedural
indoor scenes (geometry, per-surface semantic segments, repeated textures,
smooth contextual fields, view-dependent descriptor changes) and the seeds that
generate them. Only the *observations* it writes (posed RGB-D training views and
public validation queries) are published under ``data/scenes``. The scene
seeds, the ideal per-point features, and the hidden test-query generator never
leave ``eval/test``.

Usage (one-time data build, run inside the container):

    python eval/test/scene_builder.py --write-public data/scenes

At test time ``eval/test/evaluate.py`` rebuilds the scenes in memory and draws
hidden query views with a private seed; ground-truth poses exist only in the
evaluator's memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DESC_DIM = 32
CTX_DIM = 32
IMAGE_W, IMAGE_H = 640, 480
INTRINSICS = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float64)
QUANT = 127.0
N_CLASSES = 8  # floor, ceiling, wall, 4 furniture types, cabinet

# kind="room": Replica-like single rooms (the paper's main regime).
# kind="large": a larger office with a row of identical cabinets, sparser
# mapping views, larger query viewpoint changes and more spurious detections
# (the paper's stated limitation: large / repetitive scenes).
ROOM = dict(kind="room", n_repeat=0, n_points=40000, n_train=160, n_val=30, n_test=40, train_kmax=600,
            query_kmax=350, query_offset=0.25, outlier_frac=0.15, ctx_amp=0.9, shared_walls=False)
LARGE = dict(kind="large", size=(12.0, 8.0, 3.0), n_boxes=8, n_repeat=10, n_points=80000, n_val=40, n_test=60,
             train_kmax=600, query_kmax=350)
SCENE_SPECS: dict[str, dict] = {
    "room_a": dict(ROOM, seed=81301, qid=0, size=(6.0, 5.0, 2.8), n_boxes=7),
    "room_b": dict(ROOM, seed=81302, qid=1, size=(7.0, 4.6, 2.7), n_boxes=8),
    "room_c": dict(ROOM, seed=81303, qid=2, size=(5.4, 5.4, 3.0), n_boxes=6),
    "office_large": dict(LARGE, seed=81304, qid=3, n_train=150, query_offset=0.5, outlier_frac=0.30,
                         ctx_amp=0.65, shared_walls=False),
    "office_large_b": dict(LARGE, seed=81304, qid=4, n_train=130, query_offset=0.55, outlier_frac=0.30,
                           ctx_amp=0.5, shared_walls=True),
    "office_large_c": dict(LARGE, seed=81304, qid=5, n_train=110, query_offset=0.6, outlier_frac=0.35,
                           ctx_amp=0.35, shared_walls=True),
}
SCENE_ORDER = ["room_a", "room_b", "room_c", "office_large", "office_large_b", "office_large_c"]

TRAIN_VIEW_SEED_OFFSET = 17
VAL_QUERY_SEED = 0x0A11DA7A
# Private: hidden test queries. Never written to disk by this module.
TEST_QUERY_SEED = 0x7E5751DE

KEYPOINT_NOISE_PX = 0.8
DEPTH_NOISE_REL = 0.0015
DESC_VIEW_GAIN = 0.12
DESC_NOISE = 0.035
CTX_NOISE = 0.03
MIN_DEPTH = 0.3
MAX_DEPTH = 9.0
WALL_MARGIN = 1.25
TEXTURE_PERIOD_M = 1.0


def _normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


@dataclass
class FourierField:
    B: np.ndarray
    phase: np.ndarray
    W: np.ndarray

    @staticmethod
    def make(rng: np.random.Generator, n_freq: int, lengthscale: float, out_dim: int) -> "FourierField":
        B = rng.normal(0.0, 1.0 / lengthscale, size=(3, n_freq))
        phase = rng.uniform(0.0, 2.0 * math.pi, size=n_freq)
        W = rng.normal(0.0, 1.0, size=(2 * n_freq, out_dim)) / math.sqrt(n_freq)
        return FourierField(B, phase, W)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        arg = p @ self.B + self.phase
        return np.concatenate([np.sin(arg), np.cos(arg)], axis=1) @ self.W


@dataclass
class Scene:
    name: str
    kind: str
    size: tuple
    points: np.ndarray
    normals: np.ndarray
    boxes_min: np.ndarray
    boxes_max: np.ndarray
    desc: np.ndarray
    ctx: np.ndarray
    color: np.ndarray
    tex: np.ndarray
    view_mats: np.ndarray
    prototypes: np.ndarray
    class_emb: np.ndarray
    spec: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (self.points, self.desc, self.ctx):
            h.update(np.ascontiguousarray(arr.astype(np.float32)).tobytes())
        return h.hexdigest()[:32]


def _place_boxes(rng: np.random.Generator, size: tuple, n_boxes: int, n_repeat: int):
    W, D, H = size
    boxes = []  # (min, max, class_id, instance_group, local_frame_flag)

    def overlaps(bmin, bmax):
        for (omin, omax, *_rest) in boxes:
            if (bmin[0] < omax[0] + 0.1 and bmax[0] > omin[0] - 0.1 and
                    bmin[1] < omax[1] + 0.1 and bmax[1] > omin[1] - 0.1):
                return True
        return False

    if n_repeat > 0:
        # Identical cabinets in two rows along the long walls (y=0 and y=D).
        cw, cd, ch = 0.9, 0.5, 1.2
        per_row = n_repeat // 2
        span = W - 2.0
        for row in range(2):
            for k in range(per_row):
                x0 = 1.0 + (k + 0.5) * span / per_row - cw / 2
                if row == 0:
                    bmin = np.array([x0, 0.02, 0.0])
                else:
                    bmin = np.array([x0, D - 0.02 - cd, 0.0])
                bmax = bmin + np.array([cw, cd, ch])
                boxes.append((bmin, bmax, 7, "cabinet", True))
    tries = 0
    while sum(1 for b in boxes if b[3] != "cabinet") < n_boxes and tries < 2000:
        tries += 1
        side = int(rng.integers(0, 4))
        w = rng.uniform(0.6, 1.6)
        d = rng.uniform(0.4, 0.9)
        h = rng.uniform(0.5, 1.9)
        if side in (0, 1):  # along x walls (x=0 or x=W), extends in y
            y0 = rng.uniform(0.3, D - 0.3 - w)
            x0 = 0.02 if side == 0 else W - 0.02 - d
            bmin = np.array([x0, y0, 0.0])
            bmax = np.array([x0 + d, y0 + w, h])
        else:
            if n_repeat > 0:
                continue  # long walls are reserved for the cabinet rows
            x0 = rng.uniform(0.3, W - 0.3 - w)
            y0 = 0.02 if side == 2 else D - 0.02 - d
            bmin = np.array([x0, y0, 0.0])
            bmax = np.array([x0 + w, y0 + d, h])
        if overlaps(bmin, bmax):
            continue
        boxes.append((bmin, bmax, int(rng.integers(3, 7)), f"box{len(boxes)}", False))
    return boxes


def _segments(rng: np.random.Generator, spec: dict, boxes):
    """Rectangular surface segments: origin, u, v, normal, class, instance, tex, local-frame origin."""
    W, D, H = spec["size"]
    segs = []
    inst_names: dict[str, int] = {}

    def inst(name: str) -> int:
        if name not in inst_names:
            inst_names[name] = len(inst_names)
        return inst_names[name]

    wall_tex = [0, 1, 2, 3]
    floor_tex = [4, 5]
    ceil_tex = [6]
    furn_tex = [7, 8, 9]

    def add(o, u, v, n, cls, inst_name, tex, local=None):
        segs.append(dict(o=np.asarray(o, float), u=np.asarray(u, float), v=np.asarray(v, float),
                         n=np.asarray(n, float), cls=cls, inst=inst(inst_name), tex=tex, local=local))

    nx, ny = int(math.ceil(W / 2.0)), int(math.ceil(D / 2.0))
    for i in range(nx):
        for j in range(ny):
            add([i * W / nx, j * D / ny, 0.0], [W / nx, 0, 0], [0, D / ny, 0], [0, 0, 1], 0, "floor",
                int(rng.choice(floor_tex)))
    cx, cy = int(math.ceil(W / 3.0)), int(math.ceil(D / 3.0))
    for i in range(cx):
        for j in range(cy):
            add([i * W / cx, j * D / cy, H], [W / cx, 0, 0], [0, D / cy, 0], [0, 0, -1], 1, "ceiling",
                int(rng.choice(ceil_tex)))
    # walls split into ~1.5 m panels
    for wall, (o, along, length, normal) in enumerate([
        ([0, 0, 0], [0, 1, 0], D, [1, 0, 0]),
        ([W, 0, 0], [0, 1, 0], D, [-1, 0, 0]),
        ([0, 0, 0], [1, 0, 0], W, [0, 1, 0]),
        ([0, D, 0], [1, 0, 0], W, [0, -1, 0]),
    ]):
        npan = max(1, int(round(length / 1.5)))
        for k in range(npan):
            origin = np.asarray(o, float) + np.asarray(along, float) * (k * length / npan)
            add(origin, np.asarray(along, float) * (length / npan), [0, 0, H], normal, 2,
                "wall" if spec["shared_walls"] else f"wall{wall}",
                int(rng.choice(wall_tex)))
    cabinet_tex = int(rng.choice(furn_tex))
    for bmin, bmax, cls, group, local in boxes:
        tex = cabinet_tex if group == "cabinet" else int(rng.choice(furn_tex))
        lo = bmin if local else None
        dx, dy, dz = bmax - bmin
        # top
        add([bmin[0], bmin[1], bmax[2]], [dx, 0, 0], [0, dy, 0], [0, 0, 1], cls, group, tex, lo)
        faces = [
            ([bmin[0], bmin[1], 0], [0, dy, 0], [0, 0, dz], [-1, 0, 0]),
            ([bmax[0], bmin[1], 0], [0, dy, 0], [0, 0, dz], [1, 0, 0]),
            ([bmin[0], bmin[1], 0], [dx, 0, 0], [0, 0, dz], [0, -1, 0]),
            ([bmin[0], bmax[1], 0], [dx, 0, 0], [0, 0, dz], [0, 1, 0]),
        ]
        for o, u, v, n in faces:
            o = np.asarray(o, float)
            n = np.asarray(n, float)
            centre = o + 0.5 * np.asarray(u) + 0.5 * np.asarray(v)
            # skip faces pressed against a wall
            probe = centre + 0.05 * n
            if probe[0] < 0.0 or probe[0] > W or probe[1] < 0.0 or probe[1] > D:
                continue
            add(o, u, v, n, cls, group, tex, lo)
    return segs, len(inst_names)


def build_scene(name: str) -> Scene:
    spec = SCENE_SPECS[name]
    rng = np.random.default_rng(spec["seed"])
    boxes = _place_boxes(rng, spec["size"], spec["n_boxes"], spec["n_repeat"])
    segs, n_inst = _segments(rng, spec, boxes)
    areas = np.array([np.linalg.norm(s["u"]) * np.linalg.norm(s["v"]) for s in segs])
    counts = rng.multinomial(spec["n_points"], areas / areas.sum())
    pts, nrm, cls, inst, tex, local_off, uvtex = [], [], [], [], [], [], []
    for s, c in zip(segs, counts):
        if c == 0:
            continue
        a = rng.uniform(0.0, 1.0, size=(c, 1))
        b = rng.uniform(0.0, 1.0, size=(c, 1))
        p = s["o"][None] + a * s["u"][None] + b * s["v"][None]
        pts.append(p)
        nrm.append(np.repeat(s["n"][None], c, axis=0))
        cls.append(np.full(c, s["cls"]))
        inst.append(np.full(c, s["inst"]))
        tex.append(np.full(c, s["tex"]))
        # texture coordinates: position on the segment, wrapped every TEXTURE_PERIOD_M (repeated pattern)
        uvtex.append(np.concatenate([a * np.linalg.norm(s["u"]), b * np.linalg.norm(s["v"])], axis=1)
                     % TEXTURE_PERIOD_M)
        if s["local"] is not None:
            local_off.append(np.repeat((s["local"] - np.array([37.0, 53.0, 71.0]))[None], c, axis=0))
        else:
            local_off.append(np.full((c, 3), np.nan))
    points = np.concatenate(pts)
    normals = np.concatenate(nrm)
    cls = np.concatenate(cls)
    inst = np.concatenate(inst)
    tex = np.concatenate(tex)
    local_off = np.concatenate(local_off)
    uvtex = np.concatenate(uvtex)
    bmin = np.array([b[0] for b in boxes]) if boxes else np.zeros((0, 3))
    bmax = np.array([b[1] for b in boxes]) if boxes else np.zeros((0, 3))
    # Remove points buried inside furniture (floor under boxes, wall behind boxes).
    keep = np.ones(len(points), dtype=bool)
    for lo, hi in zip(bmin, bmax):
        inside = (np.all((points[:, :2] > lo[:2] + 0.004) & (points[:, :2] < hi[:2] - 0.004), axis=1)
                  & (points[:, 2] < hi[2] - 0.004))
        keep &= ~inside
    points, normals, cls, inst, tex, local_off, uvtex = (
        x[keep] for x in (points, normals, cls, inst, tex, local_off, uvtex))

    # Feature model. Context ~ segment-level semantics + smooth spatial variation
    # (SAM-like). Descriptors ~ texture prototype + a fine pattern in texture
    # coordinates that repeats every TEXTURE_PERIOD_M on every surface with the
    # same texture (SuperPoint-like: locally distinctive, globally ambiguous).
    # Identical cabinets use object-local coordinates, so they repeat exactly.
    class_emb = _normalize(rng.normal(size=(N_CLASSES, CTX_DIM)))
    inst_emb = _normalize(rng.normal(size=(n_inst, CTX_DIM)))
    prototypes = _normalize(rng.normal(size=(10, DESC_DIM)))
    ctx_field = FourierField.make(rng, 48, 0.35, CTX_DIM)
    desc_field = FourierField.make(rng, 96, 0.10, DESC_DIM)
    color_field = FourierField.make(rng, 24, 0.20, 3)
    inst_color = rng.uniform(0.15, 0.85, size=(n_inst, 3))
    view_mats = rng.normal(size=(10, DESC_DIM, 3)) / math.sqrt(DESC_DIM)
    tex_offset = rng.uniform(10.0, 100.0, size=(10, 3))

    eval_pos = points.copy()
    has_local = ~np.isnan(local_off[:, 0])
    eval_pos[has_local] = points[has_local] - local_off[has_local]
    s_ctx = ctx_field(eval_pos) / math.sqrt(CTX_DIM)
    tex_pos = np.concatenate([uvtex, np.zeros((len(uvtex), 1))], axis=1) + tex_offset[tex]
    s_desc = desc_field(tex_pos) / math.sqrt(DESC_DIM)
    ctx = _normalize(0.6 * class_emb[cls] + 0.7 * inst_emb[inst] + spec["ctx_amp"] * s_ctx)
    desc = _normalize(0.9 * prototypes[tex] + 0.55 * s_desc)
    color = np.clip(inst_color[inst] + 0.08 * color_field(eval_pos), 0.0, 1.0)
    return Scene(name=name, kind=spec["kind"], size=spec["size"], points=points, normals=normals,
                 boxes_min=bmin, boxes_max=bmax, desc=desc, ctx=ctx, color=color, tex=tex,
                 view_mats=view_mats, prototypes=prototypes, class_emb=class_emb, spec=spec)


# ----------------------------------------------------------------------------
# Cameras and observations
# ----------------------------------------------------------------------------

def camera_pose(center: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """World-to-camera 4x4 (OpenCV camera: x right, y down, z forward; world z up)."""
    f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    up = np.array([0.0, 0.0, 1.0])
    r = _normalize(np.cross(f, up))
    d = np.cross(f, r)
    cr, sr = math.cos(roll), math.sin(roll)
    r2 = cr * r + sr * d
    d2 = -sr * r + cr * d
    r_cw = np.stack([r2, d2, f], axis=1)
    r_wc = r_cw.T
    pose = np.eye(4)
    pose[:3, :3] = r_wc
    pose[:3, 3] = -r_wc @ center
    return pose


def _ellipse(scene: Scene) -> tuple[float, float, float, float]:
    W, D, _H = scene.size
    return W / 2.0, D / 2.0, max(0.4, W / 2.0 - WALL_MARGIN), max(0.4, D / 2.0 - WALL_MARGIN)


def visible_ids(scene: Scene, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, t = pose[:3, :3], pose[:3, 3]
    centre = -r.T @ t
    pc = scene.points @ r.T + t
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = INTRINSICS[0, 0] * pc[:, 0] / z + INTRINSICS[0, 2]
        v = INTRINSICS[1, 1] * pc[:, 1] / z + INTRINSICS[1, 2]
    m = (z > MIN_DEPTH) & (z < MAX_DEPTH) & (u >= 1) & (u < IMAGE_W - 1) & (v >= 1) & (v < IMAGE_H - 1)
    m &= np.einsum("ij,ij->i", scene.normals, centre[None] - scene.points) > 0
    ids = np.where(m)[0]
    if len(ids) and len(scene.boxes_min):
        dirs = scene.points[ids] - centre[None]
        safe = np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
        inv = 1.0 / safe
        occluded = np.zeros(len(ids), dtype=bool)
        for lo, hi in zip(scene.boxes_min, scene.boxes_max):
            t1 = (lo[None] - centre[None]) * inv
            t2 = (hi[None] - centre[None]) * inv
            tmin = np.max(np.minimum(t1, t2), axis=1)
            tmax = np.min(np.maximum(t1, t2), axis=1)
            occluded |= (tmax >= np.maximum(tmin, 0.0)) & (tmin < 1.0 - 1e-3) & (tmax > 1e-3)
        ids = ids[~occluded]
    return ids, np.stack([u[ids], v[ids]], axis=1), z[ids]


def observe(scene: Scene, pose: np.ndarray, rng: np.random.Generator, kmax: int,
            outlier_frac: float = 0.0, with_depth: bool = False):
    ids, uv, z = visible_ids(scene, pose)
    if len(ids) > kmax:
        sel = np.sort(rng.choice(len(ids), size=kmax, replace=False))
        ids, uv, z = ids[sel], uv[sel], z[sel]
    centre = -pose[:3, :3].T @ pose[:3, 3]
    view_dir = _normalize(centre[None] - scene.points[ids])
    kp = uv + rng.normal(0.0, KEYPOINT_NOISE_PX, size=uv.shape)
    kp[:, 0] = np.clip(kp[:, 0], 0.0, IMAGE_W - 1.0)
    kp[:, 1] = np.clip(kp[:, 1], 0.0, IMAGE_H - 1.0)
    vd = np.einsum("nij,nj->ni", scene.view_mats[scene.tex[ids]], view_dir)
    desc = _normalize(scene.desc[ids] + DESC_VIEW_GAIN * vd + rng.normal(0.0, DESC_NOISE, size=(len(ids), DESC_DIM)))
    ctx = _normalize(scene.ctx[ids] + rng.normal(0.0, CTX_NOISE, size=(len(ids), CTX_DIM)))
    out = dict(ids=ids, keypoints=kp, desc=desc, ctx=ctx)
    if with_depth:
        out["depth"] = z * (1.0 + rng.normal(0.0, DEPTH_NOISE_REL, size=z.shape))
        out["color"] = scene.color[ids]
    if outlier_frac > 0:
        n_out = int(round(outlier_frac * len(ids)))
        okp = np.stack([rng.uniform(0, IMAGE_W - 1, n_out), rng.uniform(0, IMAGE_H - 1, n_out)], axis=1)
        odesc = _normalize(0.9 * scene.prototypes[rng.integers(0, len(scene.prototypes), n_out)]
                           + 0.55 * _normalize(rng.normal(size=(n_out, DESC_DIM))))
        octx = _normalize(0.6 * scene.class_emb[rng.integers(0, N_CLASSES, n_out)]
                          + 0.9 * _normalize(rng.normal(size=(n_out, CTX_DIM))))
        allkp = np.concatenate([kp, okp])
        alld = np.concatenate([desc, odesc])
        allc = np.concatenate([ctx, octx])
        perm = rng.permutation(len(allkp))
        out.update(keypoints=allkp[perm], desc=alld[perm], ctx=allc[perm])
    return out


def quantize(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * QUANT), -127, 127).astype(np.int8)


def training_poses(scene: Scene) -> np.ndarray:
    spec = scene.spec
    rng = np.random.default_rng(spec["seed"] + TRAIN_VIEW_SEED_OFFSET)
    cx, cy, ax, ay = _ellipse(scene)
    poses = []
    n = spec["n_train"]
    for i in range(n):
        phi = 2.0 * math.pi * i / n + rng.normal(0.0, 0.02)
        centre = np.array([cx + ax * math.cos(phi), cy + ay * math.sin(phi), 1.5 + 0.15 * math.sin(3 * phi)])
        poses.append(camera_pose(centre, rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-22, 2)),
                                 math.radians(rng.normal(0, 2))))
    return np.stack(poses)


def query_views(scene: Scene, seed, count: int):
    """Query views drawn near the mapping trajectory. Returns list of dicts with pose and observations."""
    spec = scene.spec
    rng = np.random.default_rng(seed)
    cx, cy, ax, ay = _ellipse(scene)
    W, D, _H = scene.size
    queries = []
    attempts = 0
    while len(queries) < count and attempts < count * 60:
        attempts += 1
        phi = rng.uniform(0, 2 * math.pi)
        centre = np.array([cx + ax * math.cos(phi), cy + ay * math.sin(phi), rng.uniform(1.25, 1.75)])
        centre[:2] += rng.normal(0.0, spec["query_offset"], size=2)
        centre[0] = np.clip(centre[0], WALL_MARGIN - 0.15, W - WALL_MARGIN + 0.15)
        centre[1] = np.clip(centre[1], WALL_MARGIN - 0.15, D - WALL_MARGIN + 0.15)
        pose = camera_pose(centre, rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-25, 5)),
                           math.radians(rng.normal(0, 3)))
        obs = observe(scene, pose, rng, spec["query_kmax"], outlier_frac=spec["outlier_frac"])
        if len(obs["ids"]) < 80:
            continue
        obs["pose"] = pose
        queries.append(obs)
    if len(queries) < count:
        raise RuntimeError(f"{scene.name}: could only generate {len(queries)} queries")
    return queries


def pack_queries(scene_name: str, queries, prefix: str, with_gt: bool) -> dict[str, np.ndarray]:
    offsets = np.zeros(len(queries) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(q["keypoints"]) for q in queries])
    out = {
        "intrinsics": INTRINSICS.astype(np.float32),
        "image_size": np.array([IMAGE_W, IMAGE_H], dtype=np.int32),
        "query_names": np.array([f"{scene_name}/{prefix}_{i:03d}" for i in range(len(queries))]),
        "kp_offsets": offsets,
        "keypoints": np.concatenate([q["keypoints"] for q in queries]).astype(np.float32),
        "descriptors": quantize(np.concatenate([q["desc"] for q in queries])),
        "context": quantize(np.concatenate([q["ctx"] for q in queries])),
    }
    if with_gt:
        out["gt_poses_wc"] = np.stack([q["pose"] for q in queries]).astype(np.float64)
    return out


def hidden_test_queries(scene_name: str) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    """Hidden queries for the test slice: (method inputs, ground-truth poses, fingerprint)."""
    scene = build_scene(scene_name)
    queries = query_views(scene, [TEST_QUERY_SEED, scene.spec["qid"]], scene.spec["n_test"])
    inputs = pack_queries(scene_name, queries, "test", with_gt=False)
    gt = np.stack([q["pose"] for q in queries]).astype(np.float64)
    return inputs, gt, scene.fingerprint()


def write_public(root: Path, force: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in SCENE_ORDER:
        out = root / name
        if (out / "meta.json").exists() and not force:
            print(f"[builder] {name}: exists, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        scene = build_scene(name)
        spec = scene.spec
        poses = training_poses(scene)
        rng = np.random.default_rng([spec["seed"], 99])
        views = [observe(scene, p, rng, spec["train_kmax"], with_depth=True) for p in poses]
        all_ids = np.concatenate([v["ids"] for v in views])
        uniq, first = np.unique(all_ids, return_index=True)
        order = uniq[np.argsort(first)]
        remap = {int(pid): k for k, pid in enumerate(order)}
        offsets = np.zeros(len(views) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(v["ids"]) for v in views])
        np.savez(
            out / "train_views.npz",
            intrinsics=INTRINSICS.astype(np.float32),
            image_size=np.array([IMAGE_W, IMAGE_H], dtype=np.int32),
            poses_wc=poses.astype(np.float32),
            obs_offsets=offsets,
            keypoints=np.concatenate([v["keypoints"] for v in views]).astype(np.float32),
            depth=np.concatenate([v["depth"] for v in views]).astype(np.float32),
            track_id=np.array([remap[int(i)] for i in all_ids], dtype=np.int32),
            descriptors=quantize(np.concatenate([v["desc"] for v in views])),
            context=quantize(np.concatenate([v["ctx"] for v in views])),
            colors=np.clip(np.round(np.concatenate([v["color"] for v in views]) * 255), 0, 255).astype(np.uint8),
        )
        val = query_views(scene, [VAL_QUERY_SEED, spec["qid"]], spec["n_val"])
        np.savez(out / "val_queries.npz", **pack_queries(name, val, "val", with_gt=True))
        meta = {
            "scene": name,
            "regime": "large_repetitive" if spec["kind"] == "large" else "room",
            "room_size_m": list(spec["size"]),
            "n_train_views": int(len(views)),
            "n_observations": int(offsets[-1]),
            "n_tracks": int(len(order)),
            "n_val_queries": int(len(val)),
            "descriptor_dim": DESC_DIM,
            "context_dim": CTX_DIM,
            "feature_encoding": "int8, divide by 127 then L2-normalise",
            "image_size": [IMAGE_W, IMAGE_H],
            "intrinsics": INTRINSICS.tolist(),
            "fingerprint": scene.fingerprint(),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[builder] {name}: {meta['n_train_views']} views, {meta['n_observations']} obs, "
              f"{meta['n_tracks']} tracks, {len(scene.points)} surface points", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-public", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    write_public(args.write_public, args.force)


if __name__ == "__main__":
    main()
