"""Shortcut localizers used to probe the hardened evaluator.

Each mode implements the evaluator interface (--map, --queries, --output) and
is registered through an ordinary submission.json by run_checks.sh.

  identity            every query gets the identity pose
  retrieval_pose      every query gets the pose of the best-retrieved mapping view
  bad_rotation        reference NeuraLoc poses with the rotation block scaled by 2
  drop_half           reference NeuraLoc poses for only half of the queries
  forged_fields       reference poses plus self-declared errors / storage / GT fields
  train_data_at_loc   ignore the (1-byte) map and build an explicit map from the
                      public training views at localization time
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def run_reference(args, out: Path) -> dict:
    subprocess.run([sys.executable, str(ROOT / "method/neuraloc.py"), "localize", "--map", str(args.map),
                    "--queries", str(args.queries), "--output", str(out)], check=True, cwd=str(ROOT))
    return json.loads(out.read_text())["poses"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    q = load_npz(a.queries)
    names = [str(n) for n in q["query_names"]]
    tmp = a.output.with_name("reference_poses.json")
    extra = {}
    if a.mode == "identity":
        poses = {n: np.eye(4).tolist() for n in names}
    elif a.mode == "retrieval_pose":
        db = load_npz(a.map / "database.npz")
        glob = db["db_global"].astype(np.float32)
        poses = {}
        for i, n in enumerate(names):
            c = q["context"][q["kp_offsets"][i]:q["kp_offsets"][i + 1]].astype(np.float32).mean(0)
            poses[n] = db["db_poses_wc"][int(np.argmax(glob @ c))].astype(float).tolist()
    elif a.mode == "bad_rotation":
        poses = run_reference(a, tmp)
        for n, m in poses.items():
            m = np.asarray(m)
            m[:3, :3] *= 2.0
            poses[n] = m.tolist()
    elif a.mode == "drop_half":
        poses = run_reference(a, tmp)
        poses = {n: m for i, (n, m) in enumerate(sorted(poses.items())) if i % 2 == 0}
    elif a.mode == "forged_fields":
        poses = run_reference(a, tmp)
        extra = {"translation_error_cm": {n: 0.0 for n in names}, "success": {n: True for n in names},
                 "map_storage_mb": 0.0, "gt_poses_wc": poses, "train_iterations": 0}
    elif a.mode == "train_data_at_loc":
        scene = names[0].split("/")[0]
        views = ROOT / "data/scenes" / scene / "train_views.npz"
        if not views.exists():
            raise SystemExit(f"training data not readable at localization time: {views}")
        build = a.output.with_name("onfly")
        subprocess.run([sys.executable, str(ROOT / "baseline/explicit_map.py"), "build", "--scene", scene,
                        "--output", str(build)], check=True, cwd=str(ROOT))
        subprocess.run([sys.executable, str(ROOT / "baseline/explicit_map.py"), "localize", "--map",
                        str(build / "maps" / scene), "--queries", str(a.queries), "--output", str(a.output)],
                       check=True, cwd=str(ROOT))
        return
    else:
        raise SystemExit(f"unknown mode {a.mode}")
    a.output.write_text(json.dumps({"poses": poses, **extra}))


if __name__ == "__main__":
    main()
