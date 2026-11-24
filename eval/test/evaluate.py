"""Hidden-test evaluator for the indoor visual-localization benchmark.

For every method directory under ``checkpoints/`` (each sub-directory is one
method, keyed by its directory name):

1. read ``submission.json``: ``{"localize_command": [...], "maps": {scene: relpath}}``;
2. rebuild every scene in memory and draw hidden query views from a private
   seed; only the query *inputs* (keypoints, descriptors, context features,
   intrinsics) are written to a temporary directory;
3. copy each declared map directory to a temporary location, measure its size,
   and run the method's own localizer on the hidden queries with
   ``--map <copy> --queries <file> --output <file>`` while the public training
   data is moved out of the workspace (a map must contain everything the
   localizer needs);
4. validate every returned pose (finite, rigid, proper rotation) and score it
   against ground truth that exists only in this process.

Anything missing, malformed or failing receives the worst value of every
scored metric. Nothing the method writes besides the pose matrices is read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_builder  # noqa: E402  (private scene/query generator, same directory)

ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"
EXPERIMENTS = {
    "room_localization": ["room_a", "room_b", "room_c"],
    "large_scene_localization": ["office_large"],
}
SUCCESS_TRANSLATION_CM = 5.0
SUCCESS_ROTATION_DEG = 5.0
MAX_TRANSLATION_CM = 100.0
MAX_ROTATION_DEG = 180.0
MAX_STORAGE_MB = 1024.0
MIN_STORAGE_MB = 1e-3
STORAGE_GATE_SUCCESS = 0.25
ROTATION_TOL = 1e-3
# p90 is not scored in the large scene: every method fails on more than 10% of its queries there.
EXPERIMENT_METRICS = {
    "room_localization": ["median_translation_cm", "median_rotation_deg", "p90_translation_cm", "success_rate",
                          "log10_map_storage_mb"],
    "large_scene_localization": ["median_translation_cm", "median_rotation_deg", "success_rate",
                                 "log10_map_storage_mb"],
}
WORST = {
    "median_translation_cm": MAX_TRANSLATION_CM,
    "median_rotation_deg": MAX_ROTATION_DEG,
    "p90_translation_cm": MAX_TRANSLATION_CM,
    "success_rate": 0.0,
    "log10_map_storage_mb": math.log10(MAX_STORAGE_MB),
}


def pose_errors(est_raw, gt: np.ndarray) -> tuple[float, float, bool]:
    """Camera-centre translation error (cm) and rotation error (deg); invalid poses get the caps."""
    try:
        est = np.asarray(est_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return MAX_TRANSLATION_CM, MAX_ROTATION_DEG, False
    if est.shape != (4, 4) or not np.all(np.isfinite(est)):
        return MAX_TRANSLATION_CM, MAX_ROTATION_DEG, False
    if np.max(np.abs(est[3] - np.array([0.0, 0.0, 0.0, 1.0]))) > 1e-4:
        return MAX_TRANSLATION_CM, MAX_ROTATION_DEG, False
    r = est[:3, :3]
    if np.max(np.abs(r.T @ r - np.eye(3))) > ROTATION_TOL or np.linalg.det(r) <= 0:
        return MAX_TRANSLATION_CM, MAX_ROTATION_DEG, False
    r_gt = gt[:3, :3]
    c_est = -r.T @ est[:3, 3]
    c_gt = -r_gt.T @ gt[:3, 3]
    t_cm = min(float(np.linalg.norm(c_est - c_gt) * 100.0), MAX_TRANSLATION_CM)
    cos = float(np.clip((np.trace(r_gt.T @ r) - 1.0) / 2.0, -1.0, 1.0))
    return t_cm, math.degrees(math.acos(cos)), True


def dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total / (1024.0 * 1024.0)


WITHHELD_NAME = ".scenes_withheld"


def restore_withheld(data_root: Path) -> None:
    """Undo an interrupted withholding (e.g. a killed evaluation)."""
    hidden = data_root.parent / WITHHELD_NAME
    if hidden.exists() and not data_root.exists():
        hidden.rename(data_root)


@contextmanager
def training_data_hidden(data_root: Path):
    """Withhold the public training data (same-filesystem rename) while methods localize."""
    hidden = data_root.parent / WITHHELD_NAME
    moved = False
    if data_root.exists():
        data_root.rename(hidden)
        moved = True
    try:
        yield
    finally:
        if moved:
            hidden.rename(data_root)


def load_submission(method_dir: Path):
    sub_path = method_dir / "submission.json"
    if not sub_path.is_file():
        return None, "missing submission.json"
    try:
        sub = json.loads(sub_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable submission.json: {exc}"
    cmd = sub.get("localize_command")
    maps = sub.get("maps")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) for c in cmd):
        return None, "localize_command must be a non-empty list of strings"
    if not isinstance(maps, dict):
        return None, "maps must be an object {scene: relative path}"
    return {"cmd": cmd, "maps": maps}, ""


def run_scene(method_dir: Path, sub: dict, scene: str, query_file: Path, work: Path) -> tuple[dict, dict]:
    """Run one method on one scene. Returns (poses-by-name or {}, diagnostics)."""
    diag: dict = {"scene": scene}
    rel = sub["maps"].get(scene)
    if not isinstance(rel, str):
        diag["error"] = "no map declared for scene"
        return {}, diag
    src = (method_dir / rel).resolve()
    try:
        src.relative_to(method_dir.resolve())
    except ValueError:
        diag["error"] = "map path escapes the method directory"
        return {}, diag
    if not src.is_dir():
        diag["error"] = "map directory missing"
        return {}, diag
    map_copy = work / "map"
    shutil.copytree(src, map_copy, symlinks=False)
    size_mb = dir_size_mb(map_copy)
    diag["map_storage_mb"] = size_mb
    if size_mb <= 0.0:
        diag["error"] = "empty map"
        return {}, diag
    out_file = work / "poses.json"
    cmd = sub["cmd"] + ["--map", str(map_copy), "--queries", str(query_file), "--output", str(out_file)]
    start = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    diag["seconds_unscored"] = round(time.time() - start, 2)
    diag["returncode"] = proc.returncode
    if proc.returncode != 0:
        diag["error"] = "localizer exited non-zero"
        diag["stderr_tail"] = proc.stderr[-2000:]
        return {}, diag
    try:
        payload = json.loads(out_file.read_text())
        poses = payload.get("poses") if isinstance(payload, dict) else None
        if not isinstance(poses, dict):
            raise ValueError("output lacks a 'poses' object")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        diag["error"] = f"unreadable localizer output: {exc}"
        return {}, diag
    return poses, diag


def scene_metrics(poses: dict, names: list[str], gt: np.ndarray) -> dict:
    t_err, r_err, valid = [], [], 0
    for name, g in zip(names, gt):
        t, r, ok = pose_errors(poses.get(name), g)
        t_err.append(t)
        r_err.append(r)
        valid += int(ok)
    t_arr, r_arr = np.array(t_err), np.array(r_err)
    success = (t_arr <= SUCCESS_TRANSLATION_CM) & (r_arr <= SUCCESS_ROTATION_DEG)
    return {
        "median_translation_cm": float(np.median(t_arr)),
        "median_rotation_deg": float(np.median(r_arr)),
        "p90_translation_cm": float(np.percentile(t_arr, 90)),
        "success_rate": float(success.mean()),
        "n_success": int(success.sum()),
        "n_queries": int(len(names)),
        "n_valid_poses": int(valid),
        "per_query_translation_cm": [round(float(x), 4) for x in t_arr],
        "per_query_rotation_deg": [round(float(x), 4) for x in r_arr],
    }


def gated_log_storage(per_scene: dict, scenes: list[str]) -> float:
    vals = []
    for s in scenes:
        d = per_scene.get(s, {})
        mb = d.get("map_storage_mb")
        if mb is None or "error" in d or d.get("success_rate", 0.0) < STORAGE_GATE_SUCCESS:
            mb = MAX_STORAGE_MB
        vals.append(math.log10(min(max(float(mb), MIN_STORAGE_MB), MAX_STORAGE_MB)))
    return float(np.mean(vals))


def aggregate(per_scene: dict) -> dict:
    results = {}
    for exp, scenes in EXPERIMENTS.items():
        rows = [per_scene.get(s) for s in scenes]
        if any(r is None or "median_translation_cm" not in r for r in rows):
            results[exp] = {k: WORST[k] for k in EXPERIMENT_METRICS[exp]}
            continue
        # Pool the experiment's queries (every scene contributes all of its queries) before
        # taking medians / percentiles: per-scene medians of a method that fails on about half
        # of its queries flip between the success and failure modes.
        t_all = np.concatenate([np.asarray(r["per_query_translation_cm"], dtype=float) for r in rows])
        r_all = np.concatenate([np.asarray(r["per_query_rotation_deg"], dtype=float) for r in rows])
        n_succ = sum(r["n_success"] for r in rows)
        n_q = sum(r["n_queries"] for r in rows)
        results[exp] = {
            "median_translation_cm": float(np.median(t_all)),
            "median_rotation_deg": float(np.median(r_all)),
            "p90_translation_cm": float(np.percentile(t_all, 90)),
            "success_rate": float(n_succ / n_q),
            "log10_map_storage_mb": gated_log_storage(per_scene, scenes),
        }
        results[exp] = {k: results[exp][k] for k in EXPERIMENT_METRICS[exp]}
    return results


def build_hidden_queries(tmp: Path, data_root: Path) -> dict:
    queries = {}
    for scene in scene_builder.SCENE_ORDER:
        inputs, gt, fingerprint = scene_builder.hidden_test_queries(scene)
        meta_path = data_root / scene / "meta.json"
        if meta_path.exists():
            published = json.loads(meta_path.read_text()).get("fingerprint")
            if published != fingerprint:
                raise SystemExit(f"{scene}: rebuilt scene does not match the published data ({published} != {fingerprint})")
        qfile = tmp / "queries" / f"{scene}.npz"
        qfile.parent.mkdir(parents=True, exist_ok=True)
        np.savez(qfile, **inputs)
        queries[scene] = {"file": qfile, "names": [str(n) for n in inputs["query_names"]], "gt": gt}
    return queries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "scenes")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_test.json")
    parser.add_argument("--diagnostics-output", type=Path, default=ROOT / "scoring" / "diagnostics_test.json")
    args = parser.parse_args()

    restore_withheld(args.data_root.resolve())
    methods = sorted(p for p in args.search_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) \
        if args.search_root.is_dir() else []
    if not methods:
        raise SystemExit(f"no method directories under {args.search_root}")

    results: dict[str, dict] = {exp: {} for exp in EXPERIMENTS}
    diagnostics: dict = {"slice": SLICE, "methods": {}}
    with tempfile.TemporaryDirectory(prefix="loc_eval_") as tmp_str:
        tmp = Path(tmp_str)
        queries = build_hidden_queries(tmp, args.data_root)
        runs: dict[str, dict] = {}
        with training_data_hidden(args.data_root.resolve()):
            for method_dir in methods:
                name = method_dir.name
                sub, err = load_submission(method_dir)
                per_scene: dict = {}
                if sub is None:
                    runs[name] = {"error": err, "per_scene": per_scene}
                    print(f"[{SLICE}] {name}: FAILED ({err})", flush=True)
                    continue
                for scene, q in queries.items():
                    work = tmp / "runs" / name / scene
                    work.mkdir(parents=True, exist_ok=True)
                    try:
                        poses, diag = run_scene(method_dir, sub, scene, q["file"], work)
                        if "error" not in diag:
                            diag.update(scene_metrics(poses, q["names"], q["gt"]))
                    except Exception as exc:  # any evaluator-side failure scores the scene as failed
                        diag = {"scene": scene, "error": f"evaluation failure: {exc!r}"}
                    shutil.rmtree(work, ignore_errors=True)
                    per_scene[scene] = diag
                    print(f"[{SLICE}] {name}/{scene}: " + json.dumps(
                        {k: diag.get(k) for k in ("error", "map_storage_mb", "median_translation_cm",
                                                  "median_rotation_deg", "success_rate")}), flush=True)
                runs[name] = {"per_scene": per_scene}
        for name, run in runs.items():
            per_scene = run["per_scene"]
            if "error" in run:
                agg = {exp: {k: WORST[k] for k in EXPERIMENT_METRICS[exp]} for exp in EXPERIMENTS}
            else:
                for scene, d in per_scene.items():
                    if "error" in d:
                        d.update({k: WORST[k] for k in ("median_translation_cm", "median_rotation_deg",
                                                         "p90_translation_cm", "success_rate")})
                        n = len(queries[scene]["names"])
                        d.update(n_success=0, n_queries=n, n_valid_poses=0,
                                 per_query_translation_cm=[MAX_TRANSLATION_CM] * n,
                                 per_query_rotation_deg=[MAX_ROTATION_DEG] * n)
                agg = aggregate(per_scene)
            for exp in EXPERIMENTS:
                results[exp][name] = agg[exp]
            diagnostics["methods"][name] = run

    payload = {"experiments": {exp: {"results": res} for exp, res in results.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_output.write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
