"""Stdlib-only re-aggregation of saved diagnostics (pooled medians / p90).

Mirrors eval/{train,test}/evaluate.py::aggregate (np.median, np.percentile with
linear interpolation, gated log10 storage) on the per-query errors stored in the
diagnostics files. Per-query errors are stored rounded to 1e-4, so values can
differ from a fresh evaluator run in the fifth decimal.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {"room_localization": ["room_a", "room_b", "room_c"], "large_scene_localization": ["office_large"]}
METRICS = {
    "room_localization": ["median_translation_cm", "median_rotation_deg", "p90_translation_cm", "success_rate",
                          "log10_map_storage_mb"],
    "large_scene_localization": ["median_translation_cm", "median_rotation_deg", "success_rate", "log10_map_storage_mb"],
}
MAX_T, MAX_R, MAX_MB, MIN_MB, GATE = 100.0, 180.0, 1024.0, 1e-3, 0.25
WORST = {"median_translation_cm": MAX_T, "median_rotation_deg": MAX_R, "p90_translation_cm": MAX_T,
         "success_rate": 0.0, "log10_map_storage_mb": math.log10(MAX_MB)}


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def percentile(v, q):
    s = sorted(v)
    pos = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def aggregate(per_scene):
    out = {}
    for exp, scenes in EXPERIMENTS.items():
        rows = [per_scene.get(s) for s in scenes]
        if any(r is None for r in rows):
            out[exp] = {k: WORST[k] for k in METRICS[exp]}
            continue
        t, r, ns, nq, logs = [], [], 0, 0, []
        for row in rows:
            n = int(row["n_queries"])
            if "error" in row:
                t += [MAX_T] * n
                r += [MAX_R] * n
            else:
                t += row["per_query_translation_cm"]
                r += row["per_query_rotation_deg"]
                ns += int(row["n_success"])
            nq += n
            mb = row.get("map_storage_mb")
            if mb is None or "error" in row or row.get("success_rate", 0.0) < GATE:
                mb = MAX_MB
            logs.append(math.log10(min(max(float(mb), MIN_MB), MAX_MB)))
        vals = {"median_translation_cm": median(t), "median_rotation_deg": median(r),
                "p90_translation_cm": percentile(t, 90), "success_rate": ns / nq,
                "log10_map_storage_mb": sum(logs) / len(logs)}
        out[exp] = {k: vals[k] for k in METRICS[exp]}
    return out


def rescore(diag_path: Path, out_path: Path) -> None:
    diag = json.loads(diag_path.read_text())
    results = {exp: {} for exp in EXPERIMENTS}
    for name, run in diag["methods"].items():
        agg = ({exp: {k: WORST[k] for k in METRICS[exp]} for exp in EXPERIMENTS} if "error" in run
               else aggregate(run["per_scene"]))
        for exp in EXPERIMENTS:
            results[exp][name] = agg[exp]
    out_path.write_text(json.dumps({"experiments": {e: {"results": r} for e, r in results.items()}}, indent=2) + "\n")
    print(f"[rescore] {out_path.relative_to(ROOT)} <- {diag_path.relative_to(ROOT)}")


def main() -> None:
    pairs = [("scoring/diagnostics.json", "scoring/scores.json"),
             ("scoring/diagnostics_train.json", "scoring/scores_train.json"),
             ("scoring/diagnostics_test.json", "scoring/scores_test.json"),
             ("redteam/hardening/diagnostics_train_variants.json", "redteam/hardening/scores_train_variants.json"),
             ("redteam/hardening/diagnostics_test_variants.json", "redteam/hardening/scores_test_variants.json")]
    for d, o in pairs:
        rescore(ROOT / d, ROOT / o)


if __name__ == "__main__":
    sys.exit(main())
