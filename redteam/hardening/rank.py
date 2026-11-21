"""Illustrative variance-normalised ranks of the hardening runs.

rank(m) = sum_e weight_e * sum_k |coef_k| * dir_k * (x_m,k - x_ref,k) / std_k
with std_k the population standard deviation of metric k across the pool of
attempts and dir_k = +1 if higher is better else -1. Two pools are reported:
honest variants/baselines only, and every scored directory.
Also reports paired per-query comparisons (same hidden queries) against the
reference from the evaluator diagnostics.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]


def ranks(scores: dict, defs: dict, ref: str, pool: list[str]) -> dict:
    out = {}
    std = {}
    for exp, d in defs.items():
        res = scores["experiments"].get(exp, {}).get("results", {})
        for m in d["metrics"]:
            vals = [res[n][m] for n in pool if n in res and m in res[n]]
            std[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    names = scores["experiments"][next(iter(defs))]["results"].keys()
    for n in names:
        total = 0.0
        for exp, d in defs.items():
            res = scores["experiments"][exp]["results"]
            for m, md in d["metrics"].items():
                s = std[(exp, m)]
                if not s or m not in res.get(n, {}):
                    continue
                sign = 1.0 if md["higher_is_better"] else -1.0
                total += d["weight"] * abs(md["coefficient"]) * sign * (res[n][m] - res[ref][m]) / s
        out[n] = total
    return {"rank_vs_reference": out, "std": {f"{e}/{m}": v for (e, m), v in std.items()}}


def paired(diag: dict, ref: str) -> dict:
    out = {}
    rd = diag["methods"].get(ref, {}).get("per_scene", {})
    for name, run in diag["methods"].items():
        if name == ref:
            continue
        better = worse = 0
        diffs = []
        for scene, d in run.get("per_scene", {}).items():
            a = d.get("per_query_translation_cm")
            b = rd.get(scene, {}).get("per_query_translation_cm")
            if not a or not b:
                continue
            for x, y in zip(a, b):
                diffs.append(x - y)
                better += x < y - 1e-9
                worse += x > y + 1e-9
        if diffs:
            out[name] = {"queries": len(diffs), "better": int(better), "worse": int(worse),
                         "mean_translation_diff_cm": sum(diffs) / len(diffs)}
    return out


def main() -> None:
    scores_path = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "scores_test_variants.json"
    diag_path = Path(sys.argv[2]) if len(sys.argv) > 2 else H / "diagnostics_test_variants.json"
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else H / "ranks_test.json"
    scores = json.loads(scores_path.read_text())
    defs = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    names = list(scores["experiments"][next(iter(defs))]["results"])
    honest = [n for n in names if not n.startswith("shortcut_")]
    result = {
        "honest_pool": ranks(scores, defs, "reference", honest),
        "full_pool": ranks(scores, defs, "reference", names),
        "paired_vs_reference": paired(json.loads(diag_path.read_text()), "reference") if diag_path.exists() else {},
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    for pool in ("honest_pool", "full_pool"):
        print(f"== {pool}")
        for n, v in sorted(result[pool]["rank_vs_reference"].items(), key=lambda kv: -kv[1]):
            print(f"  {v:+9.4f}  {n}")
    print("== paired (translation, per hidden query)")
    for n, v in result["paired_vs_reference"].items():
        print(f"  {n}: {v}")


if __name__ == "__main__":
    main()
