"""Re-aggregate saved variant diagnostics with the current evaluators' scoring code.

Used when only the aggregation changed: per-query errors and measured map sizes
saved in diagnostics_{test,train}_variants.json are re-scored with
eval/{test,train}/evaluate.py::aggregate, without re-running any localizer.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = Path(__file__).resolve().parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    for slice_ in ("test", "train"):
        ev = load(ROOT / "eval" / slice_ / "evaluate.py", f"evaluator_{slice_}")
        diag_path = H / f"diagnostics_{slice_}_variants.json"
        diag = json.loads(diag_path.read_text())
        results = {exp: {} for exp in ev.EXPERIMENTS}
        for name, run in diag["methods"].items():
            if "error" in run:
                agg = {exp: {k: ev.WORST[k] for k in ev.EXPERIMENT_METRICS[exp]} for exp in ev.EXPERIMENTS}
            else:
                per_scene = run["per_scene"]
                for d in per_scene.values():
                    if "error" in d:
                        n = int(d["n_queries"])
                        d["per_query_translation_cm"] = [ev.MAX_TRANSLATION_CM] * n
                        d["per_query_rotation_deg"] = [ev.MAX_ROTATION_DEG] * n
                agg = ev.aggregate(per_scene)
            for exp in ev.EXPERIMENTS:
                results[exp][name] = agg[exp]
        out = H / f"scores_{slice_}_variants.json"
        out.write_text(json.dumps({"experiments": {e: {"results": r} for e, r in results.items()}}, indent=2) + "\n")
        print(f"[rescore] wrote {out.relative_to(ROOT)} ({len(diag['methods'])} methods)")


if __name__ == "__main__":
    main()
