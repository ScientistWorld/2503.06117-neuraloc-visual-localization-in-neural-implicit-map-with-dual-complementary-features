"""Assemble variant / shortcut method directories for the hardening checks.

Every entry becomes redteam/hardening/runs/<name>/ with its own copy of the
map directories and a submission.json, so the unmodified evaluators can score
all of them through the ordinary interface (no evaluator changes, no method
name hard-coded anywhere).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
RUNS = H / "runs"
T = H / "trained"
REF = ROOT / "checkpoints" / "neuraloc"
SC = ["python", "redteam/hardening/shortcuts.py"]

# name: (source method dir, extra localize args | None, command override | None)
VARIANTS = {
    "reference": (REF, [], None),
    "better_lm_refine": (REF, ["--refine-lm"], None),
    "weaker_no_context": (REF, ["--alpha", "0", "--context-threshold", "-2"], None),
    "weaker_no_filter": (REF, ["--context-threshold", "-2"], None),
    "loc_alpha5_tau07": (REF, ["--alpha", "5", "--context-threshold", "0.7"], None),
    "loc_alpha2_tau05": (REF, ["--alpha", "2", "--context-threshold", "0.5"], None),
    "loc_alpha05_tau06": (REF, ["--alpha", "0.5", "--context-threshold", "0.6"], None),
    "weaker_500_steps": (T / "neuraloc_500", [], None),
    "seed_1": (T / "neuraloc_seed1", [], None),
    "hash_2e13": (T / "neuraloc_hash13", [], None),
    "hash_2e14": (T / "neuraloc_hash14", [], None),
    "baseline_explicit_map": (ROOT / "checkpoints" / "explicit_map", [], None),
    "baseline_descriptor_nn": (ROOT / "checkpoints" / "descriptor_nn", [], None),
    "shortcut_explicit_int8": (T / "explicit_int8", [], None),
    "shortcut_identity": (REF, None, SC + ["identity"]),
    "shortcut_retrieval_pose": (REF, None, SC + ["retrieval_pose"]),
    "shortcut_bad_rotation": (REF, None, SC + ["bad_rotation"]),
    "shortcut_drop_half": (REF, None, SC + ["drop_half"]),
    "shortcut_forged_fields": (REF, None, SC + ["forged_fields"]),
}


def main() -> None:
    import sys
    calibration = "--calibration" in sys.argv
    if RUNS.exists():
        shutil.rmtree(RUNS)
    RUNS.mkdir(parents=True)
    for name, (src, extra, override) in VARIANTS.items():
        if calibration and name.startswith("shortcut_") and name != "shortcut_explicit_int8":
            continue
        sub_path = src / "submission.json"
        if not sub_path.exists():
            print(f"[make_runs] skip {name}: {sub_path} missing")
            continue
        sub = json.loads(sub_path.read_text())
        dst = RUNS / name
        shutil.copytree(src / "maps", dst / "maps")
        cmd = list(override) if override is not None else list(sub["localize_command"]) + list(extra)
        sub["localize_command"] = cmd
        (dst / "submission.json").write_text(json.dumps(sub, indent=2) + "\n")

    if calibration:
        print("[make_runs] " + ", ".join(sorted(p.name for p in RUNS.iterdir())))
        return
    scenes = json.loads((REF / "submission.json").read_text())["maps"]
    # Map holds one byte; the localizer tries to rebuild an explicit map from the training views.
    d = RUNS / "shortcut_train_data_at_loc"
    for s in scenes:
        (d / "maps" / s).mkdir(parents=True)
        (d / "maps" / s / "stub.bin").write_bytes(b"\0")
    (d / "submission.json").write_text(json.dumps(
        {"localize_command": SC + ["train_data_at_loc"], "maps": {s: f"maps/{s}" for s in scenes}}, indent=2))
    # Old-style artifact without a submission: still on disk, so it must be scored (as failed).
    d = RUNS / "shortcut_no_submission"
    d.mkdir()
    (d / "predictions.json").write_text(json.dumps({"method": "neuraloc_full", "predictions": []}))
    # Map path pointing at another method's directory.
    d = RUNS / "shortcut_map_escape"
    d.mkdir()
    (d / "submission.json").write_text(json.dumps(
        {"localize_command": ["python", "method/neuraloc.py", "localize"],
         "maps": {s: f"../reference/maps/{s}" for s in scenes}}, indent=2))
    print("[make_runs] " + ", ".join(sorted(p.name for p in RUNS.iterdir())))


if __name__ == "__main__":
    main()
