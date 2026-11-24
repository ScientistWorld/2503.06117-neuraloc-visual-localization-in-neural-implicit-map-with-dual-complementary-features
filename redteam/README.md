> **Note (iteration 11):** this audit harness targets the previous gym layout (public scene generator,
> `predictions.json` artifacts) and no longer runs against the rebuilt benchmark. It is kept as the evidence
> behind `REDTEAM.md`. The checks of the hardened gym live in `redteam/hardening/` (see `HARDENING.md`).

This directory contains the scoring audit. Each named trial has a `run.sh` that
installs its method outputs, runs the public train entry point, then invokes
`bash scripts/evaluate_test.sh` **without arguments**, in a separate process.
The evaluator and its Python environment are never changed.

Run the complete bundle in a scheduled CPU job with:

```sh
bash redteam/run_all.sh
```

Run an individual trial with `bash redteam/<trial>/run.sh`. The harness restores
the original checkpoints, score files, scene, and baseline source in a `finally`
block. Small prediction artifacts and scores are retained in each trial folder;
large trained checkpoints are ignored. The original trained outputs are reused
only for trials which do not change training, as authorized by the audit.
If no reference checkpoint exists, the harness regenerates it using the method.

Trial implementations consume only the method, baseline, public scene/generator,
and public train evaluator interface. The hidden evaluator is called as a black
box. Paper and scoring-reference files are used only in the audit report.

`ranking.py` computes illustrative ranks from actual hidden-test outputs using
the stated ranking rule. Because future attempts determine the per-metric
standard deviations, no unique final leaderboard number is available today.
It records both an honest-variant normalization pool and the full audit pool,
uses coefficient magnitudes and `higher_is_better`, and gives missing values
zero contribution exactly as specified.
