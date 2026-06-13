#!/bin/bash
# Train-slice evaluation for the anti-shortcut benchmark.
#
# Usage:
#   bash scripts/evaluate_train.sh <run_dir> [<run_dir> ...]
#
# With no run directories, all checkpoints/*/predictions.json artifacts are
# discovered and scored. This keeps the entry point method-agnostic for future
# variants while preserving evaluate.sh's run-directory contract.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py --runs "$@" --output scoring/scores_train.json
