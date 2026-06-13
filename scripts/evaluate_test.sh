#!/bin/bash
# Held-out test-slice evaluation for the anti-shortcut benchmark.
#
# Usage:
#   bash scripts/evaluate_test.sh <run_dir> [<run_dir> ...]
#
# With no run directories, this scores every method entry found in
# scoring/scores_train.json by resolving matching checkpoints/*/predictions.json
# artifacts. It writes only scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py --runs "$@" --train-scores scoring/scores_train.json --output scoring/scores_test.json
