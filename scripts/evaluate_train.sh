#!/bin/bash
# Train-slice evaluation: scores every method directory under checkpoints/ on
# the public validation queries and writes scoring/scores_train.json.
#
# Usage: bash scripts/evaluate_train.sh
set -e

cd /home/user
mkdir -p scoring
python eval/train/evaluate.py
