#!/bin/bash
# Hidden-test evaluation: scores every method directory under checkpoints/ on
# hidden query views generated at test time and writes scoring/scores_test.json.
#
# Usage: bash scripts/evaluate_test.sh      (no arguments)
set -e

cd /home/user
mkdir -p scoring
python eval/test/evaluate.py
