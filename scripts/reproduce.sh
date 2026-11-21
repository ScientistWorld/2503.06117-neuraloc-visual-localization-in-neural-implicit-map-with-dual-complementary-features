#!/bin/bash
# Reproduce the reference results end to end (baselines + NeuraLoc, then
# train-slice and hidden-test scoring).
#
# Assumes the container is built and data/scenes is present (tracked in git).
set -e

cd /home/user

bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
