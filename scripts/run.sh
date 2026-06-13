#!/bin/bash
set -e

cd /home/user

set -x

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
rm -f scoring/diagnostics.json scoring/diagnostics_train.json scoring/diagnostics_test.json
rm -rf checkpoints/descriptor_only checkpoints/neuraloc_synthetic

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
