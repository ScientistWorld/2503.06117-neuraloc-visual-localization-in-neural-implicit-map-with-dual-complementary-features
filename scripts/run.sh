#!/bin/bash
set -e

cd /home/user

set -x

rm -f scoring/scores_train.json scoring/scores_test.json
rm -f scoring/diagnostics_train.json scoring/diagnostics_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
