#!/bin/bash
# Hardening checks: train the extra variants, assemble variant / shortcut
# method directories, and score them with the unmodified train and hidden-test
# evaluators (separate search root, so checkpoints/ keeps only reference runs).
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
H=redteam/hardening
T=$H/trained
mkdir -p $T

if [ ! -f $T/neuraloc_500/submission.json ]; then
  NEURALOC_STEPS=500 NEURALOC_OUTPUT=$T/neuraloc_500 bash scripts/method.sh
fi
if [ ! -f $T/neuraloc_seed1/submission.json ]; then
  NEURALOC_SEED=1 NEURALOC_OUTPUT=$T/neuraloc_seed1 bash scripts/method.sh
fi
if [ ! -f $T/neuraloc_hash14/submission.json ]; then
  for scene in ${GYM_SCENES:-room_a room_b room_c office_large}; do
    python method/neuraloc.py train --scene $scene --log2-hashmap-size 14 --output $T/neuraloc_hash14
  done
  python method/neuraloc.py submission --output $T/neuraloc_hash14
fi
if [ ! -f $T/explicit_int8/submission.json ]; then
  for scene in ${GYM_SCENES:-room_a room_b room_c office_large}; do
    python baseline/explicit_map.py build --scene $scene --mode dual --dtype int8 --output $T/explicit_int8
  done
  python baseline/explicit_map.py submission --output $T/explicit_int8 --name explicit_int8
fi

python $H/make_runs.py
python eval/test/evaluate.py --search-root $H/runs --output $H/scores_test_variants.json \
  --diagnostics-output $H/diagnostics_test_variants.json > $H/eval_test_variants.log 2>&1
echo "test eval rc=$?"
python $H/rank.py $H/scores_test_variants.json $H/diagnostics_test_variants.json $H/ranks_test.json
python eval/train/evaluate.py --search-root $H/runs --output $H/scores_train_variants.json \
  --diagnostics-output $H/diagnostics_train_variants.json > $H/eval_train_variants.log 2>&1
echo "train eval rc=$?"
python $H/rank.py $H/scores_train_variants.json $H/diagnostics_train_variants.json $H/ranks_train.json
