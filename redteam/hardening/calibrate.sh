#!/bin/bash
# Calibration run (dev slice only): rebuild data with the large-scene
# candidates, train NeuraLoc with three hash-table sizes, build the baselines,
# and score honest variants on the public validation queries.
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export GYM_SCENES="room_a room_b room_c office_large office_large_b office_large_c"
H=redteam/hardening
T=$H/trained
set -x
python eval/test/scene_builder.py --write-public data/scenes --force || exit 1
ls -l data/scenes/*/
rm -rf checkpoints/neuraloc checkpoints/explicit_map checkpoints/descriptor_nn $T $H/runs
bash scripts/baseline.sh
bash scripts/method.sh
for L in 13 14; do
  for scene in $GYM_SCENES; do
    python method/neuraloc.py train --scene $scene --log2-hashmap-size $L --output $T/neuraloc_hash$L
  done
  python method/neuraloc.py submission --output $T/neuraloc_hash$L
done
for scene in $GYM_SCENES; do
  python baseline/explicit_map.py build --scene $scene --mode dual --dtype int8 --output $T/explicit_int8
done
python baseline/explicit_map.py submission --output $T/explicit_int8 --name explicit_int8
python $H/make_runs.py --calibration
python eval/train/evaluate.py --search-root $H/runs --output $H/calib_scores_train.json \
  --diagnostics-output $H/calib_diagnostics_train.json
python $H/rank.py $H/calib_scores_train.json $H/calib_diagnostics_train.json $H/calib_ranks_train.json
