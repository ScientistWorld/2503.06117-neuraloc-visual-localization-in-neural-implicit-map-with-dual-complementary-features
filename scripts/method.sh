#!/bin/bash
# Train the paper's method (NeuraLoc) on every scene and register its maps.
#
# Usage: bash scripts/method.sh            (10,000 steps per scene, seed 0)
#        NEURALOC_STEPS=500 bash scripts/method.sh
set -e

cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

STEPS="${NEURALOC_STEPS:-10000}"
SEED="${NEURALOC_SEED:-0}"
OUT="${NEURALOC_OUTPUT:-checkpoints/neuraloc}"
for scene in ${GYM_SCENES:-room_a room_b room_c office_large}; do
  if [ -f "$OUT/maps/$scene/field.pt" ] && [ -z "${NEURALOC_FORCE:-}" ]; then
    echo "[method.sh] $OUT/maps/$scene exists, skipping (set NEURALOC_FORCE=1 to retrain)"
    continue
  fi
  python method/neuraloc.py train --scene "$scene" --steps "$STEPS" --seed "$SEED" --output "$OUT"
done
python method/neuraloc.py submission --output "$OUT"
