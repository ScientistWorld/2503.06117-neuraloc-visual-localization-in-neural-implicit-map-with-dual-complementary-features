#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

STEPS="${NEURALOC_STEPS:-1500}"
python data/synthetic_scene.py --output data/scenes/synthetic_room0
if [ ! -f checkpoints/descriptor_only/predictions.json ]; then
  bash scripts/baseline.sh
fi
python method/neuraloc.py train \
  --data data/scenes/synthetic_room0 \
  --output checkpoints/neuraloc_synthetic \
  --steps "$STEPS"
python method/neuraloc.py localize \
  --data data/scenes/synthetic_room0 \
  --checkpoint checkpoints/neuraloc_synthetic/neuraloc_field.pt \
  --output checkpoints/neuraloc_synthetic
bash scripts/evaluate.sh checkpoints/descriptor_only checkpoints/neuraloc_synthetic
