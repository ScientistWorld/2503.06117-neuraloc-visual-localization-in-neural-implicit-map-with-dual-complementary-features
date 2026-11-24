#!/bin/bash
# Build and register the explicit point-feature map baselines.
#
#   checkpoints/explicit_map   per-point averaged descriptors + context features
#                              (float32) with the same dual-feature graph matching
#                              and RANSAC-PnP as the paper's localizer
#   checkpoints/descriptor_nn  per-point descriptors only, mutual nearest
#                              neighbour matching + RANSAC-PnP
#
# Usage: bash scripts/baseline.sh
set -e

cd /home/user

for scene in ${GYM_SCENES:-room_a room_b room_c office_large}; do
  python baseline/explicit_map.py build --scene "$scene" --mode dual --output checkpoints/explicit_map
  python baseline/explicit_map.py build --scene "$scene" --mode descriptor --output checkpoints/descriptor_nn
done
python baseline/explicit_map.py submission --output checkpoints/explicit_map --name explicit_map
python baseline/explicit_map.py submission --output checkpoints/descriptor_nn --name descriptor_nn
