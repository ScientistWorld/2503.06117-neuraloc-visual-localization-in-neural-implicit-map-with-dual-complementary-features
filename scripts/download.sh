#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB (no external artifacts)
# Estimated disk usage: ~45 MB (benchmark data, tracked in git under data/scenes)
#
# This benchmark uses procedurally generated indoor scenes. The public part of
# the data (posed RGB-D mapping views with extracted 2D keypoint descriptors and
# contextual features, plus public validation queries) is authored by this
# repository and committed under data/scenes/<scene>/. No dataset, pretrained
# feature extractor or model weights are fetched from external sources, so this
# script only creates the expected directories and verifies the tracked files.
# It is idempotent.
set -e

cd /home/user

# Undo an interrupted evaluation that withheld the training data.
if [ ! -d data/scenes ] && [ -d data/.scenes_withheld ]; then
  mv data/.scenes_withheld data/scenes
fi
mkdir -p data/downloads data/scenes

missing=0
for scene in ${GYM_SCENES:-room_a room_b room_c office_large}; do
  for f in train_views.npz val_queries.npz meta.json; do
    if [ ! -f "data/scenes/${scene}/${f}" ]; then
      echo "missing data/scenes/${scene}/${f} (restore it with: git checkout -- data/scenes)" >&2
      missing=1
    fi
  done
done
exit $missing
