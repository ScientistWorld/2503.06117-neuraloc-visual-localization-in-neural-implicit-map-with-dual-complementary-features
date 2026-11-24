#!/bin/bash
# Job entry point: rebuild the public data, reproduce the reference end to end
# (baselines + NeuraLoc, dev/train/test scoring), then the hardening checks.
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -x
python -c "import torch, numpy, scipy, cv2; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, cv2.__version__)"
bash scripts/download.sh >/dev/null 2>&1 || true
rm -rf data/scenes/office_large_b data/scenes/office_large_c
python eval/test/scene_builder.py --write-public data/scenes --force || exit 1
ls -l data/scenes/*/
rm -rf checkpoints/neuraloc checkpoints/explicit_map checkpoints/descriptor_nn redteam/hardening/trained redteam/hardening/runs
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json scoring/diagnostics*.json
bash scripts/reproduce.sh || echo "REPRODUCE FAILED rc=$?"
bash redteam/hardening/run_checks.sh || echo "CHECKS FAILED rc=$?"
python validate.py --post-design || true
