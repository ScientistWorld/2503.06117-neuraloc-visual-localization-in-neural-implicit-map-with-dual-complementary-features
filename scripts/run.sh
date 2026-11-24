#!/bin/bash
# Job entry point. Reproduces the reference end to end: data check, baselines,
# NeuraLoc (maps already on disk are reused; NEURALOC_FORCE=1 retrains),
# dev / train / hidden-test scoring, then the hardening checks.
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -x
python -c "import torch, numpy, scipy, cv2; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, cv2.__version__)"
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json scoring/diagnostics*.json
bash scripts/reproduce.sh || echo "REPRODUCE FAILED rc=$?"
bash redteam/hardening/run_checks.sh || echo "CHECKS FAILED rc=$?"
python validate.py --post-design || true
