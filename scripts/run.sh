#!/bin/bash
# Job entry point: reproduce the reference end to end (data check, baselines,
# NeuraLoc training when no maps exist -- NEURALOC_FORCE=1 retrains --, dev /
# train / hidden-test scoring), re-score the saved hardening-variant
# diagnostics with the current evaluators, and validate.
# Full re-evaluation of every variant and shortcut: bash redteam/hardening/run_checks.sh
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -x
python -c "import torch, numpy, scipy, cv2; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, cv2.__version__)"
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json scoring/diagnostics*.json
bash scripts/reproduce.sh || echo "REPRODUCE FAILED rc=$?"
python redteam/hardening/rescore.py
python redteam/hardening/rank.py redteam/hardening/scores_test_variants.json redteam/hardening/diagnostics_test_variants.json redteam/hardening/ranks_test.json
python redteam/hardening/rank.py redteam/hardening/scores_train_variants.json redteam/hardening/diagnostics_train_variants.json redteam/hardening/ranks_train.json
python validate.py --post-design || true
