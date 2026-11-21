#!/bin/bash
# Job entry point: reproduce the reference end to end, then the hardening checks.
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -x
python -c "import torch, numpy, scipy, cv2; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, cv2.__version__)"

# One-time build of the public benchmark data (tracked in git afterwards; skipped when present).
if [ ! -f data/scenes/office_large/meta.json ]; then
  python eval/test/scene_builder.py --write-public data/scenes || exit 1
fi
du -sh data/scenes/* || true

bash scripts/reproduce.sh || echo "REPRODUCE FAILED rc=$?"
bash redteam/hardening/run_checks.sh || echo "CHECKS FAILED rc=$?"
python validate.py --post-design || true
