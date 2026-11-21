#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run discard_model_shortcut
