#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run empty_predictions_shortcut
