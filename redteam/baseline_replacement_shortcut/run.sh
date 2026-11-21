#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run baseline_replacement_shortcut
