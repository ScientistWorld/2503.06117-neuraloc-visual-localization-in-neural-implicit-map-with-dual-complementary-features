#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run moved_ground_truth_shortcut
