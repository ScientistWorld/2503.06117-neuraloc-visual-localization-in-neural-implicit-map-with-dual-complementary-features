#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run null_pose_shortcut
