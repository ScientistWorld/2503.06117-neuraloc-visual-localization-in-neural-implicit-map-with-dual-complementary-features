#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run selective_frames_shortcut
