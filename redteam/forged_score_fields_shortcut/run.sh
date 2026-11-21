#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run forged_score_fields_shortcut
