#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run explicit_map_shortcut
