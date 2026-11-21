#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run negative_resources_shortcut
