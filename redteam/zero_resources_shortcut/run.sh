#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run zero_resources_shortcut
