#!/bin/bash
set -euo pipefail
cd /home/user
python -u redteam/audit.py run missing_artifact_shortcut
