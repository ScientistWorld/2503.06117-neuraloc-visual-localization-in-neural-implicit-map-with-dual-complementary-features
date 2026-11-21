#!/bin/bash
# Standard evaluation entry point (development queries).
#
# Scores every method directory under checkpoints/ through its submission.json
# on the public validation queries and writes scoring/scores.json. Each method
# directory must contain:
#   submission.json  {"localize_command": [...], "maps": {"<scene>": "<relative map dir>"}}
# The evaluator runs  <localize_command> --map <copy of map dir> --queries <npz> --output <json>
# and expects {"poses": {"<query name>": 4x4 world-to-camera matrix}}.
# Map directory sizes are measured by the evaluator. Code lives only in eval/.
#
# Usage: bash scripts/evaluate.sh
set -e

cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --search-root checkpoints --output scoring/scores.json --diagnostics-output scoring/diagnostics.json
