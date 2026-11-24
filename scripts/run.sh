#!/bin/bash
# Job entry point (calibration pass): rebuild the benchmark data with the
# large-scene candidates and score NeuraLoc variants / baselines on the dev slice.
set -u
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
bash redteam/hardening/calibrate.sh
