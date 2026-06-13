#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <1 MB
#
set -e

cd /home/user

mkdir -p data/downloads data/scenes

# The scaled benchmark is generated procedurally from source code in data/.
# No external downloads are required for this reproduction.
if [ ! -f data/scenes/synthetic_room0/scene.json ]; then
  python data/synthetic_scene.py --output data/scenes/synthetic_room0
fi
