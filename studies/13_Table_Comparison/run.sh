#!/bin/bash
# The one-shot test, one process at a time. Restarting skips finished files.
set -e
cd "$(dirname "$0")"
PY=/Users/kavyawadhwa/Anaconda/anaconda3/envs/openmc/bin/python
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
step() { echo "=== $(date '+%H:%M:%S') $*"; }
step generate;  $PY -B -W ignore run_test.py generate
step reference; $PY -B -W ignore run_test.py reference
for m in "network" "plain table" "step table" "interpolated table"; do step "$m"; $PY -B -W ignore run_test.py models --model "$m"; done
step analyse;   $PY -B analyse.py --set test
step done
