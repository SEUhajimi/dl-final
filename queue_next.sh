#!/bin/bash
# Remaining experiments (resume point after the Dec 14 pause). Finished groups are skipped automatically.
# MPS:  E1 -> E2 (d128_L2 only remains) -> E6 -> E5     CPU (in parallel): E4b -> E4c
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
(OMP_NUM_THREADS=4 $PY run.py E4b E4c --device cpu > logs/cpu_next.out 2>&1; echo CPU_FINISHED >> logs/cpu_next.out) &
$PY run.py E1 E2 E6 E5
wait
echo QUEUE_FINISHED
