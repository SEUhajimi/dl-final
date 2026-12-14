#!/bin/bash
# Overnight queue: tuning on val -> method comparison -> controlled sweeps.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY run.py E4
$PY select_e4.py
$PY run.py E3
$PY run.py E1
$PY run.py E2
$PY run.py E5
echo QUEUE_FINISHED
