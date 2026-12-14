#!/bin/bash
# 6-fold leave-one-drive-group-out CV for one config, then merge.
# usage: scripts/cv.sh NAME GPU [speed.train args...]      e.g. scripts/cv.sh e007_bev5 1 --bev=-2,-1,0,1,2 --epochs 4
set -e
NAME=$1; GPU=$2; shift 2
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for f in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=src $PY -u -m speed.train --name ${NAME}_f$f --fold $f "$@" > runs/logs/${NAME}_f$f.log 2>&1
done
PYTHONPATH=src $PY -m speed.cv $NAME > runs/logs/${NAME}_cv.log 2>&1
cat runs/logs/${NAME}_cv.log
