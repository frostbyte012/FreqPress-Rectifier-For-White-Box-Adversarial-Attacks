#!/bin/bash
# Run a list of revision experiments in order on one GPU, detached from the terminal.
# Usage: launch.sh GPU NAME "x01 --models a b" "x03 --models c" ...
# Finished results are skipped, so a queue can be started again after a stop.
set -u
GPU=$1; NAME=$2; shift 2
ROOT=${FREQPRESS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/freqpress_data}
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/$NAME.log"
cd "$(dirname "$0")/.."
export HF_HOME=$ROOT/hf TORCH_HOME=$ROOT/torch HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$GPU
QUEUE=$(printf '%q ' "$@")
setsid nohup bash -c '
  failed=0
  for job in "$@"; do
    # A shared GPU can run out of memory; finished results are skipped, so a retry resumes where it stopped.
    for attempt in 1 2 3; do
      echo "=== $(date "+%F %T") START $job attempt=$attempt"
      nice -n 5 python3 -W ignore -m ${FREQPRESS_MODULE:-revision_eval.run} $job; code=$?
      echo "=== $(date "+%F %T") END $job exit=$code"
      [ $code -eq 0 ] && break
      sleep 900
    done
    [ $code -eq 0 ] || failed=$((failed + 1))
  done
  echo "=== $(date "+%F %T") QUEUE DONE failed=$failed"
' _ "$@" >>"$LOG" 2>&1 < /dev/null &
echo "$NAME on GPU $GPU, pid $!, log $LOG"
