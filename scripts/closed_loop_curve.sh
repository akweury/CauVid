#!/usr/bin/env bash
# (2026-12-29) Learning curve of the learned baselines (closed_loop_learned.py): critic / fqi with 10 / 100 / 1000
# random drives (+ the same demos), DRAWS draws, eval on PRESET and its hard version. Shows how many drives a
# black-box learner needs to reach what the rule learner reaches with ~10.
#   screen -dmS clv bash -c "PRESET=easy_cut bash scripts/closed_loop_curve.sh 2>&1 | tee logs/cl_curve.log; exec bash"
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/storage-01/ml-jsha}
DRAWS=${DRAWS:-10}; EVAL=${EVAL:-300}; WORKERS=${WORKERS:-60}; PRESET=${PRESET:-easy_cut}; NOISE=${NOISE:-none}
CURVE=${CURVE:-10 100 1000}; NAMES=${NAMES:-critic fqi iql}
STAMP=$(date '+%Y%m%d_%H%M')
O=$ROOT/CauVid_output/roadpp/closed_loop/sync/${STAMP}_curve_${PRESET}_noise$NOISE
mkdir -p logs "$O"
log() { echo "[clv] $* ($(date '+%F %T'))"; }
log "learning curve ($NAMES; drives $CURVE; draws $DRAWS; eval $EVAL) -> $O"
source scripts/hw_pylib.sh
docker run --rm -v "$ROOT":"$ROOT" -v "$PWD":/w -w /w -e OMP_NUM_THREADS=1 $HWENV cauvid-pipeline \
  python -m src.exp_roadpp.synth.sumo.closed_loop_learned --preset "$PRESET" --draws "$DRAWS" --eval "$EVAL" \
  --workers "$WORKERS" --curve $CURVE --names $NAMES --noise "$NOISE" --out "$O" && log "done" || log "FAILED"
log "pull: ./sync_results.sh -e closed_loop -s $ROOT"
