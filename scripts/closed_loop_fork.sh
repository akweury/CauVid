#!/usr/bin/env bash
# (2026-12-30) Counterfactual fork tests (closed_loop_fork.py): are the policies' causes confirmed by outcomes alone?
# A verdict vs outcome (hold my speed -> hit j?), B reason necessity at brakes (hide j -> brake gone? -> hit j?),
# C reliance on non-causes. Rules + learned baselines on the same data, DRAWS draws, EVAL fresh seeds,
# PRESET and its hard version; --check asserts that a fork changing nothing reproduces the run.
#   screen -dmS clf bash -c "PRESET=easy_cut bash scripts/closed_loop_fork.sh > logs/cl_fork.log 2>&1; exec bash"
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/storage-01/ml-jsha}
DRAWS=${DRAWS:-10}; EVAL=${EVAL:-50}; WORKERS=${WORKERS:-100}; PRESET=${PRESET:-easy_cut}; NOISE=${NOISE:-none}
LEARNED=${LEARNED:-bc_gbm bc_filt critic fqi iql}
STAMP=$(date '+%Y%m%d_%H%M')
O=$ROOT/CauVid_output/roadpp/closed_loop/sync/${STAMP}_fork_${PRESET}_noise$NOISE
mkdir -p logs "$O"
log() { echo "[clf] $* ($(date '+%F %T'))"; }
log "fork tests (draws $DRAWS, eval $EVAL, learned $LEARNED) -> $O"
source scripts/hw_pylib.sh
docker run --rm -v "$ROOT":"$ROOT" -v "$PWD":/w -w /w -e OMP_NUM_THREADS=1 $HWENV cauvid-pipeline \
  python -m src.exp_roadpp.synth.sumo.closed_loop_fork --preset "$PRESET" --draws "$DRAWS" --eval "$EVAL" \
  --workers "$WORKERS" --noise "$NOISE" --learned $LEARNED --check --out "$O" && log "done" || log "FAILED"
log "pull: ./sync_results.sh -e closed_loop -s $ROOT"
