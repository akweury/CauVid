#!/usr/bin/env bash
# (2026-12-23) Closed-loop pilot, pure-lead env (src/exp_roadpp/synth/sumo/closed_loop.py, closed_loop_learn.py; pure
# Python, CPU only, no SUMO). Writes to $ROOT/CauVid_output/roadpp/closed_loop/sync/<time>_<name>/:
#   base_easy / base_hard   the baselines on 300 paired seeds + episode plots
#   learn_easy              learn from N = 1/3/5 demo videos (demonstrator r3), k = 0/1/3/5 test drives, 20 draws of
#                           the demos, 200 held-out seeds; + GBM component swap (k = 0)
#   screen -dmS cl bash -c "bash scripts/closed_loop_pilot.sh 2>&1 | tee logs/closed_loop_pilot.log; exec bash"
# then on the Mac: ./sync_results.sh -e closed_loop -s /storage-01/ml-jsha
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/storage-01/ml-jsha}
DRAWS=${DRAWS:-20}; EVAL=${EVAL:-200}; WORKERS=${WORKERS:-20}
STAMP=$(date '+%Y%m%d_%H%M')
SYNC=$ROOT/CauVid_output/roadpp/closed_loop/sync
mkdir -p logs "$SYNC"
log() { echo "[cl] $* ($(date '+%F %T'))"; }
py() { docker run --rm -v "$ROOT":"$ROOT" -v "$PWD":/w -w /w -e OMP_NUM_THREADS=1 cauvid-pipeline python "$@"; }
for P in easy hard; do
  O=$SYNC/${STAMP}_base_$P
  log "baselines $P -> $O"
  py -m src.exp_roadpp.synth.sumo.closed_loop --episodes 300 --plot 4 --preset $P --out "$O" || log "base $P FAILED"
done
O=$SYNC/${STAMP}_learn_easy
log "learning (draws $DRAWS, eval $EVAL) -> $O"
py -m src.exp_roadpp.synth.sumo.closed_loop_learn --out "$O" --draws "$DRAWS" --eval "$EVAL" --workers "$WORKERS" \
  --preset easy && log "done" || log "learn FAILED"
log "pull: ./sync_results.sh -e closed_loop -s $ROOT"
