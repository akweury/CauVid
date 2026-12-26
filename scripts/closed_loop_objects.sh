#!/usr/bin/env bash
# (2026-12-24) Closed-loop pilot with an oncoming lane: object-centric goal learner (closed_loop_objects.py; pure Python,
# CPU only). Grid: N = 1/2/3 demos per demonstrator (no_brake / r3 / aeb) x DRAWS fresh demo + probe draws,
# with and without the lateral-relation atom (--no_lat ablation); every draw evaluated on the same EVAL held-out seeds
# in easy_onc and hard_onc; + baselines r3 / aeb / follow. Output $ROOT/CauVid_output/roadpp/closed_loop/sync/<time>_objects/
#   screen -dmS clo bash -c "bash scripts/closed_loop_objects.sh 2>&1 | tee logs/cl_objects.log; exec bash"
# (2026-12-25) PRESET=easy_plt: + 2 more cars ahead in the ego lane (platoon), eval easy_plt / hard_plt:
#   screen -dmS clp bash -c "PRESET=easy_plt bash scripts/closed_loop_objects.sh 2>&1 | tee logs/cl_plt.log; exec bash"
# then on the Mac: ./sync_results.sh -e closed_loop -s /storage-01/ml-jsha
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/storage-01/ml-jsha}
DRAWS=${DRAWS:-50}; EVAL=${EVAL:-300}; WORKERS=${WORKERS:-100}; DRIVES=${DRIVES:-5}; PRESET=${PRESET:-easy_onc}
STAMP=$(date '+%Y%m%d_%H%M')
O=$ROOT/CauVid_output/roadpp/closed_loop/sync/${STAMP}_objects_$PRESET
mkdir -p logs "$O"
log() { echo "[clo] $* ($(date '+%F %T'))"; }
log "objects grid (draws $DRAWS, drives $DRIVES, eval $EVAL) -> $O"
docker run --rm -v "$ROOT":"$ROOT" -v "$PWD":/w -w /w -e OMP_NUM_THREADS=1 cauvid-pipeline \
  python -m src.exp_roadpp.synth.sumo.closed_loop_objects --preset "$PRESET" --draws "$DRAWS" --drives "$DRIVES" \
  --eval "$EVAL" --workers "$WORKERS" --learn_grid 1 2 3 --out "$O" && log "done" || log "FAILED"
log "pull: ./sync_results.sh -e closed_loop -s $ROOT"
