#!/usr/bin/env bash
# (2026-12-24) Closed-loop pilot with an oncoming lane: object-centric goal learner (closed_loop_objects.py; pure Python,
# CPU only). Grid: N = 1/2/3 demos per demonstrator (no_brake / r3 / aeb) x DRAWS fresh demo + probe draws,
# with and without the lateral-relation atom (--no_lat ablation); every draw evaluated on the same EVAL held-out seeds
# in easy_onc and hard_onc; + baselines r3 / aeb / follow. Output $ROOT/CauVid_output/roadpp/closed_loop/sync/<time>_objects/
#   screen -dmS clo bash -c "bash scripts/closed_loop_objects.sh 2>&1 | tee logs/cl_objects.log; exec bash"
# (2026-12-25) PRESET=easy_plt: + 2 more cars ahead in the ego lane (platoon), eval easy_plt / hard_plt:
#   screen -dmS clp bash -c "PRESET=easy_plt bash scripts/closed_loop_objects.sh 2>&1 | tee logs/cl_plt.log; exec bash"
# (2026-12-29) PRESET=easy_cut (cut-ins from an adjacent lane), NOISE=none|low|high (perception noise on what the
# policies / the learner see), LEARNED="bc_gbm bc_mlp bc_tree bc_filt critic fqi iql" (learned baselines on the same demos
# + drives, per draw; LEARNED=none to skip). Hand controllers: privileged r3/aeb/follow + perception-selected *_p.
#   screen -dmS clc bash -c "PRESET=easy_cut bash scripts/closed_loop_objects.sh 2>&1 | tee logs/cl_cut.log; exec bash"
# then on the Mac: ./sync_results.sh -e closed_loop -s /storage-01/ml-jsha
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/storage-01/ml-jsha}
DRAWS=${DRAWS:-50}; EVAL=${EVAL:-300}; WORKERS=${WORKERS:-100}; DRIVES=${DRIVES:-5}; PRESET=${PRESET:-easy_onc}
NOISE=${NOISE:-none}; LEARNED=${LEARNED:-bc_gbm bc_mlp bc_tree bc_filt critic fqi iql}
# (2027-01-02) LEARN_GRID="1 2 3" (demo sets per demonstrator), NOLAT=0 skips the no_lat ablation cells
LEARN_GRID=${LEARN_GRID:-1 2 3}; NOLAT=${NOLAT:-1}; XARGS=""; [ "$NOLAT" = 0 ] && XARGS="--skip_no_lat"
HAND=${HAND:-1}; [ "$HAND" = 0 ] && XARGS="$XARGS --no_hand"     # HAND=0: skip the (serial) hand controllers
STAMP=$(date '+%Y%m%d_%H%M')
O=$ROOT/CauVid_output/roadpp/closed_loop/sync/${STAMP}_objects_${PRESET}_noise$NOISE
mkdir -p logs "$O"
log() { echo "[clo] $* ($(date '+%F %T'))"; }
log "objects grid (draws $DRAWS, drives $DRIVES, eval $EVAL) -> $O"
source scripts/hw_pylib.sh
docker run --rm -v "$ROOT":"$ROOT" -v "$PWD":/w -w /w -e OMP_NUM_THREADS=1 $HWENV cauvid-pipeline \
  python -m src.exp_roadpp.synth.sumo.closed_loop_objects --preset "$PRESET" --draws "$DRAWS" --drives "$DRIVES" \
  --eval "$EVAL" --workers "$WORKERS" --learn_grid $LEARN_GRID --noise "$NOISE" --learned $LEARNED --out "$O" $XARGS \
  && log "done" || log "FAILED"
log "pull: ./sync_results.sh -e closed_loop -s $ROOT"
