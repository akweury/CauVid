#!/bin/bash
# (2026-12-03) 1. alarm_eval again with the recalibrated (Platt) former and rules: does the rules' calibration edge
# survive a temperature fit?  2. sparse rules on all heads, near copies skipped, >= 10 new val onsets, label-defining
# literals excluded and (for comparison) kept. Three jobs in parallel on three GPUs.
# Logs: logs/cs_alarm.log, logs/cs_sparse_<exclude|keep>.log; results: <output>/sumo_maps_v8/sync/<time>_alarm_eval,
# <time>_sparse_rules_exclude, <time>_sparse_rules_keep.
# Run from the repo root:  screen -dmS calsparse bash scripts/calib_sparse.sh [GPU_alarm] [GPU_excl] [GPU_keep]
G1=${1:-2}; G2=${2:-3}; G3=${3:-4}
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor"
mkdir -p logs
echo "[cs] start ($(date '+%F %T'))"
( ./run_roadpp_docker.sh --gpu "$G1" --alarm_eval -- $COMMON --ae_rules '*_wpworld' > logs/cs_alarm.log 2>&1 \
    && echo "[cs] alarm done ($(date '+%F %T'))" || echo "[cs] alarm FAILED, see logs/cs_alarm.log" ) &
# the second sparse job waits a little: both prepare the same test-data cache on a cold start
( ./run_roadpp_docker.sh --gpu "$G2" --sparse_rules -- $COMMON --sp_rules '*_wpworld' --sp_definitional exclude \
    > logs/cs_sparse_exclude.log 2>&1 && echo "[cs] sparse exclude done ($(date '+%F %T'))" \
    || echo "[cs] sparse exclude FAILED, see logs/cs_sparse_exclude.log" ) &
( sleep 60; ./run_roadpp_docker.sh --gpu "$G3" --sparse_rules -- $COMMON --sp_rules '*_wpworld' --sp_definitional keep \
    > logs/cs_sparse_keep.log 2>&1 && echo "[cs] sparse keep done ($(date '+%F %T'))" \
    || echo "[cs] sparse keep FAILED, see logs/cs_sparse_keep.log" ) &
wait
grep -A4 "^Recalibrated" logs/cs_alarm.log
for t in exclude keep; do echo "=== sparse $t ==="; grep "^Macro over" logs/cs_sparse_$t.log; done
