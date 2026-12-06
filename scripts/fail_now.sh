#!/bin/bash
# The current failures (2026-12-06): L2 AV-Brake, the rules of prim_rules p6 (closing speed / TTC / lead, nav bk;
# the run of scripts/tm_rules.sh, 20261206-175250). Groups by the rules R alone: R hit / R early (an alarm 2-6 s before,
# none in the last 2 s) / R late (a rule holds only after the onset) / R missed, GBM hit / both missed; FV_NUM cases per
# (cause, group), failures only. Timeline: R, R + GBM timing corrector, GBM alarms, the literals of the rules that
# alarmed (one colour per rule), light box, must yield, turn next; curves: s to the stop line, speed, GBM score, the
# TTC to the lead (truth, and perceived from the box depth = veh.lead, p6). Keyframes + an mp4 per case.
#   screen -dmS failnow bash -c "bash scripts/fail_now.sh; exec bash"
# Results: sumo_ped_l2/sync/<time>_fail_viz/ (./sync_results.sh -e sumo_ped_l2)
FV_NUM=${FV_NUM:-3}
PRIM=${PRIM:-/storage-01/ml-jsha/CauVid_output/roadpp/sumo_ped_l2/sync/20261206-175250_tm_rules_all/prim_rules_l2_brake.json}
mkdir -p logs
[ -f "$PRIM" ] || { echo "[fn] missing $PRIM"; exit 1; }
echo "[fn] start ($(date '+%F %T')); $PRIM"
./run_roadpp_docker.sh --gpu none --fail_viz -- --exp sumo_ped_l2 --machine dgx-jing --fv_workers 10 \
    --fv_prim "$PRIM" --fv_num "$FV_NUM" --fv_video True > logs/fn_viz.log 2>&1 \
    || echo "[fn] fail_viz FAILED, see logs/fn_viz.log"
grep -E "^\| [a-zA-Z]|^\[FV\]" logs/fn_viz.log | head -45
echo "[fn] done ($(date '+%F %T'))"
