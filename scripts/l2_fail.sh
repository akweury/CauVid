#!/bin/bash
# L2 failure cases by the rules themselves (2026-12-06; the user: visualise the failures again). prim_rules full (bk:
# right of way + the route's turn intent, the perception predicates and agent concepts of the last ped_l2) at W 5
# saves per test onset rule set R's alarms and the GBM's scores (onset_cases); fail_viz then groups the onsets by
# "R hit" / "R missed, GBM hit" / "both missed" per cause x junction control x route, and draws FV_NUM cases per
# (cause, group): keyframes + timeline (brake, R's alarms, GBM alarms and score, perception predicates, light box,
# must yield, turn next; truth time to the stop line) and an mp4. CPU only:
#   screen -dmS l2fail bash -c "bash scripts/l2_fail.sh; exec bash"
# Logs: logs/l2f_*.log; results: sumo_ped_l2/sync/<time>_fail_viz/ (sync_results.sh -e sumo_ped_l2)
FV_NUM=${FV_NUM:-3}
mkdir -p logs
INV=$(grep -o "spec /storage-01/[^ ]*/spec.json" logs/l2_concept_loop.log 2>/dev/null | tail -1 | cut -d' ' -f2)
AC=$(grep -o "spec /storage-01/[^ ]*/spec.json" logs/l2_agent_concepts.log 2>/dev/null | tail -1 | cut -d' ' -f2)
echo "[l2f] perception: ${INV:-none}; agent concepts: ${AC:-none} ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l2 --machine dgx-jing --pr_workers 16 --pr_bk True \
    ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} > logs/l2f_prim.log 2>&1 \
    || { echo "[l2f] prim_rules FAILED, see logs/l2f_prim.log"; exit 1; }
PJ=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" logs/l2f_prim.log | tail -1); PJ=${PJ%.md}.json
echo "[l2f] rules: $PJ ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --fail_viz -- --exp sumo_ped_l2 --machine dgx-jing --fv_workers 12 \
    --fv_spec "$INV" --fv_prim "$PJ" --fv_num "$FV_NUM" --fv_video True > logs/l2f_viz.log 2>&1 \
    || echo "[l2f] fail_viz FAILED, see logs/l2f_viz.log"
grep -E "^\| [a-zA-Z]|^\[FV\]" logs/l2f_viz.log | head -40
echo "[l2f] all done ($(date '+%F %T'))"
