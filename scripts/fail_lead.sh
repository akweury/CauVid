#!/bin/bash
# Failures with a minimum warning time (2026-12-06; the user agreed: a 0.1 s "hit" is no prediction; and show which
# candidate rules held before a missed onset). L2 AV-Brake:
#   1 prim_rules (p6, timing corrector + timing rules) with --pr_min_lead 5: an alarm detects an onset only if it comes
#     >= 0.5 s before it (the last 0.5 s are ignored, for the rules, the GBM and every baseline alike); per missed
#     onset the candidate rules of the beam search that held in [o - 2 s, o - 0.5 s] with why each was dropped
#   2 fail_viz on it (failures of the final system R + timing corrector; the candidates listed under every case)
#   screen -dmS faillead bash -c "bash scripts/fail_lead.sh; exec bash"
# Results: sumo_ped_l2/sync/<time>_prim_rules_bk_ml5/ and <time>_fail_viz/ (./sync_results.sh -e sumo_ped_l2)
FV_NUM=${FV_NUM:-3}
MIN_LEAD=${MIN_LEAD:-5}
mkdir -p logs
echo "[fl] rules, min lead $MIN_LEAD frames ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l2 --machine dgx-jing --pr_workers 12 \
    --pr_timing True --pr_scorecard False --pr_min_lead "$MIN_LEAD" > logs/fl_prim.log 2>&1 \
    || { echo "[fl] prim_rules FAILED, see logs/fl_prim.log"; exit 1; }
p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" logs/fl_prim.log | tail -1)
grep -E "^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R" "$p"
sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
sed -n '/^### Timing rules/,/^| cause/p' "$p" | grep -E "^\| R "
echo "before (no min lead, recall R / R + GBM corrector / GBM): 0.752 / 0.789 / 0.932"
echo "[fl] failure cases ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --fail_viz -- --exp sumo_ped_l2 --machine dgx-jing --fv_workers 10 \
    --fv_prim "${p%.md}.json" --fv_num "$FV_NUM" --fv_video True > logs/fl_viz.log 2>&1 \
    || echo "[fl] fail_viz FAILED, see logs/fl_viz.log"
grep -E "^\| [a-zA-Z]|^\[FV\]" logs/fl_viz.log | head -45
echo "[fl] done ($(date '+%F %T'))"
