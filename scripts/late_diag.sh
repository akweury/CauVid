#!/bin/bash
# Why do the rules alarm too late for junction brakes when a lead vehicle is there? (2026-12-07) Junction brake
# onsets of the lead scene detected / missed by R + timing (min lead 0.5 s, children 150) vs the ego-alone scene:
# SUMO truth over the 4 s before the onset (ego speed / acceleration, time / distance to the stop line, required
# deceleration, the lead's gap / time headway / speed) and when R / R + timing / GBM first alarm.
#   bash scripts/late_diag.sh            (CPU, a few minutes)
# Output: sumo_lead_l0/sync/<time>_late_diag/late_diag.md + trajectories.png (./sync_results.sh -e sumo_lead_l0)
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
MB=${MB:-$(ls -d $OUT_ROOT/sumo_lead_l0/sync/*_main_budgets | tail -1)}
mkdir -p logs
./run_roadpp_docker.sh --gpu none --late_diag -- --exp sumo_lead_l0 --machine dgx-jing \
    --ld_prim $MB/prim_rules_sumo_lead_l0_c150_ml5.json --ld_ref_exp sumo_ego_l0 \
    --ld_ref_prim $MB/prim_rules_sumo_ego_l0_c150_ml5.json > logs/late_diag.log 2>&1 \
    || { echo "[ld] FAILED (logs/late_diag.log)"; tail -n 15 logs/late_diag.log; exit 1; }
f=$(grep -oE "/storage-01/[^ ]*late_diag.md" logs/late_diag.log | tail -1)
sed -n '/^## When do/,/^## The missed/p' "$f" | grep -E "^\|"
grep -E "^\| (speed|ego_acc|t_junction|to_junction|a_req_stop|t_lead|lead_gap) " "$f"
echo "[ld] done: $f (./sync_results.sh -e sumo_lead_l0)"
