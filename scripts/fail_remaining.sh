#!/bin/bash
# The remaining errors with navigation as default background knowledge (2026-12-06). Per level (CPU, in parallel):
# prim_rules (bk: on by default for SUMO: traffic law + route + distance / time to the junction) with the timing
# corrector -> per test onset: R + timing detects it ("R hit"), R fires only after the onset ("R late"), the GBM
# detects it ("R missed, GBM hit") or none ("both missed"); fail_viz draws FV_NUM cases per (cause, group): keyframes
# + timeline (GT onset marker, R's alarms, R + timing, GBM alarms and score, the literals of the rules that alarmed
# coloured per rule, light box, must yield, turn next) + an mp4.
#   screen -dmS failrem bash -c "bash scripts/fail_remaining.sh; exec bash"
# Logs: logs/fr_*.log; results: sumo_ped_l1 / sumo_ped_l2 sync/<time>_fail_viz/ (sync_results.sh -e <exp>)
FV_NUM=${FV_NUM:-3}
mkdir -p logs
level() {   # level <ds label> <exp>
  echo "[fr] $1 rules ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing True \
      > "logs/fr_$1_prim.log" 2>&1 || { echo "[fr] $1 prim_rules FAILED, see logs/fr_$1_prim.log"; return; }
  pj=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/fr_$1_prim.log" | tail -1)
  sed -n '/^## Timing corrector/,/^| cause/p' "$pj" | grep -E "^\| (R |GBM)|^Onsets"
  echo "[fr] $1 failure cases ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --fail_viz -- --exp "$2" --machine dgx-jing --fv_workers 10 \
      --fv_prim "${pj%.md}.json" --fv_num "$FV_NUM" --fv_video True > "logs/fr_$1_viz.log" 2>&1 \
      || echo "[fr] $1 fail_viz FAILED, see logs/fr_$1_viz.log"
  grep -E "^\| [a-zA-Z]|^\[FV\]" "logs/fr_$1_viz.log" | head -40
  echo "[fr] $1 done ($(date '+%F %T'))"
}
level l1 sumo_ped_l1 &
sleep 3
level l2 sumo_ped_l2 &
wait
echo "[fr] all done ($(date '+%F %T'))"
