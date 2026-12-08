#!/bin/bash
# Failure cases of the vehicle scenes (2026-12-08; the user: recall drops in normal traffic though the scripted
# scenes work - what is added there? visualise the failures of normal traffic, and some of lead + cross traffic).
# fail_viz on the latest scene run (scripts/scenes.sh; prim_rules.json with the per-onset alarms of R, R + timing and
# the GBM): per test onset its cause, group (R + timing hit / R early / R late / GBM only / both missed); per case
# keyframes 3 / 2 / 1 / 0.5 / 0 s before the onset (top view + camera view with the boxes), a timeline of the last
# 6 s (truth: time to the junction, speed; R / R+T / GBM alarms) and the candidate rules that held before it; an mp4.
#   bash scripts/fail_scenes.sh                 (CPU; scenes and min leads below)
#   RUNS="sumo_veh_l0:ml5" FV_NUM=6 bash scripts/fail_scenes.sh
# Output: <scene>/sync/<time>_fail_viz/fail_viz.md + cases/ (./sync_results.sh -e <scene>)
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
RUNS=${RUNS:-"sumo_veh_l0:ml0 sumo_veh_l0:ml5 sumo_leadcross_l0:ml5"}
FV_NUM=${FV_NUM:-4}
mkdir -p logs
for r in $RUNS; do
  E=${r%%:*}; T=${r##*:}
  P=$(ls -d $OUT_ROOT/$E/sync/*_scene_all 2>/dev/null | tail -1)/prim_rules_AV-Brake_$T.json
  [ -f "$P" ] || { echo "[fs] missing $P"; continue; }
  echo "[fs] $E $T: $P ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --fail_viz -- --exp $E --machine dgx-jing --fv_workers 8 --fv_prim "$P" \
      --fv_num $FV_NUM --fv_video True > logs/fs_${E}_$T.log 2>&1 || { echo "[fs] FAILED (logs/fs_${E}_$T.log)"; \
      tail -n 12 logs/fs_${E}_$T.log; continue; }
  grep -E "^\[FV\]" logs/fs_${E}_$T.log | tail -3
done
echo "[fs] done ($(date '+%F %T')); ./sync_results.sh -e sumo_veh_l0; ./sync_results.sh -e sumo_leadcross_l0"
