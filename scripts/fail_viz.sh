#!/bin/bash
# Failure cases of the junction-approach brakes as images (2026-12-05, `fail_viz.py`, CPU, L0s and L1 in parallel).
# Per test onset: cause, junction control, main / side road, whether the perception predicate (inv1:t_junction<2 of
# the last bk_split, logs/bk_<ds>_cp.log) fired in the 3 s before; counts per cause x control x road; up to FV_NUM
# cases per group as one image each: keyframes 3 / 2 / 1 / 0.5 / 0 s before the onset (top view + camera view with the
# GT boxes; truth and predicates under the title, red = false) and a 6 s timeline. FV_VIDEO=True adds an mp4 per case.
# A machine with the SUMO datasets (gt, meta/world, meta/maps.json, sumo nets); run scripts/bk_split.sh first (felis):
#   screen -dmS failviz bash -c "bash scripts/fail_viz.sh; exec bash"
# Logs: logs/fv_<ds>.log; results: <exp>/sync/<time>_fail_viz/fail_viz.md + cases/*.png (sync_results.sh -e <exp>).
FV_NUM=${FV_NUM:-3}
FV_VIDEO=${FV_VIDEO:-False}
mkdir -p logs
one() {     # one <ds label> <exp>
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  echo "[fv] $1 spec ${spec:-none} ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --fail_viz -- --exp "$2" --machine dgx-jing --fv_workers 12 \
      --fv_spec "$spec" --fv_num "$FV_NUM" --fv_video "$FV_VIDEO" > "logs/fv_$1.log" 2>&1 \
      || echo "[fv] $1 FAILED, see logs/fv_$1.log"
  grep -E "^\| (approach|pedestrian ahead|red)|^\[FV\]" "logs/fv_$1.log"
  echo "[fv] $1 done ($(date '+%F %T'))"
}
one l0s sumo_ped_l0s &
sleep 3
one l1 sumo_ped_l1 &
wait
echo "[fv] all done: sync sumo_ped_l0s and sumo_ped_l1 (*_fail_viz/)"
