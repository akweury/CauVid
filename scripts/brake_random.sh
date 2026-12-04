#!/bin/bash
# Which ego brakes are random? (2026-12-04) Predictability ceiling per brake cause from the SUMO state (tier C,
# analysis only; `brake_random.py`) on L0s and L1, CPU only: a brake cause the full state cannot predict (AUC ~ 0.5)
# is chance (SUMO's dawdling expected: open road); one the state predicts but the atoms do not is a missing predicate
# (approach, red light expected). Also the background rate per minute of the random classes and the features that
# predict each cause.
# A machine with the atoms of both datasets (needs their split.json; felis after atoms_share.sh pull, or gallus):
#   screen -dmS brandom bash -c "bash scripts/brake_random.sh; exec bash"
# v2 (2026-12-04 evening): car following split from open road; state-matched AUC (moving frames of the cause's own
# state) and the within-video timing test; the stop-line distance of the open-road onsets (`brake_random.py`).
# Logs: logs/br_<ds>.log; summary: sumo_ped_l1/sync/<time>_brake_random_v2/summary.md (sync_results.sh -e sumo_ped_l1).
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs

one() {     # one <ds label> <exp>
  local ds=$1 exp=$2
  echo "[br] $ds ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --brake_random -- --exp "$exp" --machine dgx-jing > "logs/br_${ds}.log" 2>&1 \
    || echo "[br] $ds FAILED, see logs/br_${ds}.log"
}
one l0s sumo_ped_l0s &
one l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_brake_random_v2
mkdir -p "$OUT"
{
  echo "# Which ego brakes are random? v2: state-matched and within-video timing tests, L0s and L1"
  for ds in l0s l1; do
    f=$(grep -o "/storage-01/[^ ]*_brake_random/brake_random.md" "logs/br_${ds}.log" | tail -1)
    echo; echo "## $ds"; echo
    if [ -n "$f" ] && [ -f "$f" ]; then
      cp "$f" "$OUT/brake_random_${ds}.md"
      sed -n '/^## v2/,$p' "$f"; echo; echo "v1 (all negatives):"; sed -n '/^| cause/,/^$/p' "$f" | head -20
    else
      echo "missing (logs/br_${ds}.log)"; tail -n 5 "logs/br_${ds}.log"
    fi
  done
  echo
  echo "Rules (onset, test) explained share per cause, for comparison (unexplained_causes 13:39): L0s R1 0.96, red 0.94,"
  echo "approach straight 0.00, ped ahead (no R1) 0.00, open road 0.05; L1 R1 0.92, R3 0.82, red 0.33, approach straight"
  echo "0.10, ped ahead 0.04, open road 0.43 (rule x cause: mostly lead-brake / closing rules = car following)."
  echo "v1 (14:23 / 15:23): every cause 'predictable' vs all negatives (open road AUC 0.98-0.99; eligibility, not timing)."
} | tee "$OUT/summary.md"
echo "[br] all done ($(date '+%F %T')); summary: $OUT/summary.md"
