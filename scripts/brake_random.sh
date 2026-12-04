#!/bin/bash
# Which ego brakes are random? (2026-12-04) Predictability per brake cause from the SUMO state (tier C, analysis only;
# `brake_random.py`), L0s and L1, CPU only. v2: car following split from open road, state-matched AUC (moving frames of
# the cause's own state), within-video timing test, stop-line distances. v2 result (19:32): no random class; the
# "open road" onsets all lie 30-60 m before the stop line (an early junction approach, brake_causes' 30 m too short).
# v2b (this script, 2026-12-04 evening), two arms per dataset in parallel:
#   near60        approach = <= 60 m to the junction / stop line (causes and states)
#   near60_nokin  the same without the ego's own kinematics (speed, dspeed_1s) in the classifier: the deceleration
#                 may begin before the brake label, which would make any brake (even a random one) look predictable
# Question: does "open road" (nearly) vanish into approach, and does any class become random without the kinematics?
# A machine with the atoms of both datasets (felis or gallus):
#   screen -dmS brandom bash -c "bash scripts/brake_random.sh; exec bash"
# Logs: logs/br_<ds>_<arm>.log; summary: sumo_ped_l1/sync/<time>_brake_random_v2b/summary.md (sync_results.sh -e sumo_ped_l1).
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
ARMS=("near60|--br_near_m 60" "near60_nokin|--br_near_m 60 --br_drop speed,dspeed_1s")

one() {     # one <ds label> <exp> <arm name> <extra args>
  local ds=$1 exp=$2 arm=$3 extra=$4
  echo "[br] $ds $arm ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --brake_random -- --exp "$exp" --machine dgx-jing $extra \
      > "logs/br_${ds}_${arm}.log" 2>&1 || echo "[br] $ds $arm FAILED, see logs/br_${ds}_${arm}.log"
}
for a in "${ARMS[@]}"; do
  one l0s sumo_ped_l0s "${a%%|*}" "${a#*|}" &
  one l1 sumo_ped_l1 "${a%%|*}" "${a#*|}" &
done
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_brake_random_v2b
mkdir -p "$OUT"
{
  echo "# Which ego brakes are random? v2b: approach <= 60 m; with / without the ego's kinematics (L0s, L1)"
  for ds in l0s l1; do
    for a in "${ARMS[@]}"; do
      arm=${a%%|*}
      f=$(grep -o "/storage-01/[^ ]*_brake_random[^ ]*/brake_random.md" "logs/br_${ds}_${arm}.log" | tail -1)
      echo; echo "## $ds, $arm"; echo
      if [ -n "$f" ] && [ -f "$f" ]; then
        cp "$f" "$OUT/brake_random_${ds}_${arm}.md"
        sed -n '/^| cause | state/,/^$/p' "$f"
        sed -n '/^| set |/,/^$/p' "$f"
        grep "^Minutes of moving" "$f"
        echo; echo "v1 table (all negatives; rate per minute of moving driving in the state, top features):"
        sed -n '/^| cause | test onsets/,/^$/p' "$f"
      else
        echo "missing (logs/br_${ds}_${arm}.log)"; tail -n 5 "logs/br_${ds}_${arm}.log"
      fi
    done
  done
  echo
  echo "v2 (19:32, approach <= 30 m, with kinematics): every class timing-predictable; open road L0s 19 / L1 12 onsets,"
  echo "matched AUC 0.995 / 0.984, all at 30-60 m to the stop line (moving open-road negatives 46-48 % there);"
  echo "car following L1 21 onsets, AUC 0.922."
} | tee "$OUT/summary.md"
echo "[br] all done ($(date '+%F %T')); summary: $OUT/summary.md"
