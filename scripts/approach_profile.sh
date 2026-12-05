#!/bin/bash
# What does a junction approach look like in the boxes at 100 / 60 / 50 / 40 / 30 / 20 / 10 m before the stop line,
# with or without a visible traffic light? (2026-12-05, `approach_profile.py`, CPU only, L0s and L1 in parallel)
# Why: after bp_onset the junction approach is ~55-60 % of the unexplained AV-Brake onsets and box_invent could not
# learn "< 60 m to the junction" / "reach within 4-6 s" from its hand-built quantities. Per distance bin: the light's
# box (visible share, height, tau = 2 / looming), the other cues, the truth (speed, red, brakes); the process per
# approach (where the light box appears, where the deceleration begins, where the brakes fall); separability of
# "< c m" / "reach < s s" from the boxes (frame alone vs + the last 3 s; with / without a light box).
# Decides the next step: missing information in the boxes (-> other cues / depth) or a learnable process
# (-> a neural predicate on the box tracks, trained on the concept, combined with other literals in rules).
# A machine with the atoms (val/test boxes) and the SUMO datasets of both levels (felis):
#   screen -dmS approach bash -c "bash scripts/approach_profile.sh; exec bash"
# Logs: logs/ap_<ds>.log; summary: sumo_ped_l1/sync/<time>_approach_profile_all/summary.md (sync_results.sh -e sumo_ped_l1).
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs

one() {     # one <ds label> <exp>
  echo "[ap] $1 ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --approach_profile -- --exp "$2" --machine dgx-jing \
      > "logs/ap_$1.log" 2>&1 || echo "[ap] $1 FAILED, see logs/ap_$1.log"
}
one l0s sumo_ped_l0s &
one l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_approach_profile_all
mkdir -p "$OUT"
{
  echo "# Junction approach profile from the boxes (L0s, L1)"
  for ds in l0s l1; do
    d=$(grep -o "/storage-01/[^ ]*_approach_profile/approach_profile.md" "logs/ap_${ds}.log" | tail -1)
    echo; echo "# $ds"; echo
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/approach_profile_${ds}.md"
      cp "${d%.md}.png" "$OUT/approach_profile_${ds}.png" 2>/dev/null
      cp "${d%.md}.json" "$OUT/approach_profile_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "missing (logs/ap_${ds}.log)"; tail -n 8 "logs/ap_${ds}.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^\| (frames|light box visible|light box height|light tau|speed|brake onsets)|^\| (< |reach <)|^\| (first light|light box never|deceleration|brake onset)" \
    "$OUT/summary.md"
echo "[ap] all done ($(date '+%F %T')); summary: $OUT/summary.md"
