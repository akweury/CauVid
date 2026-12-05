#!/bin/bash
# Which latent variable explains the weak cues before the brakes rule set A misses? (2026-12-05, `latent_cues.py` via
# `prim_rules.py --pr_latent True`, CPU only, L0s and L1 in parallel; the user: use causal methods to see which cues
# are independent.) A: the enriched cue pool (no near copies) and its varimax factors (which cues group); B: each
# factor's rank correlation with SUMO truth of the ego (distance / time to the stop line, in junction, speed, lead
# gap / TTC / closing, pedestrians on a crossing, vehicles in the junction, red); C: conditional independence - the
# share of the cues' information on the head that each truth quantity explains (bias-corrected), per cause group,
# and the head from the truth alone vs the cues vs both. Decides the predicate to invent (the common cause).
# A machine with the SUMO datasets (gt, meta/world) and split.json of both levels (felis):
#   screen -dmS latent bash -c "bash scripts/latent_cues.sh; exec bash"
# Logs: logs/lc_<ds>.log; summary: sumo_ped_l1/sync/<time>_latent_cues_all/summary.md (sync_results.sh -e sumo_ped_l1).
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXTRA=${EXTRA:-}
mkdir -p logs

one() {     # one <ds label> <exp>
  echo "[lc] $1 ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 --pr_latent True \
      --pr_residual False $EXTRA > "logs/lc_$1.log" 2>&1 || echo "[lc] $1 FAILED, see logs/lc_$1.log"
  echo "[lc] $1 done ($(date '+%F %T'))"
}
one l0s sumo_ped_l0s &
sleep 2
one l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_latent_cues_all
mkdir -p "$OUT"
{
  echo "# Latent variables behind the weak cues of the missed brakes (L0s, L1)"
  for ds in l0s l1; do
    d=$(grep -o "/storage-01/[^ ]*_prim_rules/prim_rules.md" "logs/lc_${ds}.log" | tail -1)
    echo; echo "# $ds"; echo
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/prim_rules_${ds}.md"; cp "${d%.md}.json" "$OUT/prim_rules_${ds}.json" 2>/dev/null
      sed -n '/^## Latent variables/,/^## Self-check/p' "$d" | sed '$d'
    else
      echo "missing (logs/lc_${ds}.log)"; tail -n 15 "logs/lc_${ds}.log"
    fi
  done
} > "$OUT/summary.md"
cat "$OUT/summary.md"
echo "[lc] all done ($(date '+%F %T')); summary: $OUT/summary.md"
