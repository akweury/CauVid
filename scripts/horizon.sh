#!/bin/bash
# How early can the brake be predicted? (2026-12-06, prim_rules --pr_window; the user: the brake time needs a
# tolerance - widen it step by step, or just see how early it is predicted.) Per level (CPU, L0s and L1 in parallel):
# the rules trained to predict W frames ahead (positives: an onset in the next W frames), W in WINDOWS, for
#   base  the primitives
#   full  primitives + right of way (bk:) + perception predicates (logs/bk_<ds>_cp.log) + agent concepts
#         (logs/ac_<ds>.log)
# Every report has the prediction horizon: recall / event precision / FA/min at tolerances 0.5 .. 5 s for A, R and the
# GBM at R's FA/min, and the warning time (s from the start of the alarm episode to the onset) per cause; and the
# fixed false-alarm budgets (0.25 / 0.5 / 1 / 1.5 per min): rules of p1 / R added by val precision vs the GBM.
# A machine with the SUMO datasets and split.json; bk_split and agent_concepts run before (felis):
#   screen -dmS horizon bash -c "bash scripts/horizon.sh; exec bash"
# Logs: logs/hz_<ds>_<cfg>_w<W>.log; summary: sumo_ped_l1/sync/<time>_horizon_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
WINDOWS=${WINDOWS:-"5 20 30"}
mkdir -p logs

prim() {    # prim <ds label> <exp> <cfg> <W> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 8 --pr_window "$4" \
      "${@:5}" > "logs/hz_$1_$3_w$4.log" 2>&1 || echo "[hz] $1 $3 w$4 FAILED, see logs/hz_$1_$3_w$4.log"
  echo "[hz] $1 $3 w$4 done ($(date '+%F %T'))"
}
level() {   # level <ds label> <exp>
  inv=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  ac=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/ac_$1.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  echo "[hz] $1 perception: ${inv:-none}; agent concepts: ${ac:-none}"
  for W in $WINDOWS; do
    prim "$1" "$2" base "$W" &
    sleep 2
    prim "$1" "$2" full "$W" --pr_bk True ${inv:+--pr_inv "$inv"} ${ac:+--pr_agent_concepts "$ac"} &
    wait
  done
}
echo "[hz] start ($(date '+%F %T')); windows $WINDOWS"
level l0s sumo_ped_l0s &
sleep 5
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_horizon_all
mkdir -p "$OUT"
{
  echo "# Prediction horizon: rules trained W frames ahead (L0s, L1)"
  for ds in l0s l1; do
    for cfg in base full; do
      for W in $WINDOWS; do
        p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/hz_${ds}_${cfg}_w${W}.log" | tail -1)
        echo; echo "# $ds $cfg w$W"; echo
        if [ -n "$p" ] && [ -f "$p" ]; then
          cp "$p" "$OUT/prim_rules_${ds}_${cfg}_w${W}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${cfg}_w${W}.json" 2>/dev/null
          grep -E "^\| (p1|A|R): |^\| gradient-boosted model at FA/min <= R" "$p"
          sed -n '/^## Fixed false-alarm/,/^## /p' "$p" | sed '$d'
          sed -n '/^## Prediction horizon/,/^## /p' "$p" | sed '$d'
          grep -n "^| cause | test onsets | p1" -A9 "$p" | grep -E "approach|pedestrian ahead" | cut -d'|' -f2-
        else
          echo "missing (logs/hz_${ds}_${cfg}_w${W}.log)"; tail -n 15 "logs/hz_${ds}_${cfg}_w${W}.log"
        fi
      done
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^\| (0.25|0.5|1|1.5) \| " "$OUT/summary.md" | head -120
echo "[hz] all done ($(date '+%F %T')); summary: $OUT/summary.md"
