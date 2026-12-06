#!/bin/bash
# Scorecards (2026-12-06; the user agreed: weak cues add up, as in the GBM, but readable). prim_rules p6c
# (--pr_scorecard True, default): per card <= 4 / 6 / 8 / 12 literals from the 300 most enriched atoms and R's alarm,
# L1 logistic selection on the train rows, L2 refit, weights rounded to integer points (strongest +-5); alarm when
# the points reach a threshold set on val (the most onsets at FA/min <= R's); test vs R and the GBM at the card's
# FA/min (prim_rules.md "## Scorecards"). Runs (CPU, parallel; timing corrector off, it is not needed here):
#   l2_brake  L2 AV-Brake      l2_stop  L2 AV-Stop      l1_brake  L1 AV-Brake
#   screen -dmS cards bash -c "bash scripts/scorecards.sh; exec bash"
# Logs: logs/sc_*.log; summary: sumo_ped_l2/sync/<time>_scorecards_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
run() {     # run <tag> <exp> <head>
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing False \
      --pr_scorecard True --pr_head "$3" > "logs/sc_$1.log" 2>&1 || echo "[sc] $1 FAILED, see logs/sc_$1.log"
  echo "[sc] $1 done ($(date '+%F %T'))"
}
echo "[sc] start ($(date '+%F %T'))"
run l2_brake sumo_ped_l2 AV-Brake & sleep 3
run l2_stop sumo_ped_l2 AV-Stop & sleep 3
run l1_brake sumo_ped_l1 AV-Brake &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_scorecards_all
mkdir -p "$OUT"
{
  echo "# Scorecards vs R vs the GBM (prim_rules p6c)"
  for t in l2_brake l2_stop l1_brake; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/sc_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      sed -n '/^## Scorecards/,/^## /p' "$p" | sed '$d'
    else
      echo "missing (logs/sc_$t.log)"; tail -n 15 "logs/sc_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| <= [0-9]+ literals" "$OUT/summary.md"
echo "before (event recall at R's FA/min, R / GBM): L2 brake 0.752 / 0.940; L2 stop 0.897 / 0.968; L1 brake 0.901 / 0.975"
echo "[sc] all done ($(date '+%F %T')); summary: $OUT/summary.md"
