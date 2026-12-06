#!/bin/bash
# L2: is the missing factor the ego's turn intent? (2026-12-06, prim_rules --pr_truth --pr_hyp brake_h5.json; CPU.)
# World quantities q4 add the ego's turn at the junction (route, + left) and the pedestrians on the crossing of the exit
# / entry arm. Two runs on sumo_ped_l2: the truth upper bound with the new quantities + the hypotheses (turn intent,
# exit crossing), and the same at W 20. Compare with the last truth run (rules 0.57 vs GBM 0.77 event recall).
#   screen -dmS l2turn bash -c "bash scripts/l2_turn.sh; exec bash"
# Logs: logs/l2t_*.log; summary: sumo_ped_l2/sync/<time>_l2_turn/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HYP=src/exp_roadpp/hypotheses/brake_h5.json
mkdir -p logs
run() {     # run <tag> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l2 --machine dgx-jing --pr_workers 12 \
      --pr_truth True --pr_hyp "$HYP" "${@:2}" > "logs/l2t_$1.log" 2>&1 || echo "[l2t] $1 FAILED, see logs/l2t_$1.log"
  echo "[l2t] $1 done ($(date '+%F %T'))"
}
echo "[l2t] start ($(date '+%F %T'))"
run w5 &
sleep 3; run w20 --pr_window 20 &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_l2_turn
mkdir -p "$OUT"
{
  echo "# L2: the ego's turn intent and the exit crossing (truth upper bound + hypotheses)"
  for t in w5 w20; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/l2t_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^Truth concepts|^\| (A|R): |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Kept rules with a truth/,/^## /p' "$p" | sed '$d' | head -30
    else
      echo "missing (logs/l2t_$t.log)"; tail -n 15 "logs/l2t_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (A|R): |^\| gradient-boosted model at FA/min <= R|^\| (approach, turning|pedestrian ahead \(no R1\)|in junction, turning) \| [0-9]+ \||^\| [^|]+ \| .(wq|ego):" "$OUT/summary.md" | cut -c1-260
echo "[l2t] all done ($(date '+%F %T')); summary: $OUT/summary.md"
