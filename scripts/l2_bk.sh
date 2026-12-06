#!/bin/bash
# L2 with the route as background knowledge (2026-12-06; the user: the turn intent may be background knowledge, like
# the right of way). bk: now holds must_yield / has_priority / ped_priority (traffic law) and turn_next / turn_left /
# turn_right (the route); grounded by SUMO's map and route. Perception: the predicates and agent concepts of the last
# ped_l2 run (logs/l2_concept_loop.log, logs/l2_agent_concepts.log). On sumo_ped_l2 (CPU):
#   bk_w5 / bk_w20        primitives + bk:
#   full_w5 / full_w20    primitives + bk: + perception predicates + agent concepts
#   truth_w5              truth upper bound + hypotheses h5 again (the exit-crossing pedestrians, fixed in q5)
#   screen -dmS l2bk bash -c "bash scripts/l2_bk.sh; exec bash"
# Logs: logs/l2b_*.log; summary: sumo_ped_l2/sync/<time>_l2_bk/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
INV=$(grep -o "spec /storage-01/[^ ]*/spec.json" logs/l2_concept_loop.log 2>/dev/null | tail -1 | cut -d' ' -f2)
AC=$(grep -o "spec /storage-01/[^ ]*/spec.json" logs/l2_agent_concepts.log 2>/dev/null | tail -1 | cut -d' ' -f2)
echo "[l2b] perception: ${INV:-none}; agent concepts: ${AC:-none}"
run() {     # run <tag> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l2 --machine dgx-jing --pr_workers 10 "${@:2}" \
      > "logs/l2b_$1.log" 2>&1 || echo "[l2b] $1 FAILED, see logs/l2b_$1.log"
  echo "[l2b] $1 done ($(date '+%F %T'))"
}
echo "[l2b] start ($(date '+%F %T'))"
run bk_w5 --pr_bk True &
sleep 2; run bk_w20 --pr_bk True --pr_window 20 &
sleep 2; run full_w5 --pr_bk True ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} &
sleep 2; run full_w20 --pr_bk True --pr_window 20 ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} &
sleep 2; run truth_w5 --pr_truth True --pr_hyp src/exp_roadpp/hypotheses/brake_h5.json &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_l2_bk
mkdir -p "$OUT"
{
  echo "# L2 with the route (turn intent) and the right of way as background knowledge"
  for t in bk_w5 bk_w20 full_w5 full_w20 truth_w5; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/l2b_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^(Background|Invented|Learned|Truth concepts)" "$p" | cut -c1-250
      grep -E "^\| (A|R): |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Kept rules with a truth/,/^## /p' "$p" | sed '$d' | head -30
    else
      echo "missing (logs/l2b_$t.log)"; tail -n 15 "logs/l2b_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: |^\| gradient-boosted model at FA/min <= R|^\| (approach, turning|pedestrian ahead \(no R1\)|red / amber light|approach, straight) \| [0-9]+ \||^\| [^|]+ \| .wq:.*cross" "$OUT/summary.md" | cut -c1-240
echo "before (ped_l2, W 5): base R 0.48 / GBM 0.61; bk+perception 0.42 / 0.59; full 0.45 / 0.63 (event recall)"
echo "[l2b] all done ($(date '+%F %T')); summary: $OUT/summary.md"
