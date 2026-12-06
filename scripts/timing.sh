#!/bin/bash
# Rules say THAT, a model says WHEN (2026-12-06; the user: the rules often predict the brake too early - train a
# separate timing model on the surrounding history). prim_rules --pr_timing True: after an R alarm the corrector is
# armed for --pr_tm_hold frames (6 s); a gradient-boosted model on the context (R's literals, the most enriched atoms,
# which rules alarmed, frames since the last / first alarm) decides whether the onset comes within the next 0.5 s;
# threshold on val: the most onsets at FA/min <= R's. Report: R vs R + timing vs the GBM at the same FA/min, per cause,
# and how many "too early only" onsets it recovers. Per level (CPU), base (primitives) and full (bk + perception
# predicates + agent concepts of the last runs) at W 5:
#   screen -dmS timing bash -c "bash scripts/timing.sh; exec bash"
# Logs: logs/tm_*.log; summary: sumo_ped_l2/sync/<time>_timing_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
spec_of() { grep -o "spec /storage-01/[^ ]*/spec.json" "$1" 2>/dev/null | tail -1 | cut -d' ' -f2; }
run() {     # run <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing True \
      "${@:3}" > "logs/tm_$1.log" 2>&1 || echo "[tm] $1 FAILED, see logs/tm_$1.log"
  echo "[tm] $1 done ($(date '+%F %T'))"
}
INV1=$(spec_of logs/bk_l1_cp.log); AC1=$(spec_of logs/ac_l1.log)
INV2=$(spec_of logs/l2_concept_loop.log); AC2=$(spec_of logs/l2_agent_concepts.log)
echo "[tm] start ($(date '+%F %T')); L1 perception ${INV1:-none} / ${AC1:-none}; L2 ${INV2:-none} / ${AC2:-none}"
run l1_base sumo_ped_l1 &
sleep 3; run l1_full sumo_ped_l1 --pr_bk True ${INV1:+--pr_inv "$INV1"} ${AC1:+--pr_agent_concepts "$AC1"} &
sleep 3; run l2_base sumo_ped_l2 &
sleep 3; run l2_full sumo_ped_l2 --pr_bk True ${INV2:+--pr_inv "$INV2"} ${AC2:+--pr_agent_concepts "$AC2"} &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_timing_all
mkdir -p "$OUT"
{
  echo "# Timing corrector: rules say that, a model says when (L1, L2; W 5)"
  for t in l1_base l1_full l2_base l2_full; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/tm_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      sed -n '/^## Timing corrector/,/^## /p' "$p" | sed '$d'
    else
      echo "missing (logs/tm_$t.log)"; tail -n 15 "logs/tm_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^Onsets R detected|^\| (approach, turning|approach, straight|pedestrian ahead \(no R1\)|red / amber light) \|" "$OUT/summary.md"
echo "[tm] all done ($(date '+%F %T')); summary: $OUT/summary.md"
