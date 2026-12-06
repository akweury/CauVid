#!/bin/bash
# Navigation as background knowledge (2026-12-06; the user: give the distance to the junction entry as a real-time
# atom, as the truth - navigation provides it - and see how much it helps). bk: = traffic law (must yield, priority,
# pedestrian priority) + the route (turn next / left / right, in the junction) + the distance to the stop line on the
# route (< 10 / 20 / 30 / 40 / 60 m) and the time to it at the current speed (< 1 / 2 / 3 / 4 / 6 s). Per level (CPU),
# W 5, with the timing corrector:
#   bk    primitives + bk:          full  primitives + bk: + perception predicates + agent concepts (last runs)
#   screen -dmS bknav bash -c "bash scripts/bk_nav.sh; exec bash"
# Logs: logs/bn_*.log; summary: sumo_ped_l2/sync/<time>_bk_nav_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
spec_of() { grep -o "spec /storage-01/[^ ]*/spec.json" "$1" 2>/dev/null | tail -1 | cut -d' ' -f2; }
run() {     # run <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_bk True \
      --pr_timing True "${@:3}" > "logs/bn_$1.log" 2>&1 || echo "[bn] $1 FAILED, see logs/bn_$1.log"
  echo "[bn] $1 done ($(date '+%F %T'))"
}
INV1=$(spec_of logs/bk_l1_cp.log); AC1=$(spec_of logs/ac_l1.log)
INV2=$(spec_of logs/l2_concept_loop.log); AC2=$(spec_of logs/l2_agent_concepts.log)
echo "[bn] start ($(date '+%F %T'))"
run l1_bk sumo_ped_l1 &
sleep 3; run l1_full sumo_ped_l1 ${INV1:+--pr_inv "$INV1"} ${AC1:+--pr_agent_concepts "$AC1"} &
sleep 3; run l2_bk sumo_ped_l2 &
sleep 3; run l2_full sumo_ped_l2 ${INV2:+--pr_inv "$INV2"} ${AC2:+--pr_agent_concepts "$AC2"} &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_bk_nav_all
mkdir -p "$OUT"
{
  echo "# Navigation (route + distance / time to the junction) as background knowledge (L1, L2; W 5)"
  for t in l1_bk l1_full l2_bk l2_full; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/bn_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^Background" "$p" | grep -o "kept rules with a bk: atom: .*"
      grep -E "^\| (A|R): |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Timing corrector/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Kept rules with a truth/,/^## /p' "$p" | sed '$d' | head -20
    else
      echo "missing (logs/bn_$t.log)"; tail -n 15 "logs/bn_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: |^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^\| (approach, turning|approach, straight|pedestrian ahead \(no R1\)) \| [0-9]+ \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \|" "$OUT/summary.md"
echo "before (bk without navigation, W 5, event recall R / GBM): L1 0.64 / 0.80 (full); L2 bk 0.49 / 0.69, full 0.47 / 0.71"
echo "truth upper bound (all world quantities): L1 0.93 / 0.95; L2 0.74 / 0.88"
echo "[bn] all done ($(date '+%F %T')); summary: $OUT/summary.md"
