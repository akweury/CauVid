#!/bin/bash
# Lead vehicle and junction (2026-12-06; the user: brakes are often due to a car ahead, or a car ahead plus the
# junction). New generic geometric primitive: the headway of every agent = depth from the box bottom on the ground
# plane (geo3d; the horizon fitted per video) / the ego's speed (odometry): hw < 1 / 2 / 3 / 4 s and >=, with the
# selectors (any / centre / largest) and onset events (veh.centre:hw<2@[0-5): just closed in to 2 s). Also in this
# code: bk: navigation inside the junction (since the stop line, to the exit), the required deceleration to stop at
# the line / to slow to the route's turn speed (v^2 - v_turn^2) / 2 d, cut points at tail-dense train quantiles (no
# hand ladder), every cut as <, >= and onset events (q7 world quantities, recomputed once). Per level (CPU, parallel):
#   main   prim_rules (bk: default, headway) + timing corrector, W 5     (supersedes scripts/bk_nav2.sh)
#   truth  the same with the truth atoms and hypotheses/brake_h6.json (headway truth vs perceived, with the junction)
#   screen -dmS leadhw bash -c "bash scripts/lead_hw.sh; exec bash"
# Logs: logs/lh_*.log; summary: sumo_ped_l2/sync/<time>_lead_hw_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
run() {     # run <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing True \
      "${@:3}" > "logs/lh_$1.log" 2>&1 || echo "[lh] $1 FAILED, see logs/lh_$1.log"
  echo "[lh] $1 done ($(date '+%F %T'))"
}
HYP=src/exp_roadpp/hypotheses/brake_h6.json
echo "[lh] start ($(date '+%F %T'))"
run l1_main sumo_ped_l1 &
sleep 3; run l2_main sumo_ped_l2 &
sleep 3; run l1_truth sumo_ped_l1 --pr_truth True --pr_hyp "$HYP" &
sleep 3; run l2_truth sumo_ped_l2 --pr_truth True --pr_hyp "$HYP" &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_lead_hw_all
mkdir -p "$OUT"
{
  echo "# Lead headway (perceived) + navigation inside the junction + interval / onset bk atoms (L1, L2; W 5)"
  for t in l1_main l2_main l1_truth l2_truth; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/lh_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^Background" "$p" | grep -o "kept rules with a bk: atom: .*"
      grep -E "^\| R: |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Timing corrector/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
      echo "Top atoms:"; grep -E "^- (veh|bk|ped)[^ ]*hw|^- bk:" "$p" | head -12
    else
      echo "missing (logs/lh_$t.log)"; tail -n 15 "logs/lh_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: |^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^\| (R3 lead brakes \(injected\)|car following|slower lead|approach, turning|approach, straight) \| [0-9]+ \| [0-9.]+ \||^\| (truth|perceived): " "$OUT/summary.md" | cut -c1-220
echo "before (bk_nav, event recall R / R+timing / GBM): L1 0.851 / 0.882 / 0.94; L2 0.650 / 0.699 / 0.85"
echo "[lh] all done ($(date '+%F %T')); summary: $OUT/summary.md"
