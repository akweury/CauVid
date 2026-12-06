#!/bin/bash
# Navigation inside the junction (2026-12-06; the user: add the time after the stop line). bk: (default for SUMO) now
# also holds the time (< 0.5 / 1 / 2 / 3 s) and the distance (< 5 / 10 / 20 m) since crossing the stop line and the
# time to the junction's exit (< 1 / 2 / 3 s) - the turn brakes come right after the stop line, where the time to the
# stop line no longer exists. World quantities q6 (recomputed once). L1 and L2, W 5, with the timing corrector (CPU):
#   screen -dmS bknav2 bash -c "bash scripts/bk_nav2.sh; exec bash"
# Logs: logs/bn2_*.log; summary: sumo_ped_l2/sync/<time>_bk_nav2_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
run() {     # run <tag> <exp>
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 --pr_timing True \
      > "logs/bn2_$1.log" 2>&1 || echo "[bn2] $1 FAILED, see logs/bn2_$1.log"
  echo "[bn2] $1 done ($(date '+%F %T'))"
}
echo "[bn2] start ($(date '+%F %T'))"
run l1 sumo_ped_l1 &
sleep 3; run l2 sumo_ped_l2 &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_bk_nav2_all
mkdir -p "$OUT"
{
  echo "# Navigation inside the junction (time / distance since the stop line, time to the exit) as bk: (L1, L2; W 5)"
  for t in l1 l2; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/bn2_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^Background" "$p" | grep -o "kept rules with a bk: atom: .*"
      grep -E "^\| R: |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Timing corrector/,/^## /p' "$p" | sed '$d'
    else
      echo "missing (logs/bn2_$t.log)"; tail -n 15 "logs/bn2_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: |^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^Onsets R|^\| (approach, turning|in junction, turning|pedestrian ahead \(no R1\)|red / amber light) \| [0-9]+ \| [0-9.]+ \|" "$OUT/summary.md" | cut -c1-200
echo "before (bk_nav, event recall R / R+timing / GBM): L1 0.851 / 0.882 / 0.94; L2 0.650 / 0.699 / 0.85"
echo "[bn2] all done ($(date '+%F %T')); summary: $OUT/summary.md"
