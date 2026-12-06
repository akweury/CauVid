#!/bin/bash
# Closing in on the lead (2026-12-06; the user on fail_viz 046 / 055 / 044: the ego brakes because the gap to a slower
# or standing vehicle in its lane shrinks; the headway alone is the wrong quantity). prim_rules p6, generic perceived
# primitives from the boxes and the ego's speed (odometry, a known input): ground-plane depth Z (box bottom, horizon per
# video), closing speed (mean of -dZ/dt and the box-size rate), TTC = Z / closing (ttc<2/3/4/6), closing>1/3/6 m/s, the
# object's own speed v_obj = ego speed - closing (<1 / <3 m/s: it stands / is slow), in_lane (lateral offset < half a
# lane); new selector "lead" = the nearest vehicle in the ego's lane (veh.lead:Brake / Stop / ttc<4 / ...).
# Per level (default L2; CPU, parallel):
#   main   prim_rules (bk: default) + timing corrector, W 5            (compare: lead_hw L2 0.718 / 0.748 / GBM 0.906)
#   truth  the same + truth atoms + hypotheses/brake_h7.json (TTC / standing lead: truth vs perceived; diagnosis)
#   LEVELS="l1 l2" screen -dmS leadttc bash -c "bash scripts/lead_ttc.sh; exec bash"
# Logs: logs/lt_*.log; summary: sumo_ped_l2/sync/<time>_lead_ttc_all/summary.md (+ the jsons: per-onset detections of
# the rules and of every hypothesis, for the fail_viz cases)
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
LEVELS=${LEVELS:-"l2"}
mkdir -p logs
run() {     # run <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing True \
      "${@:3}" > "logs/lt_$1.log" 2>&1 || echo "[lt] $1 FAILED, see logs/lt_$1.log"
  echo "[lt] $1 done ($(date '+%F %T'))"
}
HYP=src/exp_roadpp/hypotheses/brake_h7.json
echo "[lt] start ($(date '+%F %T')); levels $LEVELS"
TAGS=""
for L in $LEVELS; do
  case $L in l1) E=sumo_ped_l1 ;; l2) E=sumo_ped_l2 ;; esac
  run ${L}_main $E & sleep 3
  run ${L}_truth $E --pr_truth True --pr_hyp "$HYP" & sleep 3
  TAGS="$TAGS ${L}_main ${L}_truth"
done
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_lead_ttc_all
mkdir -p "$OUT"
{
  echo "# Closing speed / TTC / standing lead / own-lane lead (perceived, p6) + truth hypotheses h7 ($LEVELS; W 5)"
  for t in $TAGS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/lt_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\| R: |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Timing corrector/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
      echo "Top atoms:"; grep -E "^- " "$p" | grep -E "lead|ttc|closing|v_obj|in_lane|hw" | head -15
    else
      echo "missing (logs/lt_$t.log)"; tail -n 15 "logs/lt_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: |^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^\| (truth|perceived): " "$OUT/summary.md" | cut -c1-200
echo "before (lead_hw, event recall R / R+timing / GBM): L1 0.898 / 0.916 / 0.954; L2 0.718 / 0.748 / 0.906"
echo "[lt] all done ($(date '+%F %T')); summary: $OUT/summary.md"
