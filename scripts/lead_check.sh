#!/bin/bash
# The lead scene again (2026-12-07): (1) metric lateral atoms (ground-plane offset |X| in m, lateral speed out of / into
# the ego's line, out of the lane, left / right of me, with every selector incl. veh.lead), (2) the keep test: a
# candidate significantly above the base rate (binomial, Benjamini-Hochberg) instead of the Wilson bound >= 0.5,
# >= 2 val onsets, (3, 2026-12-07 later) the metric GEO cuts at train quantiles (--pr_geo_cuts quantile, default).
# AV-Brake on sumo_lead_l0:
#   binom_ml0   new atoms, new keep test        wilson_ml0  new atoms, the old keep test (Wilson >= 0.5, >= 3 onsets)
#   binom_ml5   new atoms, new keep test, min lead 0.5 s
# before (old atoms, Wilson; recall R / R + timing / GBM): ml0 0.850 / 0.929 / 0.992; ml5 0.754 / 0.842 / 0.983
#   screen -dmS leadchk bash -c "bash scripts/lead_check.sh; exec bash"
# Summary: sumo_lead_l0/sync/<time>_lead_check_all/summary.md
EXP=${EXP:-sumo_lead_l0}
HEAD=${HEAD:-AV-Brake}
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/$EXP
mkdir -p logs
prim() {        # prim <tag> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $EXP --machine dgx-jing --pr_workers 12 --pr_timing True \
      --pr_scorecard False --pr_head $HEAD "${@:2}" > "logs/lc_$1.log" 2>&1 || echo "[lc] $1 FAILED (logs/lc_$1.log)"
  echo "[lc] $1 done ($(date '+%F %T'))"
}
echo "[lc] start ($(date '+%F %T'))"
prim binom_ml0 --pr_keep_test binom & sleep 3
prim wilson_ml0 --pr_keep_test wilson --pr_min_val_onsets 3 & sleep 3
prim binom_ml5 --pr_keep_test binom --pr_min_lead 5 &
wait
OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_lead_check_all
mkdir -p "$OUT"
{
  echo "# $EXP $HEAD: metric lateral atoms + the binomial keep test"
  for t in binom_ml0 wilson_ml0 binom_ml5; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/lc_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\[Prim\] (keep test|val: .* rules pass)" "logs/lc_$t.log"
      grep -E "^\| (p1: all kept rules|R: A \+ residual rules)|^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
      sed -n '/^## Timing corrector/,/^### Timing rules/p' "$p" | sed -n '/^| cause/,/^$/p'
      sed -n '/^## Fixed false-alarm budgets/,/^## /p' "$p" | grep -E "^\| (FA|0|1)" | cut -c1-120
      echo; sed -n '/^### Form A rules/,/^### Form B/p' "$p" | sed '1,2d;$d' | grep -E "lat|out_lane|left_of|right_of" | head -8
    else
      echo "missing (logs/lc_$t.log)"; tail -n 12 "logs/lc_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) " "$OUT/summary.md"
echo "before (old atoms, Wilson; recall R / R + timing / GBM): ml0 0.850 / 0.929 / 0.992; ml5 0.754 / 0.842 / 0.983"
echo "before (+ lateral atoms, binom, fixed GEO cuts):             ml0 0.883 / 0.938 / 0.992; ml5 0.787 / 0.867 / 0.975"
echo "[lc] done ($(date '+%F %T')); summary: $OUT/summary.md (./sync_results.sh -e $EXP)"
