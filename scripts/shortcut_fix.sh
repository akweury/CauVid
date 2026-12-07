#!/bin/bash
# Shortcut fix 1 (2026-12-07): default rules with exceptions. In the lead scene the pure junction rule (must give way &
# about to reach the stop line) is not kept; conjunctions "junction & vehicle in my lane" are, and the rules miss the
# junction brakes where the other vehicle is only a distractor (R + timing 0.87 vs GBM 1.00) or absent (variant nocar
# 0.00). Fix: (a) the negation of every current road-user state joins the atoms (--pr_neg_states: "!veh.lead:z<20" =
# no vehicle ahead within 20 m, also when there is none); (b) a frequent rule below the precision bar gets up to 2
# such exceptions that keep >= 70% of its train onsets (--pr_exceptions). Hypothesis rules (scripts/hyp/
# junction_pure.json) measure the pure junction rule and its exceptions directly.
#   base  the current learner          exc  + negated states + exceptions          (AV-Brake, min lead 0, timing)
# on sumo_lead_l0 (test: why_eval by but-for group) and sumo_lead_cf (test: the edited variants orig / nocar /
# otherlane / samelane; train / val as sumo_lead_l0)
#   screen -dmS shortcut bash -c "bash scripts/shortcut_fix.sh; exec bash"
# Summary: sumo_lead_l0/sync/<time>_shortcut_fix/summary.md (./sync_results.sh -e sumo_lead_l0)
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
DATA_ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
WHY=$DATA_ROOT/sumo_lead_l0_why/meta/why_events.json
HYP=scripts/hyp/junction_pure.json
EXC="--pr_neg_states True --pr_exceptions True"
mkdir -p logs
log() { echo "[sc] $* ($(date '+%F %T'))"; }
prim() {        # prim <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $2 --machine dgx-jing --pr_workers 8 --pr_head AV-Brake \
      --pr_timing True --pr_scorecard False --pr_hyp $HYP "${@:3}" > "logs/sc_$1.log" 2>&1 \
      || log "$1 FAILED (logs/sc_$1.log)"
  log "$1 done"
}
log start
prim base_l0 sumo_lead_l0 & sleep 3
prim exc_l0 sumo_lead_l0 $EXC & sleep 3
prim base_cf sumo_lead_cf & sleep 3
prim exc_cf sumo_lead_cf $EXC &
wait
OUT=$OUT_ROOT/sumo_lead_l0/sync/$(date '+%Y%m%d-%H%M%S')_shortcut_fix
mkdir -p "$OUT"
BC=$(ls -d $OUT_ROOT/sumo_lead_l0/sync/*_brake_causes 2>/dev/null | tail -1)/brake_causes.json
mdof() { grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/sc_$1.log" | tail -1; }
{
  echo "# Shortcut fix 1: default rules with exceptions (AV-Brake, lead scene, min lead 0)"
  for t in base_l0 exc_l0; do
    p=$(mdof $t); echo; echo "## $t"; echo
    [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/sc_$t.log)"; tail -n 12 "logs/sc_$t.log"; continue; }
    cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json"
    grep -E "^\[Prim\] (vocabulary|exceptions|keep test|val: .* rules pass)" "logs/sc_$t.log" | sed 's/vocabulary {.*};/vocabulary:/'
    grep -E "^\| (p1: all kept rules|R: A \+ residual rules)|^\| gradient-boosted model at FA/min <= R" "$p"
    sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
    echo; echo "### but-for groups"; echo
    ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode why_eval --prim "${p%.md}.json" --why "$WHY" \
        --out $OUT/why_$t > logs/sc_why_$t.log 2>&1 && grep -E "^\| " $OUT/why_$t/why_eval.md || echo "why_eval failed"
    if [ $t = exc_l0 ]; then
      echo; sed -n '/^## Default rules with exceptions/,/^## Discovered/p' "$p" | sed '$d' | head -20
    fi
    echo; echo "### hypothesis rules"; echo
    sed -n '/^## Hypothesis rules/,/^## /p' "$p" | grep -E "^\|" | cut -d'|' -f2-7
  done
  for t in base_cf exc_cf; do
    p=$(mdof $t); echo; echo "## $t: edited variants"; echo
    [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/sc_$t.log)"; tail -n 12 "logs/sc_$t.log"; continue; }
    cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json"
    ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode summarize --prim "${p%.md}.json" --out $OUT/cf_$t \
        --causes "$BC" > logs/sc_cfsum_$t.log 2>&1 || echo "summarize failed (logs/sc_cfsum_$t.log)"
    sed -n '/^## Events per variant/,/^## Recall per cause/p' $OUT/cf_$t/cf_summary.md 2>/dev/null | grep -E "^\|"
    sed -n '/^## Recall per cause/,/^## /p' $OUT/cf_$t/cf_summary.md 2>/dev/null | grep -E "^\|" | head -16
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: A \+ residual|^\| gradient-boosted model at FA|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) " "$OUT/summary.md"
log "done; summary: $OUT/summary.md (./sync_results.sh -e sumo_lead_l0)"
