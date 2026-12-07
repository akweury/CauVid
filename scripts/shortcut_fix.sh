#!/bin/bash
# Shortcut fixes (2026-12-07). In the lead scene the pure junction rule (must give way & about to reach the stop line)
# is not kept; conjunctions "junction & vehicle in my lane" are, and the rules miss junction brakes where the other
# vehicle is only a distractor (R + timing 0.87 vs GBM 1.00) or absent (edited variant nocar: 0.00). Variants:
#   base     the current learner
#   exc      default rules with exceptions: negated road-user states (--pr_neg_states; "!veh.lead:z<20" = no vehicle
#            ahead within 20 m, also when there is none) + up to 2 exceptions per frequent imprecise rule
#            (--pr_exceptions)
#   inv      rule-level invariance: the ego-alone scene (sumo_ego_l0, train + val) joins as a second environment; a
#            rule must hold its precision in every environment where it fires (--pr_envs); near copies: the rule that
#            holds in more environments wins
#   inv_exc  both
#   fam3     lead data only; a beam parent's 40 children hold at most 3 atoms of one family (cut / window variants)
#   ch150    lead data only; 150 children per parent (search budget)   (both trace the junction rules pool keeps)
#   pool / pool_exc  ablation: the ego-alone data pooled in, no environment test, no environment ranking
# Each on sumo_lead_l0 (test: recall per but-for group, why_eval) and on sumo_lead_cf (the edited test variants orig /
# nocar / otherlane / samelane; train / val as sumo_lead_l0). AV-Brake, min lead 0, timing corrector. Hypothesis rules
# (configs/hyp/junction_pure.json): the pure junction rule and its exceptions, per environment with inv.
#   screen -dmS shortcut bash -c "bash scripts/shortcut_fix.sh; exec bash"
#   VARIANTS="base inv" bash scripts/shortcut_fix.sh       (a subset)
# 4 jobs at a time (8 workers each). Summary: sumo_lead_l0/sync/<time>_shortcut_fix/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
DATA_ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
WHY=$DATA_ROOT/sumo_lead_l0_why/meta/why_events.json
HYP=configs/hyp/junction_pure.json
VARIANTS=${VARIANTS:-"base exc inv inv_exc"}
mkdir -p logs
log() { echo "[sc] $* ($(date '+%F %T'))"; }
flags() {
  case $1 in
    base) echo "" ;;
    exc) echo "--pr_neg_states True --pr_exceptions True" ;;
    inv) echo "--pr_envs sumo_ego_l0" ;;
    inv_exc) echo "--pr_envs sumo_ego_l0 --pr_neg_states True --pr_exceptions True" ;;
    fam3) echo "--pr_child_family 3 --pr_trace configs/hyp/trace_pool_junction.json" ;;
    ch150) echo "--pr_children 150 --pr_trace configs/hyp/trace_pool_junction.json" ;;
    pool) echo "--pr_envs sumo_ego_l0 --pr_env_min_rows 1e12 --pr_env_rank False" ;;
    pool_exc) echo "--pr_envs sumo_ego_l0 --pr_env_min_rows 1e12 --pr_env_rank False --pr_neg_states True --pr_exceptions True" ;;
  esac
}
prim() {        # prim <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $2 --machine dgx-jing --pr_workers 8 --pr_head AV-Brake \
      --pr_timing True --pr_scorecard False --pr_hyp $HYP "${@:3}" > "logs/sc_$1.log" 2>&1 \
      || log "$1 FAILED (logs/sc_$1.log)"
  log "$1 done"
}
log "start: $VARIANTS"
for D in l0 cf; do
  for v in $VARIANTS; do
    prim ${v}_$D sumo_lead_$D $(flags $v) & sleep 3
  done
  wait
done
OUT=$OUT_ROOT/sumo_lead_l0/sync/$(date '+%Y%m%d-%H%M%S')_shortcut_fix
mkdir -p "$OUT"
BC=$(ls -d $OUT_ROOT/sumo_lead_l0/sync/*_brake_causes 2>/dev/null | tail -1)/brake_causes.json
mdof() { grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/sc_$1.log" | tail -1; }
{
  echo "# Shortcut fixes (AV-Brake, lead scene, min lead 0): $VARIANTS"
  for v in $VARIANTS; do
    t=${v}_l0; p=$(mdof $t); echo; echo "## $t"; echo
    [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/sc_$t.log)"; tail -n 12 "logs/sc_$t.log"; continue; }
    cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json"
    grep -E "^\[Prim\] (environment|exceptions|children|keep test|invariance|trace|[0-9]+ candidates|val: .* rules pass)" "logs/sc_$t.log"
    grep -E "^\| (p1: all kept rules|R: A \+ residual rules)|^\| gradient-boosted model at FA/min <= R" "$p"
    sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
    echo; echo "### but-for groups"; echo
    ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode why_eval --prim "${p%.md}.json" --why "$WHY" \
        --out $OUT/why_$t > logs/sc_why_$t.log 2>&1 && grep -E "^\| " $OUT/why_$t/why_eval.md || echo "why_eval failed"
    echo; sed -n '/^## Default rules with exceptions/,/^## /p' "$p" | sed '$d' | head -16
    echo; sed -n '/^## Environments/,/^## /p' "$p" | sed '$d' | head -48
    echo; echo "### hypothesis rules"; echo
    sed -n '/^## Hypothesis rules/,/^## /p' "$p" | grep -E "^\|" | cut -d'|' -f2-8
  done
  for v in $VARIANTS; do
    t=${v}_cf; p=$(mdof $t); echo; echo "## $t: edited variants"; echo
    [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/sc_$t.log)"; tail -n 12 "logs/sc_$t.log"; continue; }
    cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json"
    ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode summarize --prim "${p%.md}.json" --out $OUT/cf_$t \
        --causes "$BC" > logs/sc_cfsum_$t.log 2>&1 || echo "summarize failed (logs/sc_cfsum_$t.log)"
    sed -n '/^## Events per variant/,/^## Recall per cause/p' $OUT/cf_$t/cf_summary.md 2>/dev/null | grep -E "^\|"
    sed -n '/^## Recall per cause/,/^## /p' $OUT/cf_$t/cf_summary.md 2>/dev/null | grep -E "^\|" | head -16
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: A \+ residual|^\| gradient-boosted model at FA|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) |^\[Prim\] invariance" "$OUT/summary.md"
log "done; summary: $OUT/summary.md (./sync_results.sh -e sumo_lead_l0)"
