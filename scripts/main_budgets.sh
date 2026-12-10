#!/bin/bash
# The main method (rules + timing corrector) vs the GBM at fixed FA/min budgets (2026-12-07; the user: R + timing is
# the main method, compare it, not the rules alone). Per budget (0.25 / 0.5 / 1 / 1.5 FA/min) the thresholds of
# R + timing and of the GBM are chosen on val (the GBM also with a test-chosen threshold, an upper bound).
#   Since 2026-12-10 the default search is strict dominance + 10 cluster seeds (domSs); nodom = the old search.
#   c40   the default search (40 children per beam parent)      c150   --pr_children 150 (fixes the junction
#         shortcut on the lead scene alone)
#   Since 2026-12-07 the training target is the whole detection window [o - 2 s, o - min lead) by default.
#   w05   c150 with the old target, the 0.5 s right after the min lead (--pr_window 5), for comparison
#   VARIANTS="c150" bash scripts/main_budgets.sh       (the new default)
#   ev    c150 + the keep test on val events (precision of alarm episodes, detected onsets) instead of frames
#   EXPS="sumo_lead_l0" VARIANTS="ev" bash scripts/main_budgets.sh
#   ev2   ev + the invented / residual rules (m-of-n, weighted) built at a train FRAME precision of 0.5 / 0.45 (a
#         pre-filter only: each must still reach event precision >= 0.7 on val) - with ev the R set lost coverage there
#   ev3   ev + only the residual rules at train frame precision 0.45 (the m-of-n rules keep 0.8: ev2 lowered both and
#         lost min-lead-0 recall)
#   evs   ev + the compression targets chosen on val: (m-of-n, residual) = 0.8/0.7, 0.65/0.55 or 0.5/0.45, whichever R
#         detects the most val onsets at val FA/min <= 1 (--pr_target_select; the choice is in the report)
# on sumo_lead_l0 (ego + one vehicle) and sumo_ego_l0 (ego alone), AV-Brake, min lead 0 and 0.5 s.
#   screen -dmS budgets bash -c "bash scripts/main_budgets.sh; exec bash"
#   EXPS="sumo_lead_l0" VARIANTS="c150" bash scripts/main_budgets.sh        (a subset)
# PAR jobs at a time (WORKERS each; default 8 x 16). Summary: sumo_lead_l0/sync/<time>_main_budgets/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXPS=${EXPS:-"sumo_lead_l0 sumo_ego_l0"}
VARIANTS=${VARIANTS:-"c40 c150"}
WORKERS=${WORKERS:-16}           # --pr_workers per job (was 8)
PAR=${PAR:-8}                    # jobs at a time (was batches of 4)
mkdir -p logs
log() { echo "[mb] $* ($(date '+%F %T'))"; }
flags() {      # flags <variant> <min lead frames>
  case $1 in
    c40) echo "--pr_children 40" ;;
    c150) echo "--pr_children 150" ;;
    w05) echo "--pr_children 150 --pr_window 5" ;;     # the old target: only the 0.5 s right after the min lead
    ev) echo "--pr_children 150 --pr_keep_event True" ;;   # keep test on val EVENTS (episodes), as the evaluation
    ev2) echo "--pr_children 150 --pr_keep_event True --pr_target_prec 0.5 --pr_res_prec 0.45" ;;  # + invention
    ev3) echo "--pr_children 150 --pr_keep_event True --pr_res_prec 0.45" ;;   # ev2 with the m-of-n target kept
    nodom) echo "--pr_child_dominate 0 --pr_child_seeds 0" ;;   # the search before 2026-12-10 (no pruning, no seeds)
    dom) echo "--pr_child_dominate 0.95 --pr_child_dom_mode relaxed --pr_child_seeds 0" ;;   # relaxed: dominated by onsets / bound, before the 150 are chosen (2026-12-09)
    domS) echo "--pr_child_dominate 1 --pr_child_dom_mode strict --pr_child_seeds 0" ;;   # strictly dominated children only (TP / FP row sets)
    domSf1) echo "--pr_child_dominate 1 --pr_child_dom_mode strict --pr_child_family 1 --pr_child_seeds 0" ;;   # + <= 1 child per atom family (2026-12-10)
    domSs) echo "--pr_child_dominate 1 --pr_child_dom_mode strict --pr_child_seeds 10" ;;   # + a slot per containment cluster seed (2026-12-10)
    domS700) echo "--pr_child_dominate 1 --pr_child_dom_mode strict --pr_children 700 --pr_child_seeds 0" ;;   # + 700 children (2026-12-10)
    cc50) echo "--pr_child_cover 50" ;;
    hp90) echo "--pr_r_mode precise --pr_hp_prec 0.9" ;;    # precision-first R (2026-12-09, the user)   # 50 of the 150 children by coverage at a bound >= 0.6 (2026-12-09)
    evs) echo "--pr_children 150 --pr_keep_event True --pr_target_select 0.8:0.7,0.65:0.55,0.5:0.45" ;;
  esac
}
prim() {        # prim <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $2 --machine dgx-jing --pr_workers $WORKERS --pr_head AV-Brake \
      --pr_timing True --pr_scorecard False "${@:3}" > "logs/mb_$1.log" 2>&1 || log "$1 FAILED (logs/mb_$1.log)"
  log "$1 done"
}
JOBS=()
for E in $EXPS; do for v in $VARIANTS; do for ML in 0 5; do JOBS+=("$E:$v:$ML"); done; done; done
log "start: ${JOBS[*]}"
n=0
for j in "${JOBS[@]}"; do
  IFS=: read -r E v ML <<< "$j"
  prim "${E}_${v}_ml$ML" $E $(flags $v $ML) --pr_min_lead $ML & sleep 3
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done   # a rolling pool (2026-12-10)
done
wait
OUT=$OUT_ROOT/sumo_lead_l0/sync/$(date '+%Y%m%d-%H%M%S')_main_budgets
mkdir -p "$OUT"
{
  echo "# R + timing corrector vs GBM at fixed FA/min budgets (AV-Brake; thresholds on val)"
  for j in "${JOBS[@]}"; do
    IFS=: read -r E v ML <<< "$j"; t="${E}_${v}_ml$ML"
    p=$(grep -aoE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/mb_$t.log" | tail -1)
    echo; echo "## $E, $v, min lead $ML"; echo
    [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/mb_$t.log)"; tail -n 12 "logs/mb_$t.log"; continue; }
    cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json"
    grep -E "^\| R: A \+ residual rules" "$p" | awk -F'|' '{print "R: " $3 " rules"}'
    sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
    sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R \+ timing corrector|GBM at the corrected)"
    grep -E "^Compression targets chosen" "$p" | cut -c1-140
  done
} > "$OUT/summary.md"
cat "$OUT/summary.md"
log "done; summary: $OUT/summary.md (./sync_results.sh -e sumo_lead_l0)"
