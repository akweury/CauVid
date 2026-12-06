#!/bin/bash
# Finish L1 of scripts/overnight.sh (2026-12-06: the L1 rule lab was killed (no traceback, probably out of memory while
# the other runs went on), so the export failed and the L1 heads ran without the baselines). Run when the machine is
# free: 1 the rule lab (nav) alone, 2 the export (the AtomFormer exists), 3 the L1 ego heads x {min lead 0, 0.5 s}
# with the baselines and the cascade (the L1 agent spec of the overnight run).
#   GPU=3 screen -dmS l1fin bash -c "bash scripts/l1_finish.sh; exec bash"
# Summary: sumo_ped_l2/sync/<time>_l1_finish_all/summary.md
GPU=${GPU:-3}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EGO_L1=${EGO_L1:-"AV-Brake AV-Stop AV-Mov"}
RUN=20261206-pedl1_nav
C="--exp sumo_ped_l1 --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN --world_preds nav"
SC=$OUT_ROOT/sumo_ped_l1/baselines/night_scores_${RUN}.json
mkdir -p logs
log() { echo "[l1] $* ($(date '+%F %T'))"; }
H=$(for h in $EGO_L1; do printf "av:%s," "$h"; done); H=${H%,}
if ! ls $OUT_ROOT/sumo_ped_l1/rule_lab/*_nav.rules.pt > /dev/null 2>&1; then
  log "rule lab"
  ./run_roadpp_docker.sh --gpu "$GPU" --rule_lab -- $C --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn \
      --lab_check True --lab_tag nav > logs/l1_rules.log 2>&1 || { log "rule lab FAILED (logs/l1_rules.log)"; tail -n 5 logs/l1_rules.log; }
fi
log "export"
./run_roadpp_docker.sh --gpu "$GPU" --alarm_eval -- $C --lab_former factor --ae_rules "*_nav" --ae_heads "$H" \
    --ae_export "$SC" > logs/l1_export.log 2>&1 || { log "export FAILED (logs/l1_export.log)"; tail -n 5 logs/l1_export.log; }
EXT=""; [ -s "$SC" ] && EXT="--pr_ext $SC"
SPEC=$(grep -oE "/storage-01/[^ ]*/cascade_spec.json" logs/on_l1_agent_abk.log 2>/dev/null | tail -1)
CAS=""; [ -n "$SPEC" ] && CAS="--pr_cascade $SPEC"
log "heads; baselines $([ -n "$EXT" ] && echo ok || echo MISSING), cascade '$SPEC'"
TAGS=""
for Hd in $EGO_L1; do
  for ML in 0 5; do
    t="l1_${Hd}_ml$ML"; TAGS="$TAGS $t"
    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l1 --machine dgx-jing --pr_workers 10 \
        --pr_scorecard False --pr_head "$Hd" --pr_timing True --pr_min_lead $ML $CAS $EXT > "logs/l1_$t.log" 2>&1 \
        || echo "[l1] $t FAILED (logs/l1_$t.log)" &
    sleep 5
  done
done
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_l1_finish_all
mkdir -p "$OUT"
{
  echo "# L1 with the baselines (nav knowledge): the method vs GBM / AtomFormer / rule-lab rules"
  for t in $TAGS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/l1_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      sed -n '/^## Baselines in the same event/,/^Recall per cause/p' "$p" | sed '1,4d;$d'
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| R \+ timing corrector"
      sed -n '/^### Timing rules/,/^| cause/p' "$p" | grep -E "^\| R \+ timing rules"
    else
      echo "missing (logs/l1_$t.log)"; tail -n 12 "logs/l1_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md" | cut -c1-150
log "done; summary: $OUT/summary.md"
