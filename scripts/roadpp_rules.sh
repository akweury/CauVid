#!/bin/bash
# The method on the real data (ROAD++ / ROAD-Waymo, 2026-12-06; the user: test on the real dataset in parallel with
# SUMO). Only tier-A inputs: boxes and labels of the ground truth (dataset/gt/<vid>_gt.json of step01), the p6
# geometric primitives (ground-plane depth, closing speed, TTC, own-lane lead; the SUMO camera IS the Waymo front
# camera, only the horizon is fitted per video), the ego's speed estimated from the boxes (standing vehicles' closing
# speed; no odometry), no navigation bk (no map / route: --pr_bk auto = off without meta/world).
# Phase 1 (parallel): GPU: AtomFormer + rule-lab scores of the heads (export; prepare / rule lab / AtomFormer trained
#                     first if missing)       CPU: agent rules veh:Brake (box) -> cascade spec
# Phase 2 (CPU, PAR at once): every ego head x {min lead 0, 0.5 s} (timing corrector + rules, cascade p:Brake), the
#                     agent heads (box), each with the baselines in the same event evaluation (--pr_ext)
# Phase 3: summary  <EXP>/sync/<time>_roadpp_rules_all/summary.md
#   GPU=5 screen -dmS rpp bash -c "bash scripts/roadpp_rules.sh; exec bash"       (on dgx-g; EXP=full by default)
# Logs: logs/rp_*.log
GPU=${GPU:-5}
PAR=${PAR:-6}
EXP=${EXP:-full}
RUN=${RUN:-20261206-rpp}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
DATA=/storage-01/ml-jsha/CauVid_Data/roadpp
EGO=${EGO-"AV-Stop AV-Mov AV-TurLft AV-TurRht AV-MovLft AV-MovRht"}
AGENTS=${AGENTS-"Car:Brake Car:Stop Car:TurLft Car:TurRht Car:MovAway Car:Jun Ped:XingFmLft Ped:XingFmRht"}
mkdir -p logs
log() { echo "[rp] $* ($(date '+%F %T'))"; }
LAB=$DATA/gt/label.json
SPLIT=$OUT_ROOT/$EXP/step_dataset_output/atoms/split.json
[ -f "$LAB" ] || { log "missing $LAB (run step01 first)"; exit 1; }
[ -f "$SPLIT" ] || log "no $SPLIT (step_dataset atoms missing here, maybe a link to another machine's local cache): prim_rules makes its own split from the gt split_ids (official val -> test); the AtomFormer baselines need the atoms and may fail"
# the heads the label file has (ego: av_action_labels; agents: the class and the action / location label)
has() { grep -q "\"$1\"" "$LAB"; }
EGO_OK=""; for h in $EGO; do has "$h" && EGO_OK="$EGO_OK $h" || log "no ego label $h: skipped"; done
AG_OK=""; for h in $AGENTS; do has "${h%%:*}" && has "${h#*:}" && AG_OK="$AG_OK $h" || log "no agent label $h: skipped"; done
log "start; $EXP, GPU $GPU, PAR $PAR; ego heads:$EGO_OK; agent heads:$AG_OK"

prim() {        # prim <tag> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$EXP" --machine dgx-jing --pr_workers 10 \
      --pr_scorecard False "${@:2}" > "logs/rp_$1.log" 2>&1 || echo "[rp] $1 FAILED, see logs/rp_$1.log"
  log "$1 done"
}
waitpar() { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done; }

# ---------------------------------------------------------------- phase 1
baselines() {
  local C="--exp $EXP --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN"
  local H=$(for h in $EGO_OK; do printf "av:%s," "$h"; done; echo $AG_OK | tr ' ' ',')
  H=${H%,}
  SC=$OUT_ROOT/$EXP/baselines/rpp_scores_${RUN}.json
  [ -s "$SC" ] && { log "baselines: scores exist ($SC)"; return; }
  st() { local n=$1; shift; log "baselines $n"; ./run_roadpp_docker.sh --gpu "$GPU" "$@" > "logs/rp_bl_$n.log" 2>&1; }
  if st export --alarm_eval -- $C --lab_former factor --ae_rules "*_rpp" --ae_heads "$H" --ae_export "$SC"; then
    log "export done"; return
  fi
  log "export failed (logs/rp_bl_export.log): training what is missing"
  st prepare --rule_lab -- $C --lab_prepare_only True --lab_mlp True --lab_eval_split valtest || { log "prepare FAILED"; return; }
  ls $OUT_ROOT/$EXP/rule_lab/*_rpp.rules.pt > /dev/null 2>&1 || st rules --rule_lab -- $C --lab_mlp True --lab_fast True \
      --lab_variants relaxed+exh_nn --lab_check True --lab_tag rpp || log "rule lab FAILED"
  grep -q "no AtomFormer" logs/rp_bl_export.log && { st former --rule_lab -- $C --lab_mlp_only True --lab_former factor \
      || log "AtomFormer FAILED"; }
  st export --alarm_eval -- $C --lab_former factor --ae_rules "*_rpp" --ae_heads "$H" --ae_export "$SC" \
    && log "export done" || log "export FAILED again (logs/rp_bl_export.log): prim runs without the baselines"
}
baselines &
sleep 5
[ "${AGENT_SPEC:-1}" = 1 ] && prim agent_spec --pr_head veh:Brake --pr_neg_keep 0.15 &
wait
SC=$OUT_ROOT/$EXP/baselines/rpp_scores_${RUN}.json
EXT=""; [ -s "$SC" ] && EXT="--pr_ext $SC"
SPEC=$(grep -oE "/storage-01/[^ ]*/cascade_spec.json" logs/rp_agent_spec.log | tail -1)
CAS=""; [ -n "$SPEC" ] && CAS="--pr_cascade $SPEC"
log "phase 2: baselines $([ -n "$EXT" ] && echo ok || echo MISSING); cascade '${SPEC}'"

# ---------------------------------------------------------------- phase 2
TAGS=""
for H in $EGO_OK; do
  for ML in 0 5; do
    waitpar; t="${H}_ml$ML"; TAGS="$TAGS $t"
    prim "$t" --pr_head "$H" --pr_timing True --pr_min_lead $ML $CAS $EXT & sleep 5
  done
done
for H in $AG_OK; do
  waitpar; t="${H/:/_}"; TAGS="$TAGS $t"
  prim "$t" --pr_head "$H" --pr_neg_keep 0.15 --pr_timing True $EXT ${AG_ARGS:-} & sleep 5
done
wait

# ---------------------------------------------------------------- phase 3
OUT=$OUT_ROOT/$EXP/sync/$(date '+%Y%m%d-%H%M%S')_roadpp_rules_all
mkdir -p "$OUT"
a=$(grep -oE "/storage-01/[^ ]*_alarm_eval[a-z0-9_]*/alarm_eval.md" logs/rp_bl_export.log 2>/dev/null | tail -1)
[ -n "$a" ] && [ -f "$a" ] && cp "$a" "$OUT/alarm_eval.md"
{
  echo "# ROAD++ ($EXP): the method (tier A: boxes + labels, p6 geometry, ego speed from the boxes, timing, cascade)"
  echo "# vs GBM / AtomFormer / rule-lab rules, one event evaluation per head"
  for t in agent_spec $TAGS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/rp_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\[Prim\] (train|test):" "logs/rp_$t.log" | tail -2
      if grep -q "^## Baselines in the same event" "$p"; then
        sed -n '/^## Baselines in the same event/,/^Recall per cause/p' "$p" | sed '1,4d;$d'
      else
        grep -E "^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R" "$p"
      fi
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| R \+ timing corrector"
      sed -n '/^### Timing rules/,/^| cause/p' "$p" | grep -E "^\| R \+ timing rules"
      echo; sed -n '/^### Form A rules/,/^### Form B/p' "$p" | sed '1,2d;$d' | head -10
    else
      echo "missing (logs/rp_$t.log)"; tail -n 12 "logs/rp_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md" | cut -c1-150
log "all done; summary: $OUT/summary.md (./sync_results.sh -e $EXP)"
