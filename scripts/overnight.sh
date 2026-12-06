#!/bin/bash
# Overnight run of the current best method vs the AtomFormer (2026-12-06). Everything in ONE event evaluation per
# head (prim_rules --pr_ext: the baselines' per-frame scores, thresholds at the rules' FA/min).
# The method (prim_rules p6): primitives incl. depth / closing speed / TTC / own-lane lead, navigation bk (default for
# SUMO), residual invention, timing corrector + timing rules, multi-step reasoning (--pr_cascade: the agent rules of
# veh:Brake with abk predict "that vehicle will brake soon" -> label p:Brake in the ego's language).
# Baselines (all with the navigation knowledge, world_preds nav): AtomFormer (factor), rule-lab rules, GBM (same atoms).
#
#   GPUS="3 4" screen -dmS night bash -c "bash scripts/overnight.sh; exec bash"
#
# Phase 1 (parallel):  GPU 1: L2 export (AtomFormer + rule-lab scores; ego heads per video, agent heads per tube uid;
#                      trains what is missing)    GPU 2: the same for L1    CPU: L1 agent rules veh:Brake (cascade spec)
# Phase 2 (CPU, PAR at once): ego heads x {min lead 0, 0.5 s} on L2 and L1; L2 agent heads x {box, abk}
# Phase 3: summary  sumo_ped_l2/sync/<time>_overnight_all/summary.md (+ every prim_rules.md / .json)
# Logs: logs/on_*.log
GPUS=(${GPUS:-3 4})
G1=${GPUS[0]}; G2=${GPUS[1]:-${GPUS[0]}}
PAR=${PAR:-6}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EGO_L2=${EGO_L2:-"AV-Brake AV-Stop AV-Mov AV-TurLft AV-TurRht"}
EGO_L1=${EGO_L1:-"AV-Brake AV-Stop AV-Mov"}
AGENTS_L2=${AGENTS_L2:-"Car:Brake Car:Stop Car:Jun Car:TurLft Car:TurRht Car:MovAway Car:IncomLane Ped:Wait2X"}
SPEC_L2=${SPEC_L2:-$OUT_ROOT/sumo_ped_l2/sync/20261206-182339_prim_rules_bk_ag_abk/cascade_spec.json}
mkdir -p logs
log() { echo "[on] $* ($(date '+%F %T'))"; }

# ---------------------------------------------------------------- phase 1: baselines' scores, L1 agent rules
baselines() {   # baselines <level> <exp> <run> <gpu> <heads (comma)>
  local L=$1 E=$2 RUN=$3 G=$4 H=$5
  local C="--exp $E --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN --world_preds nav"
  local SC=$OUT_ROOT/$E/baselines/night_scores_${RUN}.json
  st() { local n=$1; shift; log "$L $n"; ./run_roadpp_docker.sh --gpu "$G" "$@" > "logs/on_${L}_$n.log" 2>&1; }
  if st export --alarm_eval -- $C --lab_former factor --ae_rules "*_nav" --ae_heads "$H" --ae_export "$SC"; then
    log "$L export done"; return
  fi
  log "$L export failed (see logs/on_${L}_export.log): training what is missing"
  st prepare --rule_lab -- $C --lab_prepare_only True --lab_mlp True --lab_eval_split valtest \
    || { log "$L prepare FAILED"; return; }
  ls $OUT_ROOT/$E/rule_lab/*_nav.rules.pt > /dev/null 2>&1 || st rules --rule_lab -- $C --lab_mlp True --lab_fast True \
      --lab_variants relaxed+exh_nn --lab_check True --lab_tag nav || log "$L rule lab FAILED"
  grep -q "no AtomFormer" "logs/on_${L}_export.log" && { st former --rule_lab -- $C --lab_mlp_only True --lab_former factor \
      || log "$L AtomFormer FAILED"; }
  st export --alarm_eval -- $C --lab_former factor --ae_rules "*_nav" --ae_heads "$H" --ae_export "$SC" \
    && log "$L export done" || log "$L export FAILED again (logs/on_${L}_export.log): prim runs without the baselines"
}
prim() {        # prim <tag> <exp> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 10 --pr_scorecard False \
      "${@:3}" > "logs/on_$1.log" 2>&1 || echo "[on] $1 FAILED, see logs/on_$1.log"
  log "$1 done"
}
waitpar() { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done; }

log "start; GPUs $G1 $G2, PAR $PAR"
H2=$(for h in $EGO_L2; do printf "av:%s," "$h"; done; echo $AGENTS_L2 | tr ' ' ','); H2=${H2%,}
H1=$(for h in $EGO_L1; do printf "av:%s," "$h"; done); H1=${H1%,}
baselines l2 sumo_ped_l2 20261206-pedl2_nav "$G1" "$H2" &
sleep 5
baselines l1 sumo_ped_l1 20261206-pedl1_nav "$G2" "$H1" &
sleep 5
prim l1_agent_abk sumo_ped_l1 --pr_head veh:Brake --pr_abk True --pr_neg_keep 0.15 &
wait
SC2=$OUT_ROOT/sumo_ped_l2/baselines/night_scores_20261206-pedl2_nav.json
SC1=$OUT_ROOT/sumo_ped_l1/baselines/night_scores_20261206-pedl1_nav.json
EXT2=""; [ -s "$SC2" ] && EXT2="--pr_ext $SC2"
EXT1=""; [ -s "$SC1" ] && EXT1="--pr_ext $SC1"
SPEC_L1=$(grep -oE "/storage-01/[^ ]*/cascade_spec.json" logs/on_l1_agent_abk.log | tail -1)
CAS2=""; [ -s "$SPEC_L2" ] && CAS2="--pr_cascade $SPEC_L2"
CAS1=""; [ -n "$SPEC_L1" ] && CAS1="--pr_cascade $SPEC_L1"
log "phase 2: scores L2 '${SC2}' ($([ -n "$EXT2" ] && echo ok || echo MISSING)), L1 ($([ -n "$EXT1" ] && echo ok || echo MISSING)); cascade L2 '$SPEC_L2', L1 '$SPEC_L1'"

# ---------------------------------------------------------------- phase 2: the method, every head
TAGS=""
for H in $EGO_L2; do
  for ML in 0 5; do
    waitpar; t="l2_${H}_ml$ML"; TAGS="$TAGS $t"
    prim "$t" sumo_ped_l2 --pr_head "$H" --pr_timing True --pr_min_lead $ML $CAS2 $EXT2 & sleep 5
  done
done
for H in $EGO_L1; do
  for ML in 0 5; do
    waitpar; t="l1_${H}_ml$ML"; TAGS="$TAGS $t"
    prim "$t" sumo_ped_l1 --pr_head "$H" --pr_timing True --pr_min_lead $ML $CAS1 $EXT1 & sleep 5
  done
done
for H in $AGENTS_L2; do
  for V in box abk; do
    waitpar; AB=False; [ $V = abk ] && AB=True; t="l2_${H/:/_}_$V"; TAGS="$TAGS $t"
    prim "$t" sumo_ped_l2 --pr_head "$H" --pr_abk $AB --pr_neg_keep 0.15 --pr_timing True $EXT2 & sleep 5
  done
done
wait

# ---------------------------------------------------------------- phase 3: summary
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_overnight_all
mkdir -p "$OUT"
for L in l1 l2; do
  a=$(grep -oE "/storage-01/[^ ]*_alarm_eval[a-z0-9_]*/alarm_eval.md" "logs/on_${L}_export.log" 2>/dev/null | tail -1)
  [ -n "$a" ] && [ -f "$a" ] && cp "$a" "$OUT/alarm_eval_$L.md"
done
{
  echo "# Overnight: the method (p6 + nav bk + timing + cascade) vs GBM / AtomFormer / rule-lab rules (nav knowledge)"
  echo
  echo "Per run: the baselines in the same event evaluation (event P / R / FA per minute at the FA/min of rule set R,"
  echo "and of R + the timing corrector), then R + timing rules. ml5 = an alarm must come >= 0.5 s before the onset."
  for t in $TAGS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/on_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\[Prim\] test:" "logs/on_$t.log" | tail -1
      if grep -q "^## Baselines in the same event" "$p"; then
        sed -n '/^## Baselines in the same event/,/^Recall per cause/p' "$p" | sed '1,4d;$d'
      else
        grep -E "^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R" "$p"
      fi
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| R \+ timing corrector"
      sed -n '/^### Timing rules/,/^| cause/p' "$p" | grep -E "^\| R \+ timing rules"
      echo "rules using p: (cascade): $(grep -cE '^\| [0-9]+ \|.*p:' "$p")"
    else
      echo "missing (logs/on_$t.log)"; tail -n 12 "logs/on_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md" | cut -c1-150
log "all done; summary: $OUT/summary.md"
