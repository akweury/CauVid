#!/bin/bash
# Curriculum L2 (2026-12-06): L1 (pedestrians + R1, vehicles + R3) made harder: the ego may turn (no --ego_straight)
# and denser traffic (vehicles 0.4 / s, pedestrians 0.08 / s; L1: 0.2 / 0.05); same 40 random junctions, R1 / R3
# injected. Overnight: generate, build the atoms, find the causes, and run every diagnostic of L0s / L1 on it:
#   1 sumo_gen sumo_ped_l2 (CPU)            2 dataset: atoms + split (GPU)      3 brake_causes (CPU)
#   4 (parallel, CPU) approach_profile; prim_rules base at W = 5 and 20 frames; truth upper bound + hypotheses
#     (right of way and queue: hypotheses/brake_h24.json); concept_loop --cp_force_top 3 (perception predicates)
#   5 prim_rules bk + perception (W 5, the reference; its missed train onsets) -> agent_concepts -> prim_rules
#     full = bk + perception + agent concepts at W = 5 and 20
#   6 fail_viz (failure cases as images + videos)
#   7 every other ego head (AV labels with >= 50 train onsets): base / bk / AV-Brake predicates (xfer) / its own
#     perception predicates + agent concepts (own, W 5 and 20); same code and settings (generality)
#   GPU track in the background from step 2: rule lab rules + OnsetMLP, AtomFormer on EVERY head (ego and agents)
# Steps whose result exists are skipped (rerun after a failure). Run from the repo root (felis):
#   screen -dmS pedl2 bash -c "bash scripts/ped_l2.sh [GPU] [VEHICLE_RATE] [PERSON_RATE]; exec bash"
# Logs: logs/l2_<step>.log; summary: sumo_ped_l2/sync/<time>_l2_all/summary.md (sync_results.sh -e sumo_ped_l2).
GPU=${1:-3}
VR=${2:-0.4}
PR=${3:-0.08}
NAME=sumo_ped_l2
RUN=20261206-pedl2
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$NAME
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/$NAME
COMMON="--exp $NAME --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN"
EXCL=jc_tl,jc_priority,jc_allway,ego_main_road,tl_red,tl_green
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[l2] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/l2_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[l2] $step FAILED (exit $rc), see logs/l2_${step}.log"
  return $rc
}
md_of() { grep -oE "/storage-01/[^ ]*_$2/[a-z_]+\.md" "logs/l2_$1.log" 2>/dev/null | tail -1; }
spec_of() { grep -o "spec /storage-01/[^ ]*/spec.json" "logs/l2_$1.log" 2>/dev/null | tail -1 | cut -d' ' -f2; }
prim() {    # prim <step> [args]: prim_rules with 8 workers
  local step=$1; shift
  run "$step" none --prim_rules -- --exp $NAME --machine dgx-jing --pr_workers 8 "$@"
}

echo "[l2] start ($(date '+%F %T')): vehicle_rate $VR, person_rate $PR, ego may turn"
# 1 generation
grep -qE '"stop": "(targets|--num)' "$DATA/meta/generation.json" 2>/dev/null && echo "[l2] gen: finished earlier" || {
  run gen none --sumo_gen -- --name $NAME --maps 40 --vehicle_rate "$VR" --person_rate "$PR" \
      --targets "R1=800,R3=400" --num 10000 --workers 16 || exit 1; }
grep -E "^\[SUMO\].*(targets|stop|simulations)|R1|R3" logs/l2_gen.log 2>/dev/null | tail -6
# 2 atoms + split
[ -e "$ROOT/step_dataset_output/atoms/split.json" ] && echo "[l2] dataset: exists" || {
  run dataset "$GPU" -- $COMMON --dataset_only True || exit 1; }
# GPU track in the background: the baselines on EVERY head (ego and agents) - rule lab (rules, relaxed+exh_nn) with
# the OnsetMLP as the reference, then the AtomFormer (factor attention); test AP per head
gpu_track() {
  run lab_prepare "$GPU" --rule_lab -- $COMMON --lab_prepare_only True --lab_mlp True --lab_eval_split valtest || return
  run lab_rules "$GPU" --rule_lab -- $COMMON --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn \
      --lab_check True --lab_tag l2all
  run lab_former "$GPU" --rule_lab -- $COMMON --lab_mlp_only True --lab_former factor
}
gpu_track &
GPU_PID=$!
# 3 causes
run brake_causes none --brake_causes -- --exp $NAME --machine dgx-jing
sed -n '/^| category/,/^$/p' logs/l2_brake_causes.log
# 4 parallel diagnostics
run approach_profile none --approach_profile -- --exp $NAME --machine dgx-jing &
sleep 2; prim prim_base_w5 &
sleep 2; prim prim_base_w20 --pr_window 20 &
sleep 2; prim truth_h24 --pr_truth True --pr_hyp src/exp_roadpp/hypotheses/brake_h24.json &
sleep 2; run concept_loop none --concept_loop -- --exp $NAME --machine dgx-jing --cp_workers 12 --cp_force_top 3 \
    --cp_exclude "$EXCL" &
wait
INV=$(spec_of concept_loop)
echo "[l2] perception predicates: ${INV:-none}"
# 5 reference with right of way + perception -> agent concepts -> full
prim prim_bkinv_w5 --pr_bk True ${INV:+--pr_inv "$INV"}
PJ=$(md_of prim_bkinv_w5 "prim_rules[a-z0-9_]*"); PJ=${PJ%.md}.json
run agent_concepts none --agent_concepts -- --exp $NAME --machine dgx-jing --ac_workers 16 --ac_missed "$PJ"
AC=$(spec_of agent_concepts)
echo "[l2] agent concepts: ${AC:-none}"
prim prim_full_w5 --pr_bk True ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} &
sleep 2; prim prim_full_w20 --pr_window 20 --pr_bk True ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} &
wait
# 6 failure cases
run fail_viz none --fail_viz -- --exp $NAME --machine dgx-jing --fv_workers 12 --fv_spec "$INV" --fv_num 2 \
    --fv_video True

# 7 every other ego head (AV labels with >= 50 train onsets; HEADS overrides), unchanged code and settings:
#   base (primitives) and bk (+ right of way) at W 5; own = the whole pipeline run for that head: its own perception
#   predicates (concept_loop --cp_head) and agent concepts (agent_concepts --ac_head, relevance on its own residual)
#   at W 5 and 20; xfer = the AV-Brake predicates (do they transfer?)
HEADS=${HEADS:-$(python3 scripts/count_heads.py "$DATA" "$ROOT" 50)}
echo "[l2] other heads: ${HEADS:-none}"
for H in $HEADS; do
  h=$(echo "$H" | tr -c 'A-Za-z0-9\n' '_')
  prim "head_${h}_base" --pr_head "$H" &
  sleep 2; prim "head_${h}_bk" --pr_head "$H" --pr_bk True &
  sleep 2; prim "head_${h}_xfer" --pr_head "$H" --pr_bk True ${INV:+--pr_inv "$INV"} ${AC:+--pr_agent_concepts "$AC"} &
  sleep 2; run "head_${h}_cp" none --concept_loop -- --exp $NAME --machine dgx-jing --cp_workers 12 --cp_head "$H" \
      --cp_force_top 3 --cp_exclude "$EXCL" &
  wait
  INVH=$(spec_of "head_${h}_cp")
  prim "head_${h}_ref" --pr_head "$H" --pr_bk True ${INVH:+--pr_inv "$INVH"}
  PJH=$(md_of "head_${h}_ref" "prim_rules[a-z0-9_]*"); PJH=${PJH%.md}.json
  run "head_${h}_ac" none --agent_concepts -- --exp $NAME --machine dgx-jing --ac_workers 16 --ac_head "$H" \
      --ac_missed "$PJH"
  ACH=$(spec_of "head_${h}_ac")
  prim "head_${h}_own" --pr_head "$H" --pr_bk True ${INVH:+--pr_inv "$INVH"} ${ACH:+--pr_agent_concepts "$ACH"} &
  sleep 2; prim "head_${h}_own_w20" --pr_head "$H" --pr_window 20 --pr_bk True ${INVH:+--pr_inv "$INVH"} \
      ${ACH:+--pr_agent_concepts "$ACH"} &
  wait
done
echo "[l2] waiting for the GPU baselines ($(date '+%F %T'))"
wait $GPU_PID

# summary
OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_l2_all
mkdir -p "$OUT"
{
  echo "# Curriculum L2: ego may turn, vehicles $VR / s, pedestrians $PR / s (L1: straight ego, 0.2 / 0.05)"
  echo; echo "## Causes (brake_causes)"; echo
  sed -n '/^| category/,/^$/p' logs/l2_brake_causes.log
  for step in prim_base_w5 prim_base_w20 prim_bkinv_w5 prim_full_w5 prim_full_w20 truth_h24; do
    p=$(md_of $step "prim_rules[a-z0-9_]*")
    echo; echo "## $step"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/${step}.md"; cp "${p%.md}.json" "$OUT/${step}.json" 2>/dev/null
      grep -E "^(Invented|Background|Learned|Truth concepts)" "$p" | cut -c1-300
      grep -E "^\| (p1|M|A|B|R): |^\| gradient" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
      sed -n '/^## Prediction horizon/,/^## /p' "$p" | sed '$d'
    else
      echo "missing (logs/l2_${step}.log)"; tail -n 12 "logs/l2_${step}.log"
    fi
  done
  echo; echo "## Other ego heads (unchanged code and settings)"; echo
  echo "| head | variant | rules R | event P | event R | FA/min | GBM at R's FA/min (P / R / FA) |"
  echo "|---|---|---|---|---|---|---|"
  for H in $HEADS; do
    h=$(echo "$H" | tr -c 'A-Za-z0-9\n' '_')
    for v in base bk xfer own own_w20; do
      p=$(md_of "head_${h}_${v}" "prim_rules[a-z0-9_]*")
      [ -n "$p" ] && [ -f "$p" ] || { echo "| $H | $v | missing | | | | |"; continue; }
      cp "$p" "$OUT/head_${h}_${v}.md"
      r=$(grep -E "^\| R: " "$p" | awk -F'|' '{print $3"|"$7"|"$8"|"$9}')
      g=$(grep -E "^\| gradient-boosted model at FA/min <= R" "$p" | awk -F'|' '{print $7" /"$8" /"$9}')
      echo "| $H | $v | $r | $g |"
    done
  done
  echo; echo "## Baselines on every head (rule lab: rules vs OnsetMLP; AtomFormer), test AP"; echo
  for step in lab_rules lab_former; do
    echo "### $step"; echo '```'
    sed -n '/accuracy vs size\|per action\|per head AP/,$p' "logs/l2_${step}.log" 2>/dev/null | head -120
    grep -E "macro AP|--lab_mlp_only" "logs/l2_${step}.log" 2>/dev/null | tail -3
    echo '```'
  done
  for step in approach_profile concept_loop agent_concepts fail_viz; do
    p=$(md_of $step "$step")
    echo; echo "## $step"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then cp "$p" "$OUT/${step}.md"; tail -n +2 "$p" | head -80
    else echo "missing (logs/l2_${step}.log)"; fi
  done
} > "$OUT/summary.md"
echo "=================== L2 summary ==================="
grep -E "^## |^\| AV-|^\| (A|R): |^\| gradient-boosted model at FA/min <= R|^\| (approach, straight|approach, turning|pedestrian ahead \(no R1\)|in junction, turning|red / amber light|R1 pedestrian \(injected\)|R3 lead brakes \(injected\)) \| [0-9]+ \| [0-9.]+ \|" "$OUT/summary.md" | head -120
echo "L1 for comparison (W 5): base R event P 0.82 R 0.65 FA 0.48 | GBM 0.86 / 0.72 / 0.38; approach straight 0.21"
echo "L1 full W 20: R 0.80 / 0.71 / 1.04 at 2 s; approach straight 0.43, pedestrian ahead 0.74, turning 0.59"
echo "[l2] all done ($(date '+%F %T')); summary: $OUT/summary.md"
