#!/bin/bash
# Overnight run (2026-12-02): the shift benchmark sumo_shift_v3. Does a spurious cue (the lead's IncatLft, useful in
# environment A, useless in B, reversed in the flip test) hurt the neural model more than the rules, and does the
# per-environment invariance check (--lab_env_check) keep the rules from using it?
#
# Two exps with the same train / val videos: sumo_shift_v3 (test = held-out A/B videos) and sumo_shift_v3_flip
# (test = flip videos), one GPU each, in parallel. Per exp, in order:
#   1. dataset (step_dataset)   2. rule lab data + row sample (--lab_prepare_only)
#   3. rules, no env check      4. rules + env check z 2.5   5. rules + env check z 4   6. AtomFormer (factor)
# Heads: av:AV-Brake (R3's head, the cue acts here) and av:AV-Mov (a control: no shift expected).
# Logs: logs/shift3_<exp>_<step>.log; summary: logs/shift3_summary.txt (written at the end).
# Run from the repo root:  screen -dmS shift3 bash scripts/shift_night.sh [GPU_IID] [GPU_FLIP]
GPU_IID=${1:-2}
GPU_FLIP=${2:-3}
RID=20261202-shift3_lab
HEADS=av:AV-Brake,av:AV-Mov
RULES="--lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_heads $HEADS"
mkdir -p logs

chain() {   # chain <exp> <gpu>: the steps of one exp; a failed data step stops it, a failed model step does not
  local E=$1 G=$2
  local C="--exp $E --machine dgx-jing --shape_phases True"
  local L="logs/shift3_${E}"
  run() {   # run <step name> <docker args...>
    local name=$1; shift
    echo "[shift3] $E: $name ($(date '+%F %T'))"
    ./run_roadpp_docker.sh --gpu "$G" "$@" > "${L}_${name}.log" 2>&1
    local rc=$?
    [ $rc -ne 0 ] && echo "[shift3] $E: $name FAILED (exit $rc), see ${L}_${name}.log"
    return $rc
  }
  run dataset -- $C --dataset_only True || return 1
  run prepare --rule_lab -- $C --run_id $RID --lab_prepare_only True --lab_mlp False || return 1
  run rules --rule_lab -- $C --run_id $RID $RULES
  run rules_env2.5 --rule_lab -- $C --run_id $RID $RULES --lab_env_check True --lab_env_z 2.5
  run rules_env4 --rule_lab -- $C --run_id $RID $RULES --lab_env_check True --lab_env_z 4
  run former --rule_lab -- $C --run_id $RID --lab_mlp_only True --lab_former factor --lab_heads $HEADS
  echo "[shift3] $E: done ($(date '+%F %T'))"
}

echo "[shift3] start ($(date '+%F %T')): sumo_shift_v3 on GPU $GPU_IID, sumo_shift_v3_flip on GPU $GPU_FLIP"
chain sumo_shift_v3 "$GPU_IID" &
chain sumo_shift_v3_flip "$GPU_FLIP" &
wait

S=logs/shift3_summary.txt
{
  echo "# shift3 summary ($(date '+%F %T')); heads $HEADS; test: sumo_shift_v3 = held-out A/B, _flip = flip videos"
  for E in sumo_shift_v3 sumo_shift_v3_flip; do
    for name in rules rules_env2.5 rules_env4 former; do
      f="logs/shift3_${E}_${name}.log"
      echo; echo "=== $E / $name"
      [ -f "$f" ] || { echo "(no log)"; continue; }
      grep -h "environments\|dropped z\|check videos:" "$f" | head -25
      grep -h -A 8 "\[Rule lab\] eval =" "$f"
      grep -h -A 6 "per action" "$f"
      grep -h "\-\-lab_mlp_only:" "$f"
      grep -h "Traceback\|Error" "$f" | tail -3
    done
  done
} > "$S"
echo "[shift3] all done ($(date '+%F %T')); summary: $S"
