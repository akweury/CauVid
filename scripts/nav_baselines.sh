#!/bin/bash
# Every model with the same navigation knowledge (2026-12-06; the user: can the AtomFormer get the navigation
# knowledge too?). --world_preds nav (world_preds w3): the ego's route, right of way, distance / time to the stop line,
# time / distance since it, time to the exit, required deceleration (stop, turn speed) as input atoms "wpe:nav_*" -
# the same knowledge as prim_rules' bk:. Per level (run on the machine that holds its atoms: L2 on felis):
#   1 rule lab prepare (training data with the nav atoms, OnsetMLP)   2 rule-lab rules + MLP (all heads, tag nav)
#   3 AtomFormer (factor)   4 alarm_eval: export the AtomFormer's and the rule-lab rules' ego scores
#   5 prim_rules per ego head (bk: on, timing corrector) with the exported scores (--pr_ext): one event evaluation
#   LEVELS=l2 screen -dmS navbl bash -c "bash scripts/nav_baselines.sh [GPU]; exec bash"
# Logs: logs/nb_*.log; summary: sumo_ped_l2/sync/<time>_nav_baselines_all/summary.md
GPU=${1:-3}
HEADS=${HEADS:-"AV-Brake AV-Stop AV-Mov"}
LEVELS=${LEVELS:-"l1 l2"}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
AEH=$(for h in $HEADS; do printf "av:%s," "$h"; done); AEH=${AEH%,}

level() {   # level <ds> <exp> <run_id>
  local ds=$1 exp=$2 run=$3
  local COMMON="--exp $exp --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $run --world_preds nav"
  local EXP=$OUT_ROOT/$exp/baselines/ego_scores_${run}.json
  step() {  # step <name> <gpu> <args...>
    local n=$1 g=$2; shift 2
    echo "[nb] $ds $n ($(date '+%F %T'))"
    ./run_roadpp_docker.sh --gpu "$g" "$@" > "logs/nb_${ds}_$n.log" 2>&1 || { echo "[nb] $ds $n FAILED, see logs/nb_${ds}_$n.log"; return 1; }
  }
  step prepare "$GPU" --rule_lab -- $COMMON --lab_prepare_only True --lab_mlp True --lab_eval_split valtest || return
  step rules "$GPU" --rule_lab -- $COMMON --lab_mlp True --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_tag nav
  step former "$GPU" --rule_lab -- $COMMON --lab_mlp_only True --lab_former factor
  step export "$GPU" --alarm_eval -- $COMMON --lab_former factor --ae_rules "*_nav" --ae_heads "$AEH" --ae_export "$EXP"
  for H in $HEADS; do
    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$exp" --machine dgx-jing --pr_workers 8 --pr_head "$H" \
        --pr_timing True --pr_ext "$EXP" > "logs/nb_${ds}_${H}.log" 2>&1 || echo "[nb] $ds $H prim FAILED" &
    sleep 3
  done
  wait
  echo "[nb] $ds done ($(date '+%F %T'))"
}
echo "[nb] start ($(date '+%F %T')); levels $LEVELS, heads $HEADS"
for L in $LEVELS; do
  case $L in
    l1) level l1 sumo_ped_l1 20261206-pedl1_nav ;;
    l2) level l2 sumo_ped_l2 20261206-pedl2_nav ;;
  esac
done
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_nav_baselines_all
mkdir -p "$OUT"
{
  echo "# Every model with the navigation knowledge: rules vs GBM vs AtomFormer vs rule-lab rules (world_preds nav)"
  for ds in $LEVELS; do
    echo; echo "## $ds rule lab + MLP (test AP, every head)"; echo '```'
    sed -n '/accuracy vs size\|per action/,$p' "logs/nb_${ds}_rules.log" 2>/dev/null | head -60
    grep -E "macro AP" "logs/nb_${ds}_former.log" 2>/dev/null | tail -2
    echo '```'
    for H in $HEADS; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/nb_${ds}_${H}.log" | tail -1)
      echo; echo "## $ds $H"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${H}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${H}.json" 2>/dev/null
        sed -n '/^## Baselines in the same event/,/^## /p' "$p" | sed '$d'
      else
        echo "missing (logs/nb_${ds}_${H}.log)"; tail -n 12 "logs/nb_${ds}_${H}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md"
echo "without the navigation knowledge for the baselines (20261206-131931, L1 AV-Brake at R's FA/min): rules 0.851,"
echo "GBM 0.938, AtomFormer 0.594, rule-lab rules 0.567 (event recall)"
echo "[nb] all done ($(date '+%F %T')); summary: $OUT/summary.md"
