#!/bin/bash
# Rules vs the baselines in ONE event evaluation (2026-12-06; the user: how far are we from the baselines, the
# AtomFormer). Per level: alarm_eval (GPU) exports the AtomFormer's and the rule-lab rules' per-frame scores of the ego
# heads (trains the AtomFormer first if it is missing); prim_rules (bk: navigation on by default, timing corrector) of
# every ego head in HEADS reads them (--pr_ext): events with the same episodes / lead, thresholds of the baselines set
# on test at R's (and R + timing's) FA/min (favours them), frame offset chosen by their AP. Also the GBM (same atoms).
#   screen -dmS baselines bash -c "bash scripts/baselines.sh [GPU]; exec bash"
# Logs: logs/bl_*.log; summary: sumo_ped_l2/sync/<time>_baselines_all/summary.md
GPU=${1:-3}
HEADS=${HEADS:-"AV-Brake AV-Stop AV-Mov"}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
AEH=$(for h in $HEADS; do printf "av:%s," "$h"; done); AEH=${AEH%,}

level() {   # level <ds> <exp> <run_id> <rule-lab tag>
  local ds=$1 exp=$2 run=$3 tag=$4
  local COMMON="--exp $exp --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $run"
  local EXP=$OUT_ROOT/$exp/baselines/ego_scores_${run}.json
  echo "[bl] $ds AtomFormer / rule-lab scores ($(date '+%F %T'))"
  if ! ./run_roadpp_docker.sh --gpu "$GPU" --alarm_eval -- $COMMON --lab_former factor --ae_rules "*_$tag" \
        --ae_heads "$AEH" --ae_export "$EXP" > "logs/bl_${ds}_ae.log" 2>&1; then
    if grep -q "no AtomFormer" "logs/bl_${ds}_ae.log"; then
      echo "[bl] $ds training the AtomFormer ($(date '+%F %T'))"
      ./run_roadpp_docker.sh --gpu "$GPU" --rule_lab -- $COMMON --lab_mlp_only True --lab_former factor \
          > "logs/bl_${ds}_former.log" 2>&1
      ./run_roadpp_docker.sh --gpu "$GPU" --alarm_eval -- $COMMON --lab_former factor --ae_rules "*_$tag" \
          --ae_heads "$AEH" --ae_export "$EXP" > "logs/bl_${ds}_ae.log" 2>&1 \
          || echo "[bl] $ds alarm_eval FAILED, see logs/bl_${ds}_ae.log"
    else
      echo "[bl] $ds alarm_eval FAILED, see logs/bl_${ds}_ae.log"
    fi
  fi
  for H in $HEADS; do
    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$exp" --machine dgx-jing --pr_workers 8 --pr_head "$H" \
        --pr_timing True --pr_ext "$EXP" > "logs/bl_${ds}_${H}.log" 2>&1 || echo "[bl] $ds $H prim FAILED" &
    sleep 3
  done
  wait
  echo "[bl] $ds done ($(date '+%F %T'))"
}
echo "[bl] start ($(date '+%F %T')); heads $HEADS"
LEVELS=${LEVELS:-"l1 l2"}           # e.g. LEVELS=l2 (the L2 atoms live on felis, the machine of ped_l2.sh)
for L in $LEVELS; do
  case $L in
    l1) level l1 sumo_ped_l1 20261204-pedl1_lab pedl1 ;;
    l2) level l2 sumo_ped_l2 20261206-pedl2 l2all ;;
  esac
done
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_baselines_all
mkdir -p "$OUT"
{
  echo "# Rules vs GBM vs AtomFormer vs rule-lab rules, one event evaluation (L1, L2)"
  for ds in $LEVELS; do
    for H in $HEADS; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/bl_${ds}_${H}.log" | tail -1)
      echo; echo "## $ds $H"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${H}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${H}.json" 2>/dev/null
        sed -n '/^## Baselines in the same event/,/^## /p' "$p" | sed '$d'
      else
        echo "missing (logs/bl_${ds}_${H}.log)"; tail -n 12 "logs/bl_${ds}_${H}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md"
echo "[bl] all done ($(date '+%F %T')); summary: $OUT/summary.md"
