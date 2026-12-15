#!/usr/bin/env bash
# (2026-12-15) ROAD++ predictability over more heads (tab_roadpp table 7: the mean over the heads): per head three
# prim_rules runs - boxes, + 3D (causal wod3d_c), + 3D with alarms >= 2 s ahead (--pr_min_lead 20) - through a queue
# of PAR parallel jobs; logs/rph_<setting>_<head>.log.
#   screen -dmS rpp_heads bash -c "PAR=8 bash scripts/rpp_heads.sh 2>&1 | tee logs/rpp_heads.log; exec bash"
# Default heads: those with >= ~20 test onsets whose causes can be visible (2026-12-06 boxes-only runs); AV-Stop,
# Car:Stop and veh:Brake have boxes / + 3D already (only their >= 2 s run is added).
set -u
cd "$(dirname "$0")/.."
HEADS=${HEADS:-"AV-Mov Car:MovAway Car:Jun Car:TurLft Car:TurRht Car:Brake Ped:XingFmLft Ped:XingFmRht"}
SETS=${SETS:-"b 3 3l"}; EXTRA_L=${EXTRA_L:-"Car:Stop veh:Brake"}; PAR=${PAR:-8}
W=/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c
mkdir -p logs

job() {   # job <setting> <head>
  local s=$1 H=$2 T=${2/:/_}
  local B="--exp full --machine dgx-jing --pr_workers 8 --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03"
  case $s in
    b)  X="" ;;
    3)  X="--pr_wod3d $W" ;;
    3l) X="--pr_wod3d $W --pr_min_lead 20" ;;
  esac
  local L=logs/rph_${s}_$T.log
  echo "[heads] start $s $H ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $B $X > "$L" 2>&1 \
    && echo "[heads] done  $s $H ($(date '+%F %T'))" || echo "[heads] FAILED $s $H ($L)"
}
export -f job; export W

JOBS=()
for H in $HEADS; do for s in $SETS; do JOBS+=("$s $H"); done; done
for H in $EXTRA_L; do JOBS+=("3l $H"); done
echo "[heads] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[heads] all done ($(date '+%F %T'))"
