#!/usr/bin/env bash
# (2026-12-15) ROAD++ predictability over all heads with enough events (tab_roadpp table 7: the mean over the heads).
# 1. scripts/roadpp_heads.py counts the onsets of every head per split (prim_rules' definitions) and selects those
#    with train >= MIN_TRAIN and test >= MIN_TEST onsets (the others: too few events, not run);
# 2. per selected head three prim_rules runs - boxes (b), + 3D (3, causal wod3d_c), + 3D with alarms >= 2 s ahead
#    (3l, --pr_min_lead 20) - through a queue of PAR parallel jobs; logs/rph_<setting>_<head>.log.
#   screen -dmS rpp_heads bash -c "PAR=8 bash scripts/rpp_heads.sh 2>&1 | tee logs/rpp_heads.log; exec bash"
# HEADS="..." skips the count. Runs that exist already (SKIP, setting:head) are not repeated.
set -u
cd "$(dirname "$0")/.."
MIN_TRAIN=${MIN_TRAIN:-50}; MIN_TEST=${MIN_TEST:-20}; SETS=${SETS:-"b 3 3l"}; PAR=${PAR:-8}
SKIP=${SKIP:-"b:AV-Stop 3:AV-Stop b:Car:Stop 3:Car:Stop"}
W=/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c
mkdir -p logs

if [ -z "${HEADS:-}" ]; then
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w cauvid-pipeline \
    python scripts/roadpp_heads.py --min_train "$MIN_TRAIN" --min_test "$MIN_TEST" > logs/roadpp_heads.log 2>&1 \
    || { echo "[heads] count FAILED (logs/roadpp_heads.log)"; exit 1; }
  HEADS=$(tail -1 logs/roadpp_heads.log)
  sed -n '/^head |/,/^\[heads\]/p' logs/roadpp_heads.log
fi
echo "[heads] heads: $HEADS"

job() {   # job <setting> <head>
  local s=$1 H=$2 T=${2/:/_}
  local B="--exp full --machine dgx-jing --pr_workers 8 --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03"
  local X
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
for H in $HEADS; do for s in $SETS; do
  case " $SKIP " in *" $s:$H "*) continue ;; esac
  JOBS+=("$s $H")
done; done
echo "[heads] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[heads] all done ($(date '+%F %T'))"
