#!/usr/bin/env bash
# (2026-12-15) R1: the real-data shortcut benchmark on ROAD++ clips (scripts/shortcut_clips.py; datasets synthetic/
# rpp_sc_<d>, do-pairs rpp_sc_<d>_do_f<k>). Per distractor D, fold k, rho and run type one prim_rules run (AV-Stop);
# the runs go through a queue of PAR parallel jobs; logs/sc_<d>_f<k>_<rho>_<run>.log.
# Run types (as scripts/int_chain.sh):
#   ours    rules + interventions when the audit requests one (--pr_int_on_request True)
#   forced  rules + interventions always (the request skipped)
#   noint   rules without interventions (the do-pairs only evaluated)
#   gban    the GBM with our no-effect verdict (banned atoms removed)
#   fplain  the Transformer without interventions (GPU)
#   clean   rules / GBM trained on the natural distribution (split_nat_f<k>; once per fold, rho ignored)
# Use (on the host, in screen):
#   screen -dmS sc_queue bash -c "DS='lpark rpav' FOLDS='0 1 2' RUNS='ours forced noint gban fplain clean' PAR=8 GPU=0 \
#       bash scripts/rpp_shortcut.sh 2>&1 | tee logs/sc_queue.log; exec bash"
#   debug first: DS=lpark FOLDS=0 RHOS=100 RUNS=noint PAR=1 bash scripts/rpp_shortcut.sh
# Summary of the finished runs: bash scripts/rpp_shortcut.sh summary
set -u
cd "$(dirname "$0")/.."
DS=${DS:-"lpark rpav"}; FOLDS=${FOLDS:-"0 1 2"}; RHOS=${RHOS:-"100 90"}
RUNS=${RUNS:-"ours forced noint gban fplain clean"}; PAR=${PAR:-8}; GPU=${GPU:-0}; WORKERS=${WORKERS:-6}
WOD3D=${WOD3D:-}               # e.g. /storage-01/ml-jsha/CauVid_Data/synthetic/rpp_sc_lpark/wod3d (per D: see below)
ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
mkdir -p logs

job() {   # job <d> <fold> <rho> <run>
  local d=$1 k=$2 r=$3 t=$4
  local E=rpp_sc_$d DO=rpp_sc_${d}_do_f$k C=veh; [ "$d" = rpav ] && C=ped
  local SP=$ROOT/$E/meta/split_rho${r}_f$k.json
  local B="--exp $E --machine dgx-jing --pr_workers $WORKERS --pr_head AV-Stop --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03 --pr_audit True --pr_calib_exclude dstr"
  [ -n "$WOD3D" ] && B="$B --pr_wod3d $ROOT/$E/wod3d"
  local I="--pr_int $DO --pr_int_agent dstr --pr_int_class $C --pr_int_k 2 --pr_int_brakes_first False"
  local X G=none
  case $t in
    ours)   X="$I --pr_int_on_request True" ;;
    forced) X="$I --pr_int_on_request False" ;;
    noint)  X="--pr_do_eval_from $DO" ;;
    gban)   X="$I --pr_int_on_request False --pr_gbm_int ban" ;;
    fplain) X="--pr_do_eval_from $DO --pr_baseline_model former"; G=$GPU ;;
    clean)  X="--pr_do_eval_from $DO"; SP=$ROOT/$E/meta/split_nat_f${k}_rev.json ;;   # natural train, reversed test
    *) echo "unknown run $t"; return 1 ;;
  esac
  local L=logs/sc_${d}_f${k}_${r}_$t.log
  echo "[sc] start $d f$k rho$r $t ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$G" --prim_rules -- $B --pr_split_file "$SP" $X > "$L" 2>&1 \
    && echo "[sc] done  $d f$k rho$r $t ($(date '+%F %T'))" || echo "[sc] FAILED $d f$k rho$r $t ($L)"
}
export -f job; export ROOT WORKERS GPU WOD3D

if [ "${1:-}" = summary ]; then       # the R + T vs GBM budget rows of every finished run
  for L in logs/sc_*_f*_*.log; do
    p=$(grep -oE "/storage-0[12]/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "$L" | tail -1)
    echo; echo "## $(basename "$L" .log)"; [ -n "$p" ] && [ -f "$p" ] || { echo "(not finished)"; continue; }
    echo "$p"
    sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
    grep -E "^\[Prim\] interventions on request|no effect|banned" "$L" | tail -3
  done
  exit 0
fi

JOBS=()
for d in $DS; do for k in $FOLDS; do
  for t in $RUNS; do
    if [ "$t" = clean ]; then JOBS+=("$d $k nat $t"); continue; fi
    for r in $RHOS; do JOBS+=("$d $k $r $t"); done
  done
done; done
echo "[sc] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[sc] all done ($(date '+%F %T')); summary: bash scripts/rpp_shortcut.sh summary"
