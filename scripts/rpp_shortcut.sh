#!/usr/bin/env bash
# (2026-12-15) R1: the real-data shortcut benchmark on ROAD++ clips (scripts/shortcut_clips.py; datasets synthetic/
# rpp_sc_<d>, do-pairs rpp_sc_<d>_do_f<k>). Per distractor D, fold k, rho and run type one prim_rules run (AV-Stop);
# the runs go through a queue of PAR parallel jobs; logs/sc_<d>_f<k>_<rho>_<run>.log.
# Distractors (DS): lpark = veh:LftParking, rpav = ped:RhtPav, rpark = veh:rightParking (2026-12-15, P0: the second
#   vehicle D, OR_MH 1.21 [.91, 1.58]). rpark is cut as lpark (exp config src/exp_roadpp/exp_config/rpp_sc_rpark.json):
#     docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
#       python scripts/shortcut_clips.py --d veh:rightParking --name rpp_sc_rpark
#   (+ --wod3d /storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c only if lpark was cut with it, i.e. if
#   /storage-01/ml-jsha/CauVid_Data/synthetic/rpp_sc_lpark/wod3d exists)
# Run types (as scripts/int_chain.sh):
#   ours       rules + interventions when the audit requests one (--pr_int_on_request True)
#   forced     rules + interventions always (the request skipped)
#   noint      rules without interventions (the do-pairs only evaluated)
#   gban       the GBM with our no-effect verdict (banned atoms removed)
#   fplain     the Transformer without interventions (GPU)
#   clean      rules / GBM trained on the natural distribution (split_nat_f<k>_rev: natural train, reversed test;
#              once per fold, rho "nat")
#   (2026-12-15, P0 controls)
#   fclean     the Transformer on the natural train split (split_nat_f<k>_rev; once per fold, rho "nat", GPU)
#   cleanours  ours on the natural train split (split_nat_f<k>_rev; once per fold, rho "nat"): does the audit request
#              an intervention without a shortcut, does its ban cost recall (the audit's selectivity)
#   rban<s>    forced, but a random ban of the same size from the stems unrelated to D (--pr_int_random_ban <s>, seed
#              s; rban1 rban2): is the FA drop the removal of D or only a smaller language
#   fban       the Transformer with our ban (--pr_baseline_model former --pr_gbm_int ban, forced; GPU)
# Every run gets --pr_tag sc_<d>_f<k>_<rho>_<run> (rho 100 / 90 / nat; prim_rules.json "tag", read by r1_table.py).
# Use (on the host, in screen):
#   screen -dmS sc_queue bash -c "DS='lpark rpav' FOLDS='0 1 2' RUNS='ours forced noint gban fplain clean' PAR=8 GPU=0 \
#       bash scripts/rpp_shortcut.sh 2>&1 | tee logs/sc_queue.log; exec bash"
#   P0 controls: DS=lpark RHOS=100 RUNS='rban1 rban2 cleanours' ...; the second vehicle D: DS=rpark (default RUNS)
#   debug first: DS=lpark FOLDS=0 RHOS=100 RUNS=noint PAR=1 bash scripts/rpp_shortcut.sh
#   DRY=1: print the commands only (nothing runs), e.g. DRY=1 PAR=1 RUNS='rban1 fban' bash scripts/rpp_shortcut.sh
# Summary of the finished runs: bash scripts/rpp_shortcut.sh summary [r1_table.py args] (scripts/r1_table.py in the
#   cauvid-pipeline image: real fold ids, budgets, CIs); the old grep of the prim_rules.md budget rows: summary_md
# D hygiene (P0): bash scripts/rpp_shortcut.sh stats - per DS the per-fold shortcut_stats on the fold's train + val
#   videos only (--unit clip --ego_speed_strata 3 --fold_meta <dataset>/meta; CPU, STATS_WORKERS (16) workers; the
#   Waymo ego speed of STATS_WOD3D (default roadpp/wod3d_c) if that folder exists; logs/sc_stats_<d>.log)
set -u
cd "$(dirname "$0")/.."
DS=${DS:-"lpark rpav"}; FOLDS=${FOLDS:-"0 1 2"}; RHOS=${RHOS:-"100 90"}
RUNS=${RUNS:-"ours forced noint gban fplain clean"}; PAR=${PAR:-8}; GPU=${GPU:-0}; WORKERS=${WORKERS:-6}
WOD3D=${WOD3D:-}               # e.g. /storage-01/ml-jsha/CauVid_Data/synthetic/rpp_sc_lpark/wod3d (per D: see below)
DRY=${DRY:-0}                  # (2026-12-15) 1: print the commands instead of running them
ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
mkdir -p logs

ds_of() {   # (2026-12-15) ds_of <d> -> "<exp> <class of D>" (exp config src/exp_roadpp/exp_config/<exp>.json)
  case $1 in
    lpark) echo "rpp_sc_lpark veh" ;;     # veh:LftParking
    rpav)  echo "rpp_sc_rpav ped" ;;      # ped:RhtPav
    rpark) echo "rpp_sc_rpark veh" ;;     # veh:rightParking
    *) return 1 ;;
  esac
}

run() {   # (2026-12-15) run <log | -> <cmd ...>: the output to the log ("-": stdout); DRY=1 prints the command instead
  local L=$1; shift
  if [ "$DRY" = 1 ]; then
    printf '[dry]'; printf ' %q' "$@"; [ "$L" = - ] || printf ' > %s' "$L"; echo; return 0
  fi
  if [ "$L" = - ]; then "$@"; else "$@" > "$L" 2>&1; fi
}

job() {   # job <d> <fold> <rho> <run>
  local d=$1 k=$2 r=$3 t=$4 m
  m=$(ds_of "$d") || { echo "[sc] unknown D $d"; return 1; }
  local E=${m% *} C=${m#* } DO=rpp_sc_${d}_do_f$k TAG=sc_${d}_f${k}_${r}_$t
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
    cleanours) X="$I --pr_int_on_request True"; SP=$ROOT/$E/meta/split_nat_f${k}_rev.json ;;
    rban[0-9]*) X="$I --pr_int_on_request False --pr_int_random_ban ${t#rban}" ;;
    fban)   X="$I --pr_int_on_request False --pr_baseline_model former --pr_gbm_int ban"; G=$GPU ;;
    fclean) X="--pr_do_eval_from $DO --pr_baseline_model former"; G=$GPU; SP=$ROOT/$E/meta/split_nat_f${k}_rev.json ;;   # the Transformer on the natural train (clean reference)
    *) echo "unknown run $t"; return 1 ;;
  esac
  local L=logs/$TAG.log
  [ "$DRY" = 1 ] || echo "[sc] start $d f$k rho$r $t ($(date '+%F %T'))"
  run "$L" ./run_roadpp_docker.sh --gpu "$G" --prim_rules -- $B --pr_split_file "$SP" --pr_tag "$TAG" $X \
    || { echo "[sc] FAILED $d f$k rho$r $t ($L)"; return 0; }
  [ "$DRY" = 1 ] || echo "[sc] done  $d f$k rho$r $t ($(date '+%F %T'))"
}
export -f job ds_of run; export ROOT WORKERS GPU WOD3D DRY

if [ "${1:-}" = summary ]; then       # (2026-12-15) the R1 tables of every tagged run (scripts/r1_table.py)
  shift
  run - docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w cauvid-pipeline \
    python scripts/r1_table.py --root /storage-01/ml-jsha/CauVid_output/roadpp "$@"
  exit $?
fi

if [ "${1:-}" = summary_md ]; then    # the R + T vs GBM budget rows of every finished run
  for L in logs/sc_*_f*_*.log; do
    p=$(grep -oE "/storage-0[12]/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "$L" | tail -1)
    echo; echo "## $(basename "$L" .log)"; [ -n "$p" ] && [ -f "$p" ] || { echo "(not finished)"; continue; }
    echo "$p"
    sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
    grep -E "^\[Prim\] interventions on request|no effect|banned" "$L" | tail -3
  done
  exit 0
fi

if [ "${1:-}" = stats ]; then         # (2026-12-15, P0) D hygiene: per DS shortcut_stats per fold, train videos only
  W3S=${STATS_WOD3D-/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c}
  for d in $DS; do
    m=$(ds_of "$d") || { echo "[sc] unknown D $d"; continue; }
    A=(--heads AV-Stop --unit clip --ego_speed_strata 3 --fold_meta "$ROOT/${m% *}/meta"
       --folds "$(echo $FOLDS | tr ' ' ,)" --workers "${STATS_WORKERS:-16}")
    [ -n "$W3S" ] && [ -d "$W3S" ] && A+=(--wod3d "$W3S")
    [ "$DRY" = 1 ] || echo "[sc] stats $d ($(date '+%F %T'))"
    run "logs/sc_stats_$d.log" docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w \
      cauvid-pipeline python scripts/shortcut_stats.py "${A[@]}" || echo "[sc] FAILED stats $d (logs/sc_stats_$d.log)"
  done
  exit 0
fi

JOBS=()
for d in $DS; do for k in $FOLDS; do
  for t in $RUNS; do
    case $t in clean|cleanours|fclean) JOBS+=("$d $k nat $t"); continue ;; esac     # once per fold (natural train)
    for r in $RHOS; do JOBS+=("$d $k $r $t"); done
  done
done; done
echo "[sc] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[sc] all done ($(date '+%F %T')); summary: bash scripts/rpp_shortcut.sh summary"
