#!/bin/bash
# (2026-12-12) After conf_bench built a dataset: its do-pairs, then the four method / baseline runs (frozen, noint,
# GBM + ban, former + ban) of conf_noise.sh, without watching. Waits until <prefix><R>'s atoms split.json exists and
# its generation finished, makes <prefix><R>_do (unless it exists), then starts the four screens g<R>_<tag>.
#   R=100 PREFIX=sumo_confg_ CFG=confg CAUSE=vehc DIST=vehd CLASS=veh NOISE_ARG="--pr_obj_drop vehc:" \
#     screen -dmS chain_g100 bash -c "bash scripts/int_chain.sh 2>&1 | tee logs/chain_g100.log; exec bash"
source "$(dirname "$0")/storage_env.sh"
R=${R:-100}; PREFIX=${PREFIX:-sumo_confg_}; CFG=${CFG:-confg}
CAUSE=${CAUSE:-vehc}; DIST=${DIST:-vehd}; CLASS=${CLASS:-veh}
NOISE_ARG=${NOISE_ARG:-"--pr_obj_drop vehc:"}; NOISES=${NOISES:-"0 0.1 0.3"}  # (2026-12-14) + 0.3; WORKERS=${WORKERS:-12}
TAG0=${TAG0:-g$R}               # screen names <TAG0>_<tag>
RUNS=${RUNS:-"frozen noint gban fban"}   # (2026-12-12) which of the four runs
NAME=$PREFIX$R
ROOT=$CAUVID_STORAGE/CauVid_output/roadpp
DATA=$CAUVID_STORAGE/CauVid_Data/synthetic
log() { echo "[chain $NAME] $* ($(date '+%F %T'))"; }
mkdir -p logs

# (2026-12-14) a new machine: docker image, atoms (pulled from the shared copy if needed); 1 = stop, 2 = not built yet
bash scripts/preflight.sh $NAME ${NAME}_flip; pf=$?
[ $pf -eq 1 ] && { log "preflight failed, stopping"; exit 1; }
log "waiting for the atoms split.json of $NAME and ${NAME}_flip (2026-12-12: the flip runs were skipped when only $NAME waited) and the generation"
until [ -f "$ROOT/$NAME/step_dataset_output/atoms/split.json" ] && \
      [ -f "$ROOT/${NAME}_flip/step_dataset_output/atoms/split.json" ] && \
      grep -qE '"stop": "(targets|--num)' "$DATA/$NAME/meta/generation.json" 2>/dev/null; do sleep 120; done
log "dataset ready"

if [ -f "$DATA/${NAME}_do/meta/do_split.json" ]; then
  log "do-pairs exist"
else
  log "do-pairs ${NAME}_do"
  ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name ${NAME}_do --do_from $NAME \
      --do_split_file "$CAUVID_STORAGE_CT/CauVid_output/roadpp/$NAME/step_dataset_output/atoms/split.json" \
      --workers 8 > logs/chain_${NAME}_do.log 2>&1 || { log "do-pairs FAILED (logs/chain_${NAME}_do.log)"; exit 1; }
fi
[ -f "$DATA/${NAME}_do/meta/do_split.json" ] || { log "no do_split.json after the do step"; exit 1; }

B="--pr_audit True --pr_audit_ref configs/hyp/audit_$CFG.json --pr_hyp configs/hyp/trace_$CFG.json --pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_cs_cause_agent $CAUSE"
I="--pr_int ${NAME}_do --pr_int_agent $DIST --pr_int_class $CLASS --pr_int_k 2 --pr_int_on_request True"
for T in $RUNS; do
  case $T in
    frozen) X="$B $I" ;;
    noint) X="$B --pr_do_eval_from ${NAME}_do" ;;
    gban) X="$B $I --pr_gbm_int ban" ;;
    fban) X="$B $I --pr_baseline_model former --pr_gbm_int ban" ;;
  esac
  screen -dmS ${TAG0}_$T bash -c "PREFIX=$PREFIX RHOS=$R NOISES='$NOISES' NOISE_ARG='$NOISE_ARG' WORKERS=$WORKERS TAG=_$T EXTRA='$X' bash scripts/conf_noise.sh; exec bash"
  log "started screen ${TAG0}_$T"
done
