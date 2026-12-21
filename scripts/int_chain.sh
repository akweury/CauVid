#!/bin/bash
# (2026-12-12) After conf_bench built a dataset: its do-pairs, then the four method / baseline runs (frozen, noint,
# GBM + ban, former + ban) of conf_noise.sh, without watching. Waits until <prefix><R>'s atoms split.json exists and
# its generation finished, makes <prefix><R>_do (unless it exists), then starts the four screens g<R>_<tag>.
#   R=100 PREFIX=sumo_confg_ CFG=confg CAUSE=vehc DIST=vehd CLASS=veh NOISE_ARG="--pr_obj_drop vehc:" \
#     screen -dmS chain_g100 bash -c "bash scripts/int_chain.sh 2>&1 | tee logs/chain_g100.log; exec bash"
#   V2 cause side (2026-12-14): DO_TARGET=cause DIST=__tl__ CLASS=tl TAG0=tlc100 RUNS="frozen gdata" ...
source "$(dirname "$0")/storage_env.sh"
R=${R:-100}; PREFIX=${PREFIX:-sumo_confg_}; CFG=${CFG:-confg}
CAUSE=${CAUSE:-vehc}; DIST=${DIST:-vehd}; CLASS=${CLASS:-veh}
NOISE_ARG=${NOISE_ARG:-"--pr_obj_drop vehc:"}; WORKERS=${WORKERS:-12}
NOISES=${NOISES:-"0 0.1 0.3"}   # (2026-12-14) + 0.3
DO_TARGET=${DO_TARGET:-distractor}   # (2026-12-14) cause: do(cause) pairs <name>_docause (V2: the ego's light
                                     # forced red / green), prim_rules --pr_int_mode cause; DIST=__tl__ CLASS=tl
TAG0=${TAG0:-g$R}               # screen names <TAG0>_<tag>
RUNS=${RUNS:-"frozen noint gban fban"}   # (2026-12-12) which runs; gdata (2026-12-14): GBM + the do-pair rows
NAME=$PREFIX$R
if [ "$DO_TARGET" = cause ]; then DO=${NAME}_docause; SFX=_cause; else DO=${NAME}_do; SFX=; fi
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
      { grep -qE '"stop": "(targets|--num)' "$DATA/$NAME/meta/generation.json" 2>/dev/null || \
        ! grep -q '"stop"' "$DATA/$NAME/meta/generation.json" 2>/dev/null; }; do sleep 120; done
# (2026-12-14) a dataset from before 2026-12-12 (E1, B1b) has no "stop" in generation.json: complete, no wait
log "dataset ready"

if [ -f "$DATA/$DO/meta/do_split.json" ]; then
  log "do-pairs exist ($DO)"
else
  log "do-pairs $DO (do($DO_TARGET))"
  ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name $DO --do_from $NAME --do_target $DO_TARGET \
      --do_split_file "$CAUVID_STORAGE_CT/CauVid_output/roadpp/$NAME/step_dataset_output/atoms/split.json" \
      --workers 8 > logs/chain_$DO.log 2>&1 || { log "do-pairs FAILED (logs/chain_$DO.log)"; exit 1; }
fi
[ -f "$DATA/$DO/meta/do_split.json" ] || { log "no do_split.json after the do step"; exit 1; }

B="--pr_audit True --pr_audit_ref configs/hyp/audit_$CFG.json --pr_hyp configs/hyp/trace_$CFG.json --pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75"
# (2026-12-14) CAUSE=none: the cause is not an agent (E1: junction control, bk) - no strongest-shortcut CS run
[ "$CAUSE" != none ] && B="$B --pr_cs_cause_agent $CAUSE"
I="--pr_int $DO --pr_int_agent $DIST --pr_int_class $CLASS --pr_int_k 2 --pr_int_on_request True"
# (2026-12-21) INT_SEED=s: the do-pairs shuffled with seed s before the brakes-first order (another k = 2 pairs); the
# summaries get the suffix _s<s> (scripts/bb_table.py reads them as seeds)
if [ -n "${INT_SEED:-}" ]; then I="$I --pr_int_seed $INT_SEED"; SFX="${SFX}_s$INT_SEED"; fi
for T in $RUNS; do
  case $T in
    frozen) X="$B $I" ;;
    noint) X="$B --pr_do_eval_from $DO" ;;
    gdata) X="$B $I --pr_gbm_int data" ;;
    gban) X="$B $I --pr_gbm_int ban" ;;
    # (2026-12-21) the black box finds the shortcut by itself: the observational GBM / Transformer ranks the agent
    # classes by grouped permutation importance on val, do(class) runs only if CLASS is its top class, then the same
    # verification and ban as ours, applied to the black box (the fair "black box + XAI" baseline of direction 1)
    gbb) X="$B $I --pr_gbm_int ban --pr_bb_discover gbm" ;;
    fbb) X="$B $I --pr_baseline_model former --pr_gbm_int ban --pr_bb_discover former" ;;
    fban) X="$B $I --pr_baseline_model former --pr_gbm_int ban" ;;
    fplain) X="$B --pr_do_eval_from $DO --pr_baseline_model former" ;;   # (2026-12-14) the Transformer without
                                    # the intervention information (as noint for the rules, plain GBM for the GBM)
  esac
  G=none; case $T in fban|fplain|fbb) G=${FBAN_GPU:-none} ;; esac     # (2026-12-14) the former on a GPU: FBAN_GPU=0
  # (2026-12-14) at most FBAN_PAR former jobs at once on that GPU: 6 at once ran out of memory (40 GB and 80 GB cards)
  P=${PAR:-8}; case $T in fban|fplain|fbb) P=${FBAN_PAR:-2} ;; esac
  C="PAR=$P GPU=$G PREFIX=$PREFIX RHOS=$R NOISES='$NOISES' NOISE_ARG='$NOISE_ARG' WORKERS=$WORKERS TAG=_$T$SFX EXTRA='$X' bash scripts/conf_noise.sh"
  # (2026-12-14) FG=1: run in this shell, one after the other (several datasets queued on one GPU without OOM)
  if [ "${FG:-0}" = 1 ]; then log "running ${TAG0}_$T"; bash -c "$C"; log "done ${TAG0}_$T"
  else screen -dmS ${TAG0}_$T bash -c "$C; exec bash"; log "started screen ${TAG0}_$T"; fi
done
