#!/bin/bash
# Controlled confounding benchmark, pair 1 (2026-12-08; direction 1: tell a shortcut from the true rule when both are
# equally predictive in the observational data, with few interventions). Cause C: the ego must stop at the junction
# (all-way stop, or the side road of a priority junction; the ego straight, no other traffic). Distractor D: one
# pedestrian walking along the sidewalk near the junction, never crossing (it causes no brake). Per rho = P(D | C) in
# the train videos (P(D | not C) = 1 - rho), a dataset sumo_conf<rho> (sumo_gen --confound rho; 80% train-role
# videos, 10% with C and D independent, 10% swapped) and two exps on the same train / val:
#   sumo_conf<rho>       test = C, D independent        sumo_conf<rho>_flip   test = P(D | C), P(D | not C) swapped
# Then brake_causes and prim_rules AV-Brake (R + timing vs GBM, fixed budgets, per-cause recall) on both.
#   RHOS="100 90 75" GPUS="5 6 7" bash scripts/conf_bench.sh       (one screen per rho: cb_<rho>)
# Results: <prefix><rho>/sync/<time>_conf_bench/summary.md (default prefix sumo_conf2_; check the distractor's
# visibility first: python3 scripts/conf_check.py /storage-01/ml-jsha/CauVid_Data/synthetic/sumo_conf2_100)
RHOS=(${RHOS:-100 90 75})
GPUS=(${GPUS:-5 6 7})
BRAKES=${BRAKES:-1500}
GEN_FLAGS=${GEN_FLAGS:-}         # further sumo_gen flags (2026-12-10, B1: GEN_FLAGS="--confound_kind pedped" PREFIX=sumo_confp_)
PREFIX=${PREFIX:-sumo_conf2_}     # v2 (2026-12-09): the distractor 2-12 m from the junction, ahead of the ego (v1:
                                  # sumo_conf<rho>, mostly behind the ego at the brake)
source "$(dirname "$0")/storage_env.sh"            # (2026-12-12) /storage-01 or /storage-02 (storage_mirror.sh)
mkdir -p logs
one() {         # one <rho percent> <gpu> <brake onsets> <dataset prefix> [sumo_gen flags]
  local R=$1 G=$2 B=$3 NAME=$4$1 GF=$5        # (the screen's shell has none of this script's variables)
  local DATA=$CAUVID_STORAGE/CauVid_Data/synthetic/$NAME ROOT=$CAUVID_STORAGE/CauVid_output/roadpp
  local L=logs/cb_$NAME
  log() { echo "[cb $NAME] $* ($(date '+%F %T'))"; }
  run() { local step=$1 gpu=$2; shift 2; log "$step"
    ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "${L}_${step}.log" 2>&1 || { log "$step FAILED (${L}_${step}.log)"; return 1; }; }
  local RHO=$(awk "BEGIN{print $R/100}")
  if grep -qE '"stop": "(targets|--num)' "$DATA/meta/generation.json" 2>/dev/null; then log "gen: exists"; else
    run gen none --sumo_gen -- --name $NAME --maps 40 --confound $RHO --targets "av:AV-Brake=$B" --num 8000 \
        --workers 8 $GF || return 1; fi
  grep "confound split" "${L}_gen.log" 2>/dev/null | tail -1
  for E in $NAME ${NAME}_flip; do
    [ -e "$ROOT/$E/step_dataset_output/atoms/split.json" ] && log "dataset $E: exists" || \
      run dataset_$E "$G" -- --exp $E --machine dgx-jing --shape_phases True --num_epochs 100 \
          --run_id 20261208-$E --dataset_only True || return 1
  done
  run brake_causes none --brake_causes -- --exp $NAME --machine dgx-jing
  mkdir -p "$ROOT/${NAME}_flip/sync" && cp -r $(ls -d $ROOT/$NAME/sync/*_brake_causes | tail -1) "$ROOT/${NAME}_flip/sync/"
  for E in $NAME ${NAME}_flip; do
    run prim_$E none --prim_rules -- --exp $E --machine dgx-jing --pr_workers 8 --pr_head AV-Brake \
        --pr_timing True --pr_scorecard False & sleep 3
  done
  wait
  local OUT=$ROOT/$NAME/sync/$(date '+%Y%m%d-%H%M%S')_conf_bench
  mkdir -p "$OUT"
  {
    echo "# Confounding, rho $RHO ($NAME $GF): pair 1 must stop vs a sidewalk pedestrian; B1 (--confound_kind pedped) a crossing vs a sidewalk pedestrian"
    grep "confound split" "${L}_gen.log" | tail -1
    for E in $NAME ${NAME}_flip; do
      p=$(host_path "$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "${L}_prim_$E.log" | tail -1)")
      echo; echo "## $E (test: $([ $E = $NAME ] && echo 'C, D independent' || echo 'swapped'))"; echo
      [ -n "$p" ] && [ -f "$p" ] || { echo "missing (${L}_prim_$E.log)"; tail -n 12 "${L}_prim_$E.log"; continue; }
      cp "$p" "$OUT/prim_rules_$E.md"; cp "${p%.md}.json" "$OUT/prim_rules_$E.json"
      grep -E "^\| R: A \+ residual rules" "$p" | awk -F'|' '{print "R: " $3 " rules"}'
      sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
      sed -n '/^#### Recall per brake cause at the fixed/,/^| cause | test onsets | R |/p' "$p" | grep -E "^\|" \
          | grep -v "| R + timing | GBM |"
      echo; sed -n '/^### Form A rules/,/^### Form B/p' "$p" | grep -E "^\| [0-9]" | cut -d'|' -f3,6,7,8 | head -12
    done
  } > "$OUT/summary.md"
  log "done; summary: $OUT/summary.md (./sync_results.sh -e $NAME)"
}
for k in "${!RHOS[@]}"; do
  R=${RHOS[$k]}; G=${GPUS[$((k % ${#GPUS[@]}))]}
  screen -dmS cb_$PREFIX$R bash -c "$(declare -f one host_path); CAUVID_STORAGE_CT=$CAUVID_STORAGE_CT; one $R $G $BRAKES $PREFIX \"$GEN_FLAGS\" 2>&1 | tee logs/conf_bench_$PREFIX$R.log; exec bash"
  echo "[conf_bench] $PREFIX$R on GPU $G (screen cb_$PREFIX$R, logs/conf_bench_$PREFIX$R.log)"
done
