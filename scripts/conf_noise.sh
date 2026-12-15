#!/bin/bash
# Perception noise of the cause (2026-12-09; direction 1). On the confounding benchmark v2 (sumo_conf2_<rho>, made by
# scripts/conf_bench.sh) the true rule (must yield & near the stop line) wins because bk:must_yield is a perfect truth
# atom. Here the junction control is perceived wrong for a whole video with probability eps (--pr_bk_noise: a missed
# stop sign / a false one; bk:must_yield and bk:has_priority both), while the distractor pedestrian stays perfectly
# visible: when does the final rule set switch to the pedestrian shortcut, and what does that cost on the swapped test?
# prim_rules AV-Brake (R + timing vs GBM; the GBM gets the same noisy atoms) per eps on the independent and the swapped
# test. Rules only: the datasets and their brake_causes must exist.
#   RHOS="100 90" NOISES="0.1 0.2 0.3" bash scripts/conf_noise.sh          (CPU; PAR jobs at a time, WORKERS each)
# Summary: sumo_conf2_<rho>/sync/<time>_conf_noise/summary.md (./sync_results.sh -e sumo_conf2_<rho>)
source "$(dirname "$0")/storage_env.sh"            # (2026-12-12) /storage-01 or /storage-02 (storage_mirror.sh)
OUT_ROOT=$CAUVID_STORAGE/CauVid_output/roadpp
PREFIX=${PREFIX:-sumo_conf2_}
RHOS=${RHOS:-"100 90"}
NOISES=${NOISES:-"0.1 0.2 0.3"}
NOISE_ARG=${NOISE_ARG:-"--pr_bk_noise "}   # how eps is applied (2026-12-10, B1: NOISE_ARG="--pr_obj_drop pedc:")
EXTRA=${EXTRA:-}                 # further prim_rules flags (e.g. "--pr_child_cover 50")
TAG=${TAG:-}                     # a name for them (log / summary names)
WORKERS=${WORKERS:-24}           # --pr_workers per job (felis: 256 threads; 8 jobs x 24 = 192)
PAR=${PAR:-8}                    # jobs at a time (2026-12-10: a rolling pool, not batches of 4)
GPU=${GPU:-none}                 # (2026-12-14) e.g. 0: the former baseline trains on that GPU (CPU: > 14 h on g100)
mkdir -p logs
log() { echo "[cn] $* ($(date '+%F %T'))"; }
JOBS=()
for R in $RHOS; do for N in $NOISES; do for E in $PREFIX$R $PREFIX${R}_flip; do JOBS+=("$E:$N"); done; done; done
log "start: ${JOBS[*]}"
k=0
for j in "${JOBS[@]}"; do
  E=${j%%:*}; N=${j##*:}
  [ -d "$OUT_ROOT/$E/step_dataset_output/atoms" ] || { log "missing dataset of $E (scripts/conf_bench.sh first)"; continue; }
  # (2026-12-15) SKIP_DONE=1: rerun only the failed jobs; a job whose log names its prim_rules.md and has no Traceback
  # is kept (the summary below reads every job's result through its log)
  L_=logs/cn${TAG}_${E}_n$N.log
  if [ "${SKIP_DONE:-0}" = 1 ] && [ -f "$L_" ] && ! grep -q "Traceback" "$L_" && \
     p_=$(host_path "$(grep -aoE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "$L_" | tail -1)") && [ -f "$p_" ]; then
    log "$E eps $N done before, skipped"; continue
  fi
  ( ./run_roadpp_docker.sh --gpu $GPU --prim_rules -- --exp $E --machine dgx-jing --pr_workers $WORKERS --pr_head AV-Brake \
      --pr_timing True --pr_scorecard False ${NOISE_ARG}$N $EXTRA > logs/cn${TAG}_${E}_n$N.log 2>&1 \
      || log "$E eps $N FAILED (logs/cn${TAG}_${E}_n$N.log)"
    log "$E eps $N done" ) & sleep 3
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
done
wait
for R in $RHOS; do
  OUT=$OUT_ROOT/$PREFIX$R/sync/$(date '+%Y%m%d-%H%M%S')_conf_noise$TAG
  mkdir -p "$OUT"
  {
    echo "# Confounding pair 1, rho $R/100: perception noise eps of the junction control (must stop vs a sidewalk pedestrian) $EXTRA"
    for N in $NOISES; do for E in $PREFIX$R $PREFIX${R}_flip; do
      p=$(host_path "$(grep -aoE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/cn${TAG}_${E}_n$N.log" | tail -1)")
      echo; echo "## eps $N, $E (test: $([ $E = $PREFIX$R ] && echo 'C, D independent' || echo 'swapped'))"; echo
      [ -n "$p" ] && [ -f "$p" ] || { echo "missing (logs/cn${TAG}_${E}_n$N.log)"; tail -n 10 "logs/cn${TAG}_${E}_n$N.log"; continue; }
      cp "$p" "$OUT/prim_rules_${E}_n$N.md"; cp "${p%.md}.json" "$OUT/prim_rules_${E}_n$N.json"
      grep -E "^\| R: A \+ residual rules" "$p" | awk -F'|' '{print "R: " $3 " rules"}'
      sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
      echo
      if grep -q "^Precision-first R" "$p"; then      # (2026-12-11) precise mode: R = these rules, not form A
        echo "R (precise; rule | val event P | val onsets | videos):"
        sed -n '/^| chosen rule (in order)/,/^$/p' "$p" | grep -E "^\| " | grep -vE "^\| (chosen|---)" | head -12
      else
        sed -n '/^### Form A rules/,/^### Form B/p' "$p" | grep -E "^\| [0-9]" | cut -d'|' -f3,6,7,8 | head -8
        sed -n '/^### Residual rules/,/^###/p' "$p" | grep -E "^\| [0-9]" | cut -d'|' -f3,6,7,8 | head -6
      fi
      if grep -q "^#### R and GBM on the do-pair arms" "$p"; then   # (2026-12-11) --pr_int: R / GBM on the arms
        echo; sed -n '/^#### R and GBM on the do-pair arms/,/^R per source cause/p' "$p" | grep -E "^(####|\| (arm|ped)|R per)"
      fi
      if grep -q "^## Hypothesis rules" "$p"; then      # with --pr_hyp in EXTRA (e.g. the cause vs cause OR confounder)
        echo; echo "hypothesis | rule | train P (onsets) | val P (onsets) | test P (onsets) | test event P / R / FA/min"
        sed -n '/^## Hypothesis rules/,/^## /p' "$p" | grep -E "^\| [A-Z]" | grep -v "^| hypothesis" | cut -d'|' -f2-7
      fi
    done; done
  } > "$OUT/summary.md"
  # (2026-12-14) cause vs shortcut hypotheses per eps, R, do arms, flip (stdlib python on the host)
  { echo; python3 scripts/noise_table.py "$OUT" "$PREFIX$R" "$NOISES"; } > "$OUT/noise_table.md" 2>&1 || true
  cat "$OUT/noise_table.md" >> "$OUT/summary.md"
  log "rho $R: $OUT/summary.md (./sync_results.sh -e $PREFIX$R)"
done
