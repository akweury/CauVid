#!/bin/bash
# Why did the ego brake? (2026-12-03) Both truths in one go, in parallel on two GPUs: injected (rule-log body agents,
# clean) and butfor (removal + re-simulation). Each reports probability and logit attribution, the lift over the
# lead_first heuristic and the single-cause events without a lead cause.
# Logs: logs/why_eval_<truth>.log; results: <output>/sumo_maps_v8/sync/<time>_why_eval_<truth>/why_eval.md
# Run from the repo root:  screen -dmS whyeval2 bash scripts/why_eval.sh [GPU_injected] [GPU_butfor]
G1=${1:-3}; G2=${2:-4}
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --we_dataset sumo_maps_v8_why"
mkdir -p logs
one() {     # one <truth> <gpu>
  ./run_roadpp_docker.sh --gpu "$2" --why_eval -- $COMMON --we_truth "$1" > logs/why_eval_$1.log 2>&1 \
    && echo "[why] $1 done ($(date '+%F %T'))" || echo "[why] $1 FAILED, see logs/why_eval_$1.log"
}
echo "[why] start ($(date '+%F %T'))"
one injected "$G1" &
one butfor "$G2" &
wait
for t in injected butfor; do echo; echo "=== $t ==="; grep -A12 "^| method | top-1" logs/why_eval_$t.log | head -9; done
