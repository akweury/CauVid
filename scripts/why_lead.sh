#!/bin/bash
# Is the other vehicle a cause or a distractor? (2026-12-07; the user: separate the brakes the other vehicle causes from
# those where it only disturbs, then compare the models on each.) For every test brake of the lead scene: re-simulate
# the source video (same seed / routes / clip) as it was, then without the other vehicle (removed 4 s before the
# brake), and with the red light turned green (sumo_gen --why_from; the lead scene's vehicle "lead" is always a
# candidate). Groups: caused by the other vehicle / other vehicle present, no cause (distractor) / red light /
# no other vehicle / unverified; per group the recall of R, R + timing and the GBM (the latest lead_check runs).
#   screen -dmS whylead bash -c "bash scripts/why_lead.sh; exec bash"
# Output: sumo_lead_l0/sync/<time>_why_lead/why_eval_ml0.md / _ml5.md (./sync_results.sh -e sumo_lead_l0)
SRC=${SRC:-sumo_lead_l0}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
DATA_ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
WHY=$DATA_ROOT/${SRC}_why/meta/why_events.json
mkdir -p logs
log() { echo "[wl] $* ($(date '+%F %T'))"; }
if [ -s "$WHY" ]; then log "but-for causes exist: $WHY"; else
  log "but-for causes of the test brakes (re-simulation)"
  ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name ${SRC}_why --why_from $SRC \
      --why_split_file $OUT_ROOT/$SRC/step_dataset_output/atoms/split.json --why_split test --workers 16 \
      > logs/wl_why.log 2>&1 || { log "why FAILED (logs/wl_why.log)"; tail -n 10 logs/wl_why.log; exit 1; }
  grep -A12 '"videos"' logs/wl_why.log | head -16
fi
LC=$(ls -d $OUT_ROOT/$SRC/sync/*_lead_check_all 2>/dev/null | tail -1)
OUT=$OUT_ROOT/$SRC/sync/$(date '+%Y%m%d-%H%M%S')_why_lead
mkdir -p "$OUT"
for t in ml0 ml5; do
  P=$LC/prim_rules_binom_$t.json
  [ -f "$P" ] || { log "missing $P"; continue; }
  ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode why_eval --prim "$P" --why "$WHY" --out $OUT/$t \
      > logs/wl_eval_$t.log 2>&1 || { log "why_eval $t FAILED (logs/wl_eval_$t.log)"; continue; }
  cp $OUT/$t/why_eval.md $OUT/why_eval_$t.md
  echo "== min lead ${t#ml}"; grep -E "^\| " $OUT/why_eval_$t.md
done
log "done; $OUT (./sync_results.sh -e $SRC)"
