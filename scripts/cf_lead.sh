#!/bin/bash
# Paired variants of the lead scene (2026-12-07; the user: the same situation and route, the ego's speed and brakes
# identical - with the other vehicle / without it / in another lane / in the ego's lane: does the model change?).
#   1 build sumo_lead_cf from sumo_lead_l0: train / val unchanged, every test video x {orig, nocar, otherlane,
#     samelane} (only the other vehicle's box track edited; the ego untouched)
#   2 prim_rules AV-Brake on it (trained on the unchanged train videos; timing corrector), min lead 0 and 0.5 s
#   3 per variant: recall / precision / FA of R, R + timing, GBM; paired onsets detected in one variant only;
#     recall per cause (the source's brake_causes)
#   screen -dmS cflead bash -c "bash scripts/cf_lead.sh; exec bash"
# Summary: sumo_lead_cf/sync/<time>_cf_lead_all/cf_summary_*.md (./sync_results.sh -e sumo_lead_cf)
SRC=${SRC:-sumo_lead_l0}
NAME=${NAME:-sumo_lead_cf}
DATA_ROOT=/storage-01/ml-jsha/CauVid_Data/synthetic
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
log() { echo "[cf] $* ($(date '+%F %T'))"; }
[ -f src/exp_roadpp/exp_config/$NAME.json ] || { log "missing src/exp_roadpp/exp_config/$NAME.json"; exit 1; }
log "build $NAME from $SRC"
./run_roadpp_docker.sh --gpu none --cf_variants -- --mode build --src $DATA_ROOT/$SRC \
    --src_split $OUT_ROOT/$SRC/step_dataset_output/atoms/split.json --out $DATA_ROOT/$NAME \
    --out_split $OUT_ROOT/$NAME/step_dataset_output/atoms/split.json > logs/cf_build.log 2>&1 \
    || { log "build FAILED (logs/cf_build.log)"; tail -n 8 logs/cf_build.log; exit 1; }
grep "\[cf\]" logs/cf_build.log
for ML in 0 5; do
  log "prim_rules min lead $ML"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $NAME --machine dgx-jing --pr_workers 12 --pr_head AV-Brake \
      --pr_timing True --pr_scorecard False --pr_min_lead $ML > logs/cf_prim_ml$ML.log 2>&1 \
      || log "prim ml$ML FAILED (logs/cf_prim_ml$ML.log)" &
  sleep 5
done
wait
OUT=$OUT_ROOT/$NAME/sync/$(date '+%Y%m%d-%H%M%S')_cf_lead_all
mkdir -p "$OUT"
BC=$(ls -d $OUT_ROOT/$SRC/sync/*_brake_causes 2>/dev/null | tail -1)/brake_causes.json
for ML in 0 5; do
  p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" logs/cf_prim_ml$ML.log | tail -1)
  [ -n "$p" ] || { log "no prim_rules output for ml$ML"; tail -n 12 logs/cf_prim_ml$ML.log; continue; }
  cp "$p" "$OUT/prim_rules_ml$ML.md"; cp "${p%.md}.json" "$OUT/prim_rules_ml$ML.json"
  ./run_roadpp_docker.sh --gpu none --cf_variants -- --mode summarize --prim "${p%.md}.json" --out $OUT/ml$ML \
      --causes "$BC" > logs/cf_sum_ml$ML.log 2>&1
  cp $OUT/ml$ML/cf_summary.md $OUT/cf_summary_ml$ML.md 2>/dev/null
  echo "== min lead $ML"; sed -n '/^## Events per variant/,/^## Recall per cause/p' $OUT/cf_summary_ml$ML.md | grep -E "^\|"
done
log "done; summary: $OUT (./sync_results.sh -e $NAME)"
