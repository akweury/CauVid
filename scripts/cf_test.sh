#!/bin/bash
# Counterfactual test (2026-12-02): the ego's lead is made to brake at a moment it would not (SUMO re-simulation of
# the sumo_maps_v8 test videos, with / without the intervention); do the AtomFormer and the rules trained on v8 follow
# the intervention? 1) the pairs (CPU, the SUMO generator), 2) the evaluation (GPU).
# Needs the rules of scripts/wp_compare.sh (base arm, tag wpbase) in <output>/sumo_maps_v8/rule_lab.
# Run from the repo root:  screen -dmS cftest bash scripts/cf_test.sh [GPU]
GPU=${1:-3}
SPLIT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/step_dataset_output/atoms/split.json
LAB=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/rule_lab
mkdir -p logs
if ! ls $LAB/*_wpbase.rules.pt >/dev/null 2>&1; then
  echo "[cf] no rules $LAB/*_wpbase.rules.pt: run scripts/wp_compare.sh first (its base arm)"; exit 1
fi
echo "[cf] 1/2 counterfactual pairs ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_maps_v8_cf --cf_from sumo_maps_v8 \
  --cf_split_file $SPLIT --cf_split test --cf_max 1500 --workers 16 > logs/cf_pairs.log 2>&1 \
  || { echo "[cf] pairs FAILED, see logs/cf_pairs.log"; exit 1; }
tail -3 logs/cf_pairs.log
echo "[cf] 2/2 evaluation ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu "$GPU" --counterfactual -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \
  --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --cf_dataset sumo_maps_v8_cf --cf_rules "*_wpbase" \
  > logs/cf_eval.log 2>&1 || { echo "[cf] evaluation FAILED, see logs/cf_eval.log"; exit 1; }
grep -A 12 "^# Counterfactual" logs/cf_eval.log
echo "[cf] done ($(date '+%F %T')); report in <output>/sumo_maps_v8/sync/*_counterfactual/"
