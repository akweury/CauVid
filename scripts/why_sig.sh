#!/bin/bash
# Why eval, paired significance (2026-12-03): the McNemar tests + bootstrap CIs of rules vs AtomFormer (and the
# baselines), overall, without lead causes and per cause kind, recomputed from the stored per-event drops of the
# 2026-12-02 runs (no models, CPU, about a minute).
# Results: <output>/sumo_maps_v8/sync/<time>_why_eval_<truth>/why_eval.md (section "Paired tests")
# Run from the repo root:  bash scripts/why_sig.sh [SYNC_INJECTED_DIR] [SYNC_BUTFOR_DIR]
SYNC=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/sync
INJ=${1:-$SYNC/20261202-234227_why_eval_injected}
BUT=${2:-$SYNC/20261202-234018_why_eval_butfor}
mkdir -p logs
for pair in "injected $INJ" "butfor $BUT"; do
  set -- $pair
  ./run_roadpp_docker.sh --gpu 0 --why_eval -- --exp sumo_maps_v8 --machine dgx-jing \
    --we_truth "$1" --we_from_json "$2/why_eval.json" > logs/why_sig_$1.log 2>&1 \
    || { echo "[why_sig] $1 FAILED, see logs/why_sig_$1.log"; continue; }
  echo; echo "=== $1 ==="; grep -A16 "^| subset |" logs/why_sig_$1.log
done
