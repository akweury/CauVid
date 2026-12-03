#!/bin/bash
# Why eval, step 0 of the curriculum idea (2026-12-03): are pedestrian causes hard because the scene is complex or
# because the concept is missing? Top-1 per complexity bin (candidates, pedestrian candidates, persons / vehicles
# within 50 m) vs chance, whom the misses blame, how often the true cause moves P(brake) at all. Recomputed from the
# stored per-event drops of the 2026-12-02 runs (no models, CPU, about a minute; reads the world states once).
# Results: <output>/sumo_maps_v8/sync/<time>_why_eval_<truth>/why_eval.md (section "Diagnosis")
# Run from the repo root:  bash scripts/why_diag.sh [SYNC_INJECTED_DIR] [SYNC_BUTFOR_DIR]
SYNC=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/sync
INJ=${1:-$SYNC/20261202-234227_why_eval_injected}
BUT=${2:-$SYNC/20261202-234018_why_eval_butfor}
mkdir -p logs
for pair in "injected $INJ" "butfor $BUT"; do
  set -- $pair
  ./run_roadpp_docker.sh --gpu 0 --why_eval -- --exp sumo_maps_v8 --machine dgx-jing \
    --we_truth "$1" --we_from_json "$2/why_eval.json" > logs/why_diag_$1.log 2>&1 \
    || { echo "[why_diag] $1 FAILED, see logs/why_diag_$1.log"; continue; }
  echo; echo "=== $1 ==="; sed -n '/^## Diagnosis/,/^Reading:/p' logs/why_diag_$1.log
done
