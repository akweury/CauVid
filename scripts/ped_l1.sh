#!/bin/bash
# Curriculum L1 (2026-12-04): L0s (straight-only ego, pedestrians, R1) plus traffic: more vehicles and the lead rule R3
# (the vehicle ahead in the ego's lane starts braking -> the ego brakes 0.5-1.5 s later). Questions: do the L0s
# pedestrian rules (R1) survive distractor vehicles, and is R3 learned from the boxes, or does it need a Z source
# (the l0_depth arms' veh_path_* quantities)? Same 40 random junctions, same pedestrian rate as L0 / L0s.
#   sumo_gen sumo_ped_l1 --ego_straight --targets R1=..,R3=.. (CPU), then the whole L0 pipeline (ped_l0.sh: dataset,
#   rules tag pedl1, AtomFormer, sparse AV-Brake rules, why_eval) and brake_causes.
# Run from the repo root on the machine that should hold the atoms:
#   screen -dmS pedl1 bash scripts/ped_l1.sh [GPU] [VEHICLE_RATE] [PERSON_RATE] [R1_TARGET] [R3_TARGET]
# Logs: logs/l1_<step>.log; brake causes: sumo_ped_l1/sync/<time>_brake_causes/ (sync_results.sh -e sumo_ped_l1).
GPU=${1:-3}
VR=${2:-0.2}           # vehicles per s (L0 / L0s 0.03, v8 0.8)
PR=${3:-0.05}          # pedestrians per s (as L0)
R1=${4:-800}
R3=${5:-400}
export NAME=sumo_ped_l1 RUN=20261204-pedl1_lab TAG=pedl1 LOGP=l1 GEN_EXTRA="--ego_straight" TARGETS="R1=$R1,R3=$R3"
mkdir -p logs
bash scripts/ped_l0.sh "$GPU" "$VR" "$PR" "$R1"

echo "[l1] brake_causes ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --brake_causes -- --exp $NAME --machine dgx-jing > logs/l1_brake_causes.log 2>&1 \
    || echo "[l1] brake_causes FAILED, see logs/l1_brake_causes.log"
echo "--- why the ego brakes (sumo_ped_l1) ---"
sed -n '/^| category/,/^$/p' logs/l1_brake_causes.log
echo "L0s for comparison: R1 0.434 of all; non-R1 red / amber 0.354, approach straight 0.279, open road 0.125," \
     "pedestrian ahead (no R1) 0.106, approach turning (skewed straights) 0.078, R3 0.044"
echo "L0s rules AV-Brake AP 0.657; sparse AV-Brake 6 rules, test P 0.704, R 0.481 (R1 split into 4 context rules)"
echo "[l1] all done ($(date '+%F %T'))"
