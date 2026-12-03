#!/bin/bash
# Curriculum L0, straight-only variant (2026-12-03): brake_causes on sumo_ped_l0 showed that about half of the ego's
# non-R1 brakes are SUMO's slow-downs before a turn (the ego's route intent, which no box, depth or lane holds), which
# hides what the pedestrian rules explain. sumo_ped_l0s = sumo_ped_l0 with the ego driving straight only
# (sumo_gen --ego_straight; same rates, maps and R1 target), then the whole L0 pipeline (ped_l0.sh: dataset, rules
# tag pedl0s, AtomFormer, sparse AV-Brake rules, why_eval) and brake_causes on it.
# Run from the repo root on the machine that should hold the atoms (felis):
#   screen -dmS pedl0s bash scripts/ped_l0s.sh [GPU] [VEHICLE_RATE] [PERSON_RATE] [R1_TARGET]
# Logs: logs/l0s_<step>.log; brake causes: sumo_ped_l0s/sync/<time>_brake_causes/ (sync_results.sh -e sumo_ped_l0s).
export NAME=sumo_ped_l0s RUN=20261204-pedl0s_lab TAG=pedl0s LOGP=l0s GEN_EXTRA="--ego_straight"
mkdir -p logs
bash scripts/ped_l0.sh "$@"

echo "[l0s] brake_causes ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --brake_causes -- --exp $NAME --machine dgx-jing > logs/l0s_brake_causes.log 2>&1 \
    || echo "[l0s] brake_causes FAILED, see logs/l0s_brake_causes.log"
echo "--- why the ego brakes (sumo_ped_l0s, straight only) ---"
sed -n '/^| category/,/^$/p' logs/l0s_brake_causes.log
echo "sumo_ped_l0 for comparison: R1 0.300; non-R1: approach turning 0.377, in junction turning 0.106, pedestrian" \
     "ahead (no R1) 0.199, red / amber 0.157, open road 0.083, approach straight 0.056"
echo "L0 rules AV-Brake AP 0.595 (xing_ped role 0.644); sparse AV-Brake 13 rules, test P 0.607, R 0.573"
echo "[l0s] all done ($(date '+%F %T'))"
