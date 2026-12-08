#!/bin/bash
# Curriculum scenes with vehicles only (2026-12-07; the user: junctions and cars, no pedestrians; several scenes at once,
# one GPU each). Each scene: sumo_gen (CPU, until 1500 AV-Brake onsets) -> dataset (its GPU) -> brake_causes ->
# prim_rules AV-Brake, min lead 0 and 0.5 s, rules + timing corrector vs the GBM (fixed FA/min budgets, val thresholds;
# the defaults since 2026-12-07: 2 s training target, 150 children). Scenes (exp configs src/exp_roadpp/exp_config/):
#   sumo_lead2_l0      the ego + 2 vehicles ahead (same direction)                     --leads 2
#   sumo_lead3_l0      the ego + 3 vehicles ahead                                      --leads 3
#   sumo_cross1_l0     nothing ahead, 1 vehicle on another arm (left / right / opposite) --cross 1
#   sumo_leadcross_l0  1-2 vehicles ahead and 1-3 on the other arms                     --leads 1-2 --cross 1-3
#   sumo_veh_l0        normal traffic on every arm, no pedestrians, no bicycles / motorbikes  --person_rate 0
#   pedestrian scenes (2026-12-08; one pedestrian, no vehicles; --ped_scene):
#   sumo_pedx_l0       the ego straight, a pedestrian crosses its approach or exit arm, timed to meet it
#   sumo_pedside_l0    the ego straight, a pedestrian walks along a sidewalk of its arms (never crosses: no cause)
#   sumo_pedturn_l0    the ego turns right, a pedestrian crosses the exit arm (left turn at junctions without a right)
#   sumo_pedmix_l0     any of the three per video
#   SCENES="sumo_pedx_l0 sumo_pedside_l0 sumo_pedturn_l0 sumo_pedmix_l0" GPUS="0 1 2 3" bash scripts/scenes.sh
#   two-wheeler scenes (2026-12-08; one bicycle (sumo_cyc*) or motorbike (sumo_mob*), no other traffic; --bike_scene):
#   sumo_{cyc,mob}along_l0  ahead of the ego on its edge (half on its route)
#   sumo_{cyc,mob}cross_l0  on another arm, reaching the junction near the ego
#   sumo_{cyc,mob}hook_l0   ahead going straight while the ego turns right (the right-hook conflict)
#   sumo_{cyc,mob}mix_l0    any of the three per video
#   *_p two-wheeler scenes (along / hook; cyc and mob): generated until R3 (the two-wheeler ahead brakes -> the ego
#   brakes) has R3_N instances (default 300, at most BIKE_NUM = 20000 simulations): the *_l0 runs had 1-8 test
#   brakes caused by the two-wheeler
#   SCENES="sumo_cycalong_p sumo_cychook_p sumo_mobalong_p sumo_mobhook_p" GPUS="5 6 7" bash scripts/scenes.sh
#   SCENES="sumo_cycalong_l0 sumo_cyccross_l0 sumo_cychook_l0 sumo_cycmix_l0 sumo_mobalong_l0 sumo_mobcross_l0 \
#           sumo_mobhook_l0 sumo_mobmix_l0" GPUS="0 1 2 3 4 5 6 7" bash scripts/scenes.sh
#   *_p (2026-12-08): the same scenes generated until R1 (a pedestrian starts crossing -> the ego brakes) has R1_N
#   instances (default 500; at most PED_NUM simulations, default 20000) - the *_l0 runs had only 14-58 test brakes
#   caused by a pedestrian, most brakes were junction brakes
#   SCENES="sumo_pedx_p sumo_pedturn_p sumo_pedmix_p" GPUS="0 1 2" bash scripts/scenes.sh
#   GPUS="0 1 2 3 4" bash scripts/scenes.sh          (one screen per scene: sc_<name>; GPUs in the order above)
#   SCENES="sumo_lead2_l0 sumo_lead3_l0" GPUS="2 3" bash scripts/scenes.sh       (a subset)
#   all seven (the datasets exist: CPU only):
#   SCENES="sumo_ego_l0 sumo_lead_l0 sumo_lead2_l0 sumo_lead3_l0 sumo_cross1_l0 sumo_leadcross_l0 sumo_veh_l0" bash scripts/scenes.sh
# Per scene: <scene>/sync/<time>_scene_all/summary.md (./sync_results.sh -e <scene>); logs/ea_<scene>_*.log
mkdir -p logs
GPUS=(${GPUS:-0 1 2 3 4})
SCENES=(${SCENES:-sumo_lead2_l0 sumo_lead3_l0 sumo_cross1_l0 sumo_leadcross_l0 sumo_veh_l0})
flags() {
  case $1 in
    sumo_ego_l0) echo "--vehicle_rate 0 --person_rate 0" ;;
    sumo_lead_l0) echo "--lead_only" ;;
    sumo_lead2_l0) echo "--leads 2" ;;
    sumo_lead3_l0) echo "--leads 3" ;;
    sumo_cross1_l0) echo "--cross 1" ;;
    sumo_leadcross_l0) echo "--leads 1-2 --cross 1-3" ;;
    sumo_veh_l0) echo "--person_rate 0 --class_shares Cyc=0,Mobike=0" ;;
    sumo_pedx_l0) echo "--ped_scene cross" ;;
    sumo_pedside_l0) echo "--ped_scene side" ;;
    sumo_pedturn_l0) echo "--ped_scene turn" ;;
    sumo_pedmix_l0) echo "--ped_scene mix" ;;
    sumo_cyc*_l0) k=${1#sumo_cyc}; echo "--bike_scene ${k%_l0} --bike_class Cyc" ;;
    sumo_cyc*_p) k=${1#sumo_cyc}; echo "--bike_scene ${k%_p} --bike_class Cyc" ;;
    sumo_mob*_p) k=${1#sumo_mob}; echo "--bike_scene ${k%_p} --bike_class Mobike" ;;
    sumo_mob*_l0) k=${1#sumo_mob}; echo "--bike_scene ${k%_l0} --bike_class Mobike" ;;
    sumo_pedx_p) echo "--ped_scene cross" ;;
    sumo_pedturn_p) echo "--ped_scene turn" ;;
    sumo_pedmix_p) echo "--ped_scene mix" ;;
    *) echo "unknown scene $1" >&2; return 1 ;;
  esac
}
# one GPU per scene for a new dataset (step 2); scenes whose dataset exists only use CPU, so GPUS may repeat (cycled)
for i in "${!SCENES[@]}"; do
  n=${SCENES[$i]}; g=${GPUS[$((i % ${#GPUS[@]}))]}
  f=$(flags $n) || exit 1
  [ -f src/exp_roadpp/exp_config/$n.json ] || { echo "missing src/exp_roadpp/exp_config/$n.json"; exit 1; }
  ext=""
  case $n in
    sumo_ped*_p) ext="TARGETS=R1=${R1_N:-500} NUM=${PED_NUM:-20000}" ;;
    sumo_cyc*_p|sumo_mob*_p) ext="TARGETS=R3=${R3_N:-300} NUM=${BIKE_NUM:-20000}" ;;
  esac
  screen -dmS sc_$n bash -c "NAME=$n GPU=$g GEN_FLAGS='$f' HEADS=AV-Brake GEN_WORKERS=8 PRIM_WORKERS=8 $ext \
      bash scripts/ego_alone.sh 2>&1 | tee logs/scene_$n.log; exec bash"
  echo "[scenes] $n on GPU $g: $f (screen sc_$n, logs/scene_$n.log)"
done
echo "[scenes] started ${#SCENES[@]}; progress: tail -f logs/scene_<name>.log; stop: screen -S sc_<name> -X quit + docker stop"
