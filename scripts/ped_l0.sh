#!/bin/bash
# Curriculum level L0, pedestrians (2026-12-03): the why diagnosis on sumo_maps_v8 showed pedestrian causes are hard
# even with few candidates (rules 0.69 / former 0.53 vs chance 0.57), but v8 has almost no simple pedestrian scenes
# (319 / 429 events with 8+ persons within 50 m). L0 = the same 40 random junctions, almost no other vehicles and few
# pedestrians: can the rules recover R1 (a pedestrian starts crossing in view -> ego brakes 1-2 s) and blame the right
# pedestrian there? If not even here -> the pedestrian concept is missing (predicate invention); if yes -> climb up.
#   1. sumo_gen sumo_ped_l0 (CPU): --vehicle_rate VR --person_rate PR, sampled until R1 has --targets instances
#      (check_rules at the end prints the R1 lift in the labels)
#   2. dataset (atoms + split), 3. rule-lab data, 4. rules (tag pedl0), 5. AtomFormer (100 epochs)
#   6. sparse rules of AV-Brake (label-defining literals excluded): is R1 among them?
#   7. why dataset of the test videos (but-for removal, CPU), 8. why_eval injected + butfor (with the diagnosis)
# Steps whose result exists are skipped (rerun the script after a failure). Logs: logs/${LOGP}_<step>.log.
# Run from the repo root:  screen -dmS pedl0 bash scripts/ped_l0.sh [GPU] [VEHICLE_RATE] [PERSON_RATE] [R1_TARGET]
GPU=${1:-3}
VR=${2:-0.03}          # vehicles per s entering the network (v8: 0.8)
PR=${3:-0.05}          # pedestrians per s (v8: 0.15)
R1=${4:-800}           # R1 instances in the labels to reach (v8 default: 400)
# env overrides (ped_l0s.sh / ped_l1.sh): NAME, RUN, TAG, LOGP (log prefix), GEN_EXTRA (sumo_gen flags), TARGETS
NAME=${NAME:-sumo_ped_l0}
RUN=${RUN:-20261203-pedl0_lab}
TAG=${TAG:-pedl0}
LOGP=${LOGP:-l0}
GEN_EXTRA=${GEN_EXTRA:-}
TARGETS=${TARGETS:-R1=$R1}   # sumo_gen --targets (ped_l1.sh: R1 and R3)
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$NAME
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/$NAME
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
COMMON="--exp $NAME --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN"
RULES="--lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_heads $HEADS --lab_tag $TAG"
FORMER="--lab_mlp_only True --lab_former factor --lab_heads $HEADS"
WHY="--lab_former factor --we_dataset ${NAME}_why --we_source $NAME --we_rules *_$TAG"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[l0] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/${LOGP}_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[l0] $step FAILED (exit $rc), see logs/${LOGP}_${step}.log"
  return $rc
}
done_if() { [ -e "$1" ] && echo "[l0] $2: exists ($1), skipped"; }

echo "[l0] start ($(date '+%F %T')): vehicle_rate $VR, person_rate $PR, R1 target $R1"
gen_done() { grep -qE '"stop": "(targets|--num)' "$DATA/meta/generation.json" 2>/dev/null && echo "[l0] gen: finished earlier, skipped"; }
gen_done || {
  run gen none --sumo_gen -- --name $NAME --maps 40 --vehicle_rate "$VR" --person_rate "$PR" --targets "$TARGETS" \
      --num 8000 --workers 16 $GEN_EXTRA || exit 1; }
grep -E "^\[SUMO\].*(targets|stop|simulations)|R1" logs/${LOGP}_gen.log 2>/dev/null | tail -6
done_if "$ROOT/step_dataset_output/atoms/split.json" dataset || {
  run dataset "$GPU" -- $COMMON --dataset_only True || exit 1; }
run prepare "$GPU" --rule_lab -- $COMMON --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || exit 1
run rules "$GPU" --rule_lab -- $COMMON $RULES
run former "$GPU" --rule_lab -- $COMMON $FORMER
run sparse "$GPU" --sparse_rules -- $COMMON --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
    --sp_rules "*_$TAG"
done_if "$(dirname $DATA)/${NAME}_why/meta/why_events.json" why_gen || {
  run why_gen none --sumo_gen -- --name ${NAME}_why --why_from $NAME \
      --why_split_file "$ROOT/step_dataset_output/atoms/split.json" --why_split test --workers 16; }
run why_injected "$GPU" --why_eval -- $COMMON $WHY --we_truth injected &
run why_butfor "$GPU" --why_eval -- $COMMON $WHY --we_truth butfor &
wait

echo; echo "=================== L0 summary ==================="
echo "--- R1 / R3 in the labels (check_rules) ---"; grep -E "R1|R3" logs/${LOGP}_gen.log | tail -4
echo "--- rule lab (AV heads, test AP) ---"; grep -E "macro|AV-Brake" logs/${LOGP}_rules.log | tail -4
echo "--- AtomFormer ---"; grep -E "macro|AV-Brake" logs/${LOGP}_former.log | tail -3
echo "--- sparse AV-Brake rules (is R1 there? a Ped crossing literal) ---"
sed -n '/av:AV-Brake/,/^$/p' logs/${LOGP}_sparse.log | head -30
for t in injected butfor; do
  echo "--- why_eval $t ---"
  grep -A9 "^| method | top-1" logs/${LOGP}_why_$t.log | head -9
  sed -n '/^### cause = pedestrian/,/^Causes not/p' logs/${LOGP}_why_$t.log
done
echo "[l0] all done ($(date '+%F %T')); v8 for comparison: pedestrian cause top-1 rules 0.557 / former 0.529 (injected)"
