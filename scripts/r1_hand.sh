#!/bin/bash
# R1 written by hand in the rule language (2026-12-03, L0 pedestrians). The label check says R1 holds crisply
# (a pedestrian's crossing label starts in view while AV-Mov -> AV-Brake in 1-2 s: P 0.90 vs base 0.17), the learned
# rules reach AV-Brake AP 0.595 only. Can the rule language say R1 at all?
#   A. scope (other) = "some other agent" per slot, NOT the same one across slots: "a crossing now and none 1 s
#      before" is the onset only when no other pedestrian was crossing (run 20261203-pedl0_lab, roles ahead)
#   B. role xing_ped = the crossing pedestrian of frame t-1, its atoms over the whole memory: the SAME pedestrian
#      (run 20261203-pedl0x_lab, --roles ahead,xing_ped: its own rule-lab data), then the learned rules with this
#      role (tag pedl0x): does the AV-Brake AP move from 0.595?
# Rules per arm: crossing now (no onset); onset in slot 1 (0-1 s ago) / slot 2 (1-2 s ago; R1's lag 1.1-1.9 s);
# the onset with the ego not braking yet. hand_rules: train / val precision, onset recall, failures (early / never).
# Reading: A or B precise with high onset recall -> the language can say R1, the search misses it; only B -> the
# missing piece is binding the same pedestrian over time (a role / predicate); neither -> the onset itself is missing.
# Logs: logs/r1_<step>.log; results: <output>/sumo_ped_l0/sync/<time>_hand_av_AV-Brake_<hash>/
# Run from the repo root:  screen -dmS r1hand bash -c "bash scripts/r1_hand.sh [GPU]; exec bash"
GPU=${1:-3}
COMMON="--exp sumo_ped_l0 --machine dgx-jing --shape_phases True --num_epochs 100"
HAND="--hr_head av:AV-Brake --hr_train_videos 0 --hr_val_videos 0 --hr_vis 0"
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
mkdir -p logs

xing() {   # xing <scope> <slot>: some crossing label of <scope> in <slot>
  echo "(Ped:Xing($1)@$2 | Ped:XingFmLft($1)@$2 | Ped:XingFmRht($1)@$2)"; }
noxing() { echo "!Ped:Xing($1)@$2 & !Ped:XingFmLft($1)@$2 & !Ped:XingFmRht($1)@$2"; }
rules() {  # rules <scope>
  local s=$1
  echo "now_$s:=av:AV-Mov(own)@1 & $(xing $s 1);" \
       "onset1_$s:=av:AV-Mov(own)@1 & $(xing $s 1) & $(noxing $s 2);" \
       "onset2_$s:=av:AV-Mov(own)@2 & $(xing $s 2) & $(noxing $s 3);" \
       "onset1_nobrake_$s:=av:AV-Mov(own)@1 & !av:AV-Brake(own)@1 & $(xing $s 1) & $(noxing $s 2);" \
       "onset2_nobrake_$s:=av:AV-Mov(own)@2 & !av:AV-Brake(own)@1 & $(xing $s 2) & $(noxing $s 3)"; }

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[r1] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/r1_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[r1] $step FAILED (exit $rc), see logs/r1_${step}.log"
  return $rc
}

echo "[r1] start ($(date '+%F %T'))"
run hand_other "$GPU" --hand_rules -- $COMMON --run_id 20261203-pedl0_lab $HAND --hr_rules "$(rules other)"
ROLE="$COMMON --run_id 20261203-pedl0x_lab --roles ahead,xing_ped"
run prepare_role "$GPU" --rule_lab -- $ROLE --lab_prepare_only True --lab_mlp False --lab_eval_split valtest \
  && { run hand_role "$GPU" --hand_rules -- $ROLE $HAND --hr_rules "$(rules xing_ped)"
       run rules_role "$GPU" --rule_lab -- $ROLE --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn \
           --lab_check True --lab_heads $HEADS --lab_tag pedl0x; }

echo; echo "=================== R1 by hand: summary ==================="
for a in other role; do
  echo "--- arm $a ---"
  grep -E "^(Train|Onsets)" logs/r1_hand_$a.log | head -2
  sed -n '/^| train P | train onsets/,/^$/p' logs/r1_hand_$a.log
done
echo "--- learned rules: AV-Brake test AP without / with the xing_ped role ---"
grep -E "av:AV-Brake \([0-9]+ onsets\)" logs/l0_rules.log | tail -1
grep -E "av:AV-Brake \([0-9]+ onsets\)" logs/r1_rules_role.log | tail -1
echo "--- strongest learned AV-Brake rules with the role ---"
grep -A8 "  av:AV-Brake:" logs/r1_rules_role.log | head -9
echo "[r1] all done ($(date '+%F %T'))"
