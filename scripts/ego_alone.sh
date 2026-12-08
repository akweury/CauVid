#!/bin/bash
# The simplest scene (2026-12-07; the user: an empty world, only the ego and a junction - are rules + timing as good
# as the GBM there?). Curriculum L0j = sumo_ego_l0: the same 40 random junctions (traffic light / all-way stop /
# priority, the ego may turn), NO other vehicle and NO pedestrian (--vehicle_rate 0 --person_rate 0); the ego brakes
# only for the junction (turn speed, stop line, red light, all-way stop).
#   1 sumo_gen (CPU, until AV-Brake has the target onsets)   2 dataset: atoms + split (GPU)   3 brake_causes (CPU)
#   4 prim_rules (bk: navigation, timing corrector + timing rules) for AV-Brake and AV-Stop, min lead 0 and 0.5 s
#   GPU=3 screen -dmS egoalone bash -c "bash scripts/ego_alone.sh; exec bash"
#   the ego and one lead vehicle (same direction, nothing else; exp config sumo_lead_l0.json):
#   NAME=sumo_lead_l0 GEN_FLAGS=--lead_only GPU=3 screen -dmS lead bash -c "bash scripts/ego_alone.sh; exec bash"
# Steps whose result exists are skipped. Logs: logs/ea_*.log; summary: sumo_ego_l0/sync/<time>_ego_alone_all/summary.md
GPU=${GPU:-3}
NAME=${NAME:-sumo_ego_l0}
BRAKES=${BRAKES:-1500}
GEN_FLAGS=${GEN_FLAGS:-"--vehicle_rate 0 --person_rate 0"}   # the lead scene: NAME=sumo_lead_l0 GEN_FLAGS=--lead_only
GEN_WORKERS=${GEN_WORKERS:-16}      # several scenes at once (scripts/scenes.sh): fewer workers each
PRIM_WORKERS=${PRIM_WORKERS:-12}
HEADS=${HEADS:-"AV-Brake AV-Stop"}
TARGETS=${TARGETS:-"av:AV-Brake=$BRAKES"}   # sumo_gen stops when every target is reached (pedestrian scenes: R1=500)
NUM=${NUM:-6000}                            # ... or after this many simulations
L=logs/ea_$NAME                     # per scene: parallel scenes do not share log files
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$NAME
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/$NAME
COMMON="--exp $NAME --machine dgx-jing --shape_phases True --num_epochs 100 --run_id 20261207-$NAME"
mkdir -p logs
log() { echo "[ea $NAME] $* ($(date '+%F %T'))"; }
run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  log "$step"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "${L}_${step}.log" 2>&1 || { log "$step FAILED, see ${L}_${step}.log"; return 1; }
}
# the exp config src/exp_roadpp/exp_config/sumo_ego_l0.json: sumo_ped_l2's settings, dataset_name sumo_ego_l0
[ -f src/exp_roadpp/exp_config/$NAME.json ] || { log "missing src/exp_roadpp/exp_config/$NAME.json"; exit 1; }
grep -qE '"stop": "(targets|--num)' "$DATA/meta/generation.json" 2>/dev/null && log "gen: finished earlier, skipped" || \
  run gen none --sumo_gen -- --name $NAME --maps 40 $GEN_FLAGS --targets "$TARGETS" \
      --num $NUM --workers $GEN_WORKERS || exit 1
[ -e "$ROOT/step_dataset_output/atoms/split.json" ] && log "dataset: exists, skipped" || \
  run dataset "$GPU" -- $COMMON --dataset_only True || exit 1
run brake_causes none --brake_causes -- --exp $NAME --machine dgx-jing
prim() {        # prim <tag> [args]
  run "$1" none --prim_rules -- --exp $NAME --machine dgx-jing --pr_workers $PRIM_WORKERS --pr_timing True \
      --pr_scorecard False "${@:2}"
}
TAGS=""
for H in $HEADS; do
  for ML in 0 5; do
    t="${H}_ml$ML"; TAGS="$TAGS $t"
    prim "$t" --pr_head "$H" --pr_min_lead $ML & sleep 5
  done
done
wait
OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_scene_all
mkdir -p "$OUT"
{
  echo "# Curriculum scene $NAME (sumo_gen $GEN_FLAGS): rules (+ timing) vs GBM"
  echo; echo "## Causes (brake_causes)"; echo
  sed -n '/^| category/,/^$/p' ${L}_brake_causes.log
  for t in $TAGS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "${L}_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\[Prim\] (train|test):" "${L}_$t.log" | tail -2
      grep -E "^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
      sed -n '/^### Timing rules/,/^| cause/p' "$p" | grep -E "^\| R \+ timing rules"
      sed -n '/^### R + timing corrector vs GBM at fixed/,/^| cause/p' "$p" | grep -E "^\| (FA|[0-9])"
      sed -n '/^#### Recall per brake cause at the fixed/,/^| cause | test onsets | R |/p' "$p" | grep -E "^\|" \
          | grep -v "| R + timing | GBM |"
      sed -n '/^| cause | test onsets | R | R + timing | GBM/,/^$/p' "$p"
      echo; sed -n '/^### Form A rules/,/^### Form B/p' "$p" | sed '1,2d;$d' | head -14
    else
      echo "missing (${L}_$t.log)"; tail -n 12 "${L}_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R|^\| (R \(rules alone\)|R \+ timing corrector|GBM at the corrected) " "$OUT/summary.md"
log "done; summary: $OUT/summary.md (./sync_results.sh -e $NAME)"
