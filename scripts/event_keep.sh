#!/bin/bash
# Do rules for a situation fail only because they are kept by the FRAME precision? (2026-12-05, prim_rules
# --pr_keep_event / --pr_hyp with event metrics; CPU, L0s and L1 in parallel.) A rule like "near the junction & must
# yield" fires on more frames than the 5 before an onset: its frame precision stays low although its alarm episodes
# may be right. Per level, with the perception predicates of the last bk_split (logs/bk_<ds>_cp.log; the top 3
# concepts of the automatic ranking, invented from the boxes) and the background knowledge bk: (right of way):
#   frame   prim_rules --pr_bk --pr_inv (frame keep, as before) + hypotheses/brake_h3.json (frame and event P / R)
#   event   the same with --pr_keep_event True (val event precision keeps the rules, also in the invention)
#   base_ev primitives only, --pr_keep_event True (the effect of the event keep alone)
# A machine with the SUMO datasets and split.json of both levels; run scripts/bk_split.sh first (felis):
#   screen -dmS evkeep bash -c "bash scripts/event_keep.sh; exec bash"
# Logs: logs/ek_<ds>_*.log; summary: sumo_ped_l1/sync/<time>_event_keep_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HYP=${HYP:-src/exp_roadpp/hypotheses/brake_h3.json}
mkdir -p logs

prim() {    # prim <ds label> <exp> <variant> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 "${@:4}" \
      > "logs/ek_$1_$3.log" 2>&1 || echo "[ek] $1 $3 FAILED, see logs/ek_$1_$3.log"
  echo "[ek] $1 $3 done ($(date '+%F %T'))"
}
level() {   # level <ds label> <exp>
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  if [ -z "$spec" ]; then
    ./run_roadpp_docker.sh --gpu none --concept_loop -- --exp "$2" --machine dgx-jing --cp_workers 16 \
        --cp_force_top 3 --cp_exclude jc_tl,jc_priority,jc_allway,ego_main_road,tl_red,tl_green \
        > "logs/bk_$1_cp.log" 2>&1
    spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" | tail -1 | cut -d' ' -f2)
  fi
  echo "[ek] $1 perception predicates: $spec"
  prim "$1" "$2" frame --pr_bk True --pr_inv "$spec" --pr_hyp "$HYP" &
  sleep 2; prim "$1" "$2" event --pr_bk True --pr_inv "$spec" --pr_hyp "$HYP" --pr_keep_event True &
  sleep 2; prim "$1" "$2" base_ev --pr_keep_event True &
  wait
}
echo "[ek] start ($(date '+%F %T'))"
level l0s sumo_ped_l0s &
sleep 5
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_event_keep_all
mkdir -p "$OUT"
{
  echo "# Frame vs event keep, with right of way (bk:) and perception predicates (inv1:) (L0s, L1)"
  for ds in l0s l1; do
    for v in frame event base_ev; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z_]*/prim_rules.md" "logs/ek_${ds}_${v}.log" | tail -1)
      echo; echo "# $ds $v"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${v}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${v}.json" 2>/dev/null
        tail -n +2 "$p"
      else
        echo "missing (logs/ek_${ds}_${v}.log)"; tail -n 15 "logs/ek_${ds}_${v}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^Candidates|^\| (p1|A|R): |^\| gradient-boosted model at FA/min <= R|^\| (approach, straight|approach, turning|pedestrian ahead) \||^\| (approach|must yield)[a-z (),&]+ \| .inv1|^\| must yield" "$OUT/summary.md"
echo "[ek] all done ($(date '+%F %T')); summary: $OUT/summary.md"
