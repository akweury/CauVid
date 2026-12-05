#!/bin/bash
# Knowledge given, perception invented (2026-12-05; the user: concepts like right of way can be given as background
# knowledge). Per level (CPU, L0s and L1 in parallel):
#   1 concept_loop --cp_force_top 3: the top 3 concepts of the automatic ranking (the knowledge's inputs excluded:
#     junction control, main road, signal state) invented from the primitives only -> spec (perception predicates,
#     e.g. inv1:t_junction<2);
#   2 prim_rules: base | bk (background knowledge bk:must_yield / has_priority / ped_priority, traffic law grounded
#     by SUMO's map truth: assumed observed) | bk + the invented perception predicates. Does the rule search find
#     "near the junction & must yield" from the boxes once the right of way is known?
# A machine with the SUMO datasets (gt, meta/world, meta/maps.json) and split.json of both levels (felis):
#   screen -dmS bksplit bash -c "bash scripts/bk_split.sh; exec bash"
# Logs: logs/bk_<ds>_*.log; summary: sumo_ped_l1/sync/<time>_bk_split_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXCL=jc_tl,jc_priority,jc_allway,ego_main_road,tl_red,tl_green
mkdir -p logs

prim() {    # prim <ds label> <exp> <variant> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 "${@:4}" \
      > "logs/bk_$1_$3.log" 2>&1 || echo "[bk] $1 $3 FAILED, see logs/bk_$1_$3.log"
  echo "[bk] $1 $3 done ($(date '+%F %T'))"
}
level() {   # level <ds label> <exp>
  prim "$1" "$2" base &
  sleep 2; prim "$1" "$2" bk --pr_bk True &
  ./run_roadpp_docker.sh --gpu none --concept_loop -- --exp "$2" --machine dgx-jing --cp_workers 16 \
      --cp_force_top 3 --cp_exclude "$EXCL" > "logs/bk_$1_cp.log" 2>&1 || echo "[bk] $1 concept_loop FAILED"
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" | tail -1 | cut -d' ' -f2)
  echo "[bk] $1 perception predicates: $spec ($(date '+%F %T'))"
  [ -n "$spec" ] && prim "$1" "$2" bkinv --pr_bk True --pr_inv "$spec"
  wait
}
echo "[bk] start ($(date '+%F %T'))"
level l0s sumo_ped_l0s &
sleep 5
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_bk_split_all
mkdir -p "$OUT"
{
  echo "# Knowledge given (right of way), perception invented (L0s, L1)"
  for ds in l0s l1; do
    d=$(grep -o "/storage-01/[^ ]*_concept_loop/concept_loop.md" "logs/bk_${ds}_cp.log" | tail -1)
    echo; echo "# $ds concept_loop (forced top 3)"; echo
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/concept_loop_${ds}.md"; cp "$(dirname "$d")/spec.json" "$OUT/spec_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "missing (logs/bk_${ds}_cp.log)"; tail -n 15 "logs/bk_${ds}_cp.log"
    fi
    for v in base bk bkinv; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z_]*/prim_rules.md" "logs/bk_${ds}_${v}.log" | tail -1)
      echo; echo "# $ds $v"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${v}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${v}.json" 2>/dev/null
        tail -n +2 "$p"
      else
        echo "missing (logs/bk_${ds}_${v}.log)"; tail -n 15 "logs/bk_${ds}_${v}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^- [a-z_]+[<>][0-9.e+-]+: |^Background|^Invented|^\| (A|R): |^\| gradient-boosted model at FA/min <= R|^\| (approach, straight|approach, turning|pedestrian ahead) " "$OUT/summary.md"
echo "[bk] all done ($(date '+%F %T')); summary: $OUT/summary.md"
