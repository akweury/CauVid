#!/bin/bash
# Agent concepts invented automatically and perceived from the boxes, used by the rules (2026-12-05,
# `agent_concepts.py` + `prim_rules.py --pr_agent_concepts`; CPU, L0s and L1 in parallel). Candidates = agent world
# quantities (speed, acceleration, yaw rate, heading difference, lateral speed, in a junction, on a crossing,
# distance, closing speed, in the ego's lane ahead) x deciles; kept by learnable-from-boxes x novelty (no copy of a
# atom state: GEO and labels) x relevance on the onsets the reference rules miss (a2); one per quantity; the top 8
# become agent labels c:... (classifier on the box track). Then prim_rules:
#   ac       primitives + the agent concepts
#   bkinv    primitives + right of way (bk:) + perception predicates of the last bk_split (reference)
#   bkinvac  primitives + bk: + perception predicates + the agent concepts
# A machine with the SUMO datasets (gt, meta/world, meta/maps.json) and split.json; bk_split run before (felis):
#   screen -dmS agentc bash -c "bash scripts/agent_concepts.sh; exec bash"
# Logs: logs/ac_<ds>*.log; summary: sumo_ped_l1/sync/<time>_agent_concepts_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs

prim() {    # prim <ds label> <exp> <variant> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 "${@:4}" \
      > "logs/ac_$1_$3.log" 2>&1 || echo "[ac] $1 $3 FAILED, see logs/ac_$1_$3.log"
  echo "[ac] $1 $3 done ($(date '+%F %T'))"
}
level() {   # level <ds label> <exp>
  inv=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/bk_$1_cp.log" 2>/dev/null | tail -1 | cut -d' ' -f2)
  prim "$1" "$2" bkinv --pr_bk True ${inv:+--pr_inv "$inv"}          # the reference; its missed train onsets
  pj=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z_]*/prim_rules.md" "logs/ac_$1_bkinv.log" | tail -1)
  pj=${pj%.md}.json
  ./run_roadpp_docker.sh --gpu none --agent_concepts -- --exp "$2" --machine dgx-jing --ac_workers 16 \
      --ac_missed "$pj" > "logs/ac_$1.log" 2>&1 || { echo "[ac] $1 agent_concepts FAILED, see logs/ac_$1.log"; return; }
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/ac_$1.log" | tail -1 | cut -d' ' -f2)
  echo "[ac] $1 agent concepts: $spec ($(date '+%F %T'))"
  prim "$1" "$2" ac --pr_agent_concepts "$spec" &
  sleep 2; prim "$1" "$2" bkinvac --pr_bk True ${inv:+--pr_inv "$inv"} --pr_agent_concepts "$spec" &
  wait
}
echo "[ac] start ($(date '+%F %T'))"
level l0s sumo_ped_l0s &
sleep 5
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_agent_concepts_all
mkdir -p "$OUT"
{
  echo "# Learned agent concepts in the rules (L0s, L1)"
  for ds in l0s l1; do
    d=$(grep -o "/storage-01/[^ ]*_agent_concepts/agent_concepts.md" "logs/ac_${ds}.log" | tail -1)
    echo; echo "# $ds agent concepts"; echo
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/agent_concepts_${ds}.md"; cp "$(dirname "$d")/spec.json" "$OUT/spec_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "missing (logs/ac_${ds}.log)"; tail -n 15 "logs/ac_${ds}.log"
    fi
    for v in ac bkinv bkinvac; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z_]*/prim_rules.md" "logs/ac_${ds}_${v}.log" | tail -1)
      echo; echo "# $ds $v"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${v}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${v}.json" 2>/dev/null
        tail -n +2 "$p"
      else
        echo "missing (logs/ac_${ds}_${v}.log)"; tail -n 15 "logs/ac_${ds}_${v}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^\| (veh|ped) \| [a-z_]+[<>]|^Learned|^\| (A|R): |^\| gradient-boosted model at FA/min <= R|^\| (approach, straight|approach, turning|pedestrian ahead) \|" "$OUT/summary.md" | head -80
echo "[ac] all done ($(date '+%F %T')); summary: $OUT/summary.md"
