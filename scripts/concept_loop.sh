#!/bin/bash
# Automatic concept selection and predicate invention (2026-12-05, `concept_loop.py`, CPU only, L0s and L1 in parallel;
# the user: the model itself must realise which concept to learn as a head; a general method, not one head; minutes).
# Per round: head rules -> the missed train onsets; candidate concepts generated from SUMO world quantities of the
# ego's relations x deciles (teacher only); scores: common cause (explained share of the residual cues' information),
# relevance, not a disguised head, learnable from the primitives, novelty (no copy of an atom); the best becomes a
# sub-head: rules of the primitives for it -> invented predicate (their OR) -> appended; tries the top 3 per round,
# withdraws a predicate that adds nothing. Then prim_rules with the invented predicates vs without (events, causes,
# GBM at the same FA/min).
# A machine with the SUMO datasets (gt, meta/world) and split.json of both levels (felis):
#   screen -dmS cloop bash -c "bash scripts/concept_loop.sh; exec bash"
# Logs: logs/cp_<ds>.log, logs/pr_<ds>_{base,inv}.log; summary: sumo_ped_l1/sync/<time>_concept_loop_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXTRA=${EXTRA:-}        # extra concept_loop args, e.g. EXTRA="--cp_rounds 5"
mkdir -p logs

level() {   # level <ds label> <exp>
  echo "[cp] $1 concept loop ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --concept_loop -- --exp "$2" --machine dgx-jing --cp_workers 16 $EXTRA \
      > "logs/cp_$1.log" 2>&1 || { echo "[cp] $1 concept_loop FAILED, see logs/cp_$1.log"; return; }
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/cp_$1.log" | tail -1 | cut -d' ' -f2)
  echo "[cp] $1 rules with / without the invented predicates ($(date '+%F %T')); spec $spec"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 \
      > "logs/pr_$1_base.log" 2>&1 || echo "[cp] $1 prim base FAILED, see logs/pr_$1_base.log" &
  sleep 2
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 \
      --pr_inv "$spec" > "logs/pr_$1_inv.log" 2>&1 || echo "[cp] $1 prim inv FAILED, see logs/pr_$1_inv.log" &
  wait
  echo "[cp] $1 done ($(date '+%F %T'))"
}
level l0s sumo_ped_l0s &
sleep 3
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_concept_loop_all
mkdir -p "$OUT"
{
  echo "# Automatic concept selection and predicate invention (L0s, L1)"
  for ds in l0s l1; do
    echo; echo "# $ds"; echo
    d=$(grep -o "/storage-01/[^ ]*_concept_loop/concept_loop.md" "logs/cp_${ds}.log" | tail -1)
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/concept_loop_${ds}.md"; cp "${d%.md}.json" "$OUT/concept_loop_${ds}.json" 2>/dev/null
      cp "$(dirname "$d")/spec.json" "$OUT/spec_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "concept_loop missing (logs/cp_${ds}.log)"; tail -n 15 "logs/cp_${ds}.log"
    fi
    for v in base inv; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules(_inv)?/prim_rules.md" "logs/pr_${ds}_${v}.log" | tail -1)
      echo; echo "## prim_rules $v ($ds)"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${v}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${v}.json" 2>/dev/null
        tail -n +2 "$p"
      else
        echo "missing (logs/pr_${ds}_${v}.log)"; tail -n 15 "logs/pr_${ds}_${v}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^## (prim_rules|Round)|^\| [0-9] \| [0-9]+ \| [0-9]+/|^\*\*Sub-head|^- [a-z_]+[<>][0-9.e+-]+: |^Invented|^\| (p1|M|A|B|R): |^\| gradient|^\| (approach|pedestrian ahead|red / amber|R1 ped|R3 lead) " "$OUT/summary.md"
echo "[cp] all done ($(date '+%F %T')); summary: $OUT/summary.md"
