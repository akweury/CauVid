#!/bin/bash
# Agent concepts from box changes + their time relation to AV-Brake + rules with them (2026-12-05, `concept_lag.py`,
# `prim_rules.py --pr_extra`, CPU only, L0s and L1 in parallel).
# A  per agent: stopped / same way / oncoming / crossing / slowing (SUMO truth as the teacher) learned from its own box
#    track and the scene's (looming, drift, expansion from the focus of expansion, relative to the scene median):
#    gradient-boosted AUC / F1 vs a symbolic rule of <= 2 literals, per group.
# B  scene quantities (counts, the scene's looming / drift, the light, the centre vehicle, the largest pedestrian,
#    the concept counts / probabilities, their 1 s / 3 s changes) over windows before the row (now .. [40-80) frames
#    ago, max / min): AUC vs the head (the lag profile); the top ones become atoms (spec.json).
# C  prim_rules with these atoms (rules of concept-model atoms only dropped) vs prim_rules without them (p4 baseline):
#    per-cause event recall of rule set A / the GBM, rules, FA/min.
# p5 (2026-12-05): prim_rules adds residual invention (set R = A + rules on the onsets A misses: enriched weak cues,
# near copies dropped, core & at least m of <= 8 / weighted sum, explored past weak steps; val-reliable); both runs.
# A machine with the SUMO datasets (gt, meta/world) and split.json of both levels (felis):
#   screen -dmS clag bash -c "bash scripts/concept_lag.sh; exec bash"
# Logs: logs/cl_<ds>.log, logs/pr_<ds>_{base,cl}.log; summary: sumo_ped_l1/sync/<time>_concept_lag_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXTRA=${EXTRA:-}        # extra prim_rules args, e.g. EXTRA="--pr_beam 500"
mkdir -p logs

level() {   # level <ds label> <exp>
  echo "[cl] $1 concepts + lags ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --concept_lag -- --exp "$2" --machine dgx-jing --cl_workers 16 \
      > "logs/cl_$1.log" 2>&1 || { echo "[cl] $1 concept_lag FAILED, see logs/cl_$1.log"; return; }
  spec=$(grep -o "spec /storage-01/[^ ]*/spec.json" "logs/cl_$1.log" | tail -1 | cut -d' ' -f2)
  echo "[cl] $1 rules with / without the new atoms ($(date '+%F %T')); spec $spec"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 $EXTRA \
      > "logs/pr_$1_base.log" 2>&1 || echo "[cl] $1 prim base FAILED, see logs/pr_$1_base.log" &
  sleep 2
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 $EXTRA \
      --pr_extra "$spec" > "logs/pr_$1_cl.log" 2>&1 || echo "[cl] $1 prim cl FAILED, see logs/pr_$1_cl.log" &
  wait
  echo "[cl] $1 done ($(date '+%F %T'))"
}
level l0s sumo_ped_l0s &
level l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_concept_lag_all
mkdir -p "$OUT"
{
  echo "# Agent concepts from box changes, their time relation to AV-Brake, rules with them (L0s, L1)"
  for ds in l0s l1; do
    echo; echo "# $ds"; echo
    d=$(grep -o "/storage-01/[^ ]*_concept_lag/concept_lag.md" "logs/cl_${ds}.log" | tail -1)
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/concept_lag_${ds}.md"; cp "${d%.md}.json" "$OUT/concept_lag_${ds}.json" 2>/dev/null
      cp "$(dirname "$d")/spec.json" "$OUT/spec_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "concept_lag missing (logs/cl_${ds}.log)"; tail -n 15 "logs/cl_${ds}.log"
    fi
    for v in base cl; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules(_cl)?/prim_rules.md" "logs/pr_${ds}_${v}.log" | tail -1)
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
grep -E "^# l|^## prim_rules|^\| (stopped|same_way|oncoming|crossing|slowing) |^Extra atoms|^\| (p1|M|A|B|R): |^\| gradient|^Residual rules|^\| (approach|pedestrian|red|R1|R3|slower|lead|in junction|car following|open road)" "$OUT/summary.md"
echo "[cl] all done ($(date '+%F %T')); summary: $OUT/summary.md"
