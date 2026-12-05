#!/bin/bash
# Rules over predicates invented from fixed primitives (2026-12-05, `prim_rules.py`, CPU only, L0s and L1 in parallel).
# Replaces the hand-made bp: / av: predicates: objects (ego, agent groups), box quantities (size, offset from the centre
# line, bottom), their rates, times to reach (tau = 1 / looming), counts, labels and label families, events ("became
# true a..b frames ago", per agent), selectors (any / centre agent / largest), negations; rules = conjunctions of <= 3.
# Self-check: R1 / R3 written in the primitives must be found / covered. Keeps every good rule (no cap), drops near
# copies. Reports the explained share per brake cause vs the hand-made predicates (L0s 0.55, L1 0.59), AP vs a
# gradient-boosted model on all atoms, and the discovered predicates. Target: minutes per level.
# p2 (2026-12-05): predicate invention compresses the kept rules (clusters -> core & invented predicate: A at least
# m of k, B sparse weighted threshold; bound atoms = the same agent); report p1 / A / B: rules, precision, recall, AP.
# p3: Wilson lower bound over the val onsets (--pr_min_lb), atom families merged (cuts / windows -> one OR literal,
# set M), event-level evaluation on every test frame (event precision, onset recall, FA/min; GBM at A's FA/min).
# + the GBM's detection per cause and the onsets only it detects (causes, over-represented atoms): what A lacks.
# A machine with the SUMO datasets and atoms (split.json) of both levels (felis):
#   screen -dmS prim bash -c "bash scripts/prim_rules.sh; exec bash"
# Logs: logs/pr_<ds>.log; summary: sumo_ped_l1/sync/<time>_prim_rules_all/summary.md (sync_results.sh -e sumo_ped_l1).
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXTRA=${EXTRA:-}        # e.g. EXTRA="--pr_beam 500 --pr_max_len 4"
mkdir -p logs

one() {     # one <ds label> <exp>
  echo "[pr] $1 ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 $EXTRA \
      > "logs/pr_$1.log" 2>&1 || echo "[pr] $1 FAILED, see logs/pr_$1.log"
  echo "[pr] $1 done ($(date '+%F %T'))"
}
one l0s sumo_ped_l0s &
one l1 sumo_ped_l1 &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_prim_rules_all
mkdir -p "$OUT"
{
  echo "# Rules over primitive predicates (L0s, L1)"
  for ds in l0s l1; do
    d=$(grep -o "/storage-01/[^ ]*_prim_rules/prim_rules.md" "logs/pr_${ds}.log" | tail -1)
    echo; echo "# $ds"; echo
    if [ -n "$d" ] && [ -f "$d" ]; then
      cp "$d" "$OUT/prim_rules_${ds}.md"; cp "${d%.md}.json" "$OUT/prim_rules_${ds}.json" 2>/dev/null
      tail -n +2 "$d"
    else
      echo "missing (logs/pr_${ds}.log)"; tail -n 15 "logs/pr_${ds}.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^Rows:|^Candidates|^Kept rules together|^\| (p1|M|A|B|R): |^\| gradient|^Residual rules|^\| (approach|pedestrian ahead) |^\| \*\*all|^\| R[13] \(injected\)|^- R[13]|^### Onsets only|^By cause:" "$OUT/summary.md"
echo "[pr] all done ($(date '+%F %T')); summary: $OUT/summary.md"
