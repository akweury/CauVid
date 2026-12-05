#!/bin/bash
# Upper bound: are the missed junction brakes explained if the rules may use the SUMO truth concepts? (2026-12-05,
# `prim_rules.py --pr_truth True`, analysis only, tier C; CPU, L0s and L1 in parallel.) The ego's world quantities
# (concept_loop.QUANT: time / distance to the junction, the signal, the lead, vehicles, pedestrians, crossings; speed,
# yaw rate, signal state) x deciles become atoms "wq:..." next to the primitives. If the rules with them still miss
# the approach brakes, a second factor is missing from the vocabulary (right of way / conflicts); if they catch them,
# the invented predicate's recall (0.43) is the bottleneck. Compared with the same run without them.
# + hand-written hypothesis rules (HYP, default hypotheses/brake_h1.json; diagnosis only, never learned): precision
# per split and onsets per cause of e.g. "t_junction < 3 s & no signal & vehicle in the junction".
# A machine with the SUMO datasets (gt, meta/world) and split.json of both levels (felis):
#   screen -dmS tbound bash -c "bash scripts/truth_bound.sh; exec bash"
# Logs: logs/tb_<ds>_{base,truth}.log; summary: sumo_ped_l1/sync/<time>_truth_bound_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs

run() {     # run <ds label> <exp> <variant> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 16 "${@:4}" \
      > "logs/tb_$1_$3.log" 2>&1 || echo "[tb] $1 $3 FAILED, see logs/tb_$1_$3.log"
  echo "[tb] $1 $3 done ($(date '+%F %T'))"
}
echo "[tb] start ($(date '+%F %T'))"
run l0s sumo_ped_l0s base &
HYP=${HYP:-src/exp_roadpp/hypotheses/brake_h1.json}     # hypothesis rules (diagnosis only)
sleep 2; run l0s sumo_ped_l0s truth --pr_truth True --pr_hyp "$HYP" &
sleep 2; run l1 sumo_ped_l1 base &
sleep 2; run l1 sumo_ped_l1 truth --pr_truth True --pr_hyp "$HYP" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_truth_bound_all
mkdir -p "$OUT"
{
  echo "# Upper bound with SUMO truth concepts as atoms (L0s, L1)"
  for ds in l0s l1; do
    for v in base truth; do
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules(_truth)?/prim_rules.md" "logs/tb_${ds}_${v}.log" | tail -1)
      echo; echo "# $ds $v"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        cp "$p" "$OUT/prim_rules_${ds}_${v}.md"; cp "${p%.md}.json" "$OUT/prim_rules_${ds}_${v}.json" 2>/dev/null
        tail -n +2 "$p"
      else
        echo "missing (logs/tb_${ds}_${v}.log)"; tail -n 15 "logs/tb_${ds}_${v}.log"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^# l|^Truth concepts|^Kept rules together|^\| (p1|A|R): |^\| gradient-boosted model at FA/min <= A|^\| (approach|pedestrian ahead|red / amber) |^\| (approach|lead) [a-z ,/0-9]+ \| .wq:" "$OUT/summary.md"
echo "[tb] all done ($(date '+%F %T')); summary: $OUT/summary.md"
