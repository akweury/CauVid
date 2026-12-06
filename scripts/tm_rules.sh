#!/bin/bash
# Timing rules (2026-12-06; the user: the timing must be right, the GBM gets it, the rules must too). With
# --pr_timing True prim_rules now also learns RULES for when: on the frames after an R alarm (6 s), the timing
# corrector's features (the 300 most enriched atoms incl. the p6 closing / TTC / lead atoms, which R rule alarmed
# lately, frames since the last / first alarm, R now) as binary atoms, the head rules' beam search (positives: within
# 0.5 s of an onset; negatives: every other armed frame, e.g. too early), kept greedily on val at FA/min <= R's.
# Reported next to R and the GBM corrector (prim_rules.md "### Timing rules"). Runs (CPU, parallel):
#   l2_brake  L2 AV-Brake      l2_stop  L2 AV-Stop      l1_brake  L1 AV-Brake
#   screen -dmS tmrules bash -c "bash scripts/tm_rules.sh; exec bash"
# Logs: logs/tr_*.log; summary: sumo_ped_l2/sync/<time>_tm_rules_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
run() {     # run <tag> <exp> <head>
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$2" --machine dgx-jing --pr_workers 12 --pr_timing True \
      --pr_head "$3" > "logs/tr_$1.log" 2>&1 || echo "[tr] $1 FAILED, see logs/tr_$1.log"
  echo "[tr] $1 done ($(date '+%F %T'))"
}
echo "[tr] start ($(date '+%F %T'))"
run l2_brake sumo_ped_l2 AV-Brake & sleep 3
run l2_stop sumo_ped_l2 AV-Stop & sleep 3
run l1_brake sumo_ped_l1 AV-Brake &
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_tm_rules_all
mkdir -p "$OUT"
{
  echo "# Timing rules vs the GBM timing corrector (prim_rules p6, --pr_timing True)"
  for t in l2_brake l2_stop l1_brake; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/tr_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      grep -E "^\| R: |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^### Timing rules/,/^## /p' "$p" | sed '$d'
    else
      echo "missing (logs/tr_$t.log)"; tail -n 15 "logs/tr_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (R \(rules alone\)|R \+ timing rules|R \+ timing corrector \(GBM\)|GBM at the GBM-corrected) " "$OUT/summary.md"
echo "before (lead_ttc L2 AV-Brake, recall R / R + GBM corrector / GBM): 0.752 / 0.789 / 0.932"
echo "[tr] all done ($(date '+%F %T')); summary: $OUT/summary.md"
