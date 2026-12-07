#!/bin/bash
# Precision of the pure junction rule "must give way & about to reach the stop line" in the scene with the ego alone
# (sumo_ego_l0) and with one lead vehicle (sumo_lead_l0), same hypothesis rules (configs/hyp/junction_pure.json;
# diagnosis only, not learned). Question (2026-12-07): does adding a vehicle lower this rule's precision?
#   screen -dmS jprec bash -c "bash scripts/junction_prec.sh; exec bash"
# Summary: sumo_lead_l0/sync/<time>_junction_prec/summary.md
HEAD=${HEAD:-AV-Brake}
mkdir -p logs
prim() {        # prim <exp>
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $1 --machine dgx-jing --pr_workers 12 --pr_timing False \
      --pr_scorecard False --pr_head $HEAD --pr_hyp configs/hyp/junction_pure.json > "logs/jp_$1.log" 2>&1 \
      || echo "[jp] $1 FAILED (logs/jp_$1.log)"
  echo "[jp] $1 done ($(date '+%F %T'))"
}
prim sumo_ego_l0 & sleep 3
prim sumo_lead_l0 &
wait
OUT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_lead_l0/sync/$(date '+%Y%m%d-%H%M%S')_junction_prec
mkdir -p "$OUT"
for e in sumo_ego_l0 sumo_lead_l0; do
  p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/jp_$e.log" | tail -1)
  echo; echo "## $e"; echo
  if [ -n "$p" ] && [ -f "$p" ]; then
    cp "$p" "$OUT/prim_rules_$e.md"
    sed -n '/^## Hypothesis rules/,/^## /p' "$p" | sed '$d'
  else
    echo "missing (logs/jp_$e.log)"; tail -n 12 "logs/jp_$e.log"
  fi
done | tee "$OUT/summary.md"
echo "[jp] done; summary: $OUT/summary.md (./sync_results.sh -e sumo_lead_l0)"
