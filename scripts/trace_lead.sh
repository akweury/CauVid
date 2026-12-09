#!/bin/bash
# Why are the junction rules lost without the ego-alone data? (2026-12-07) The 25 rules without a road-user atom that
# the pooled run (pool_l0) keeps and the lead-only run (base_l0) does not (configs/hyp/trace_pool_junction.json):
# per rule on sumo_lead_l0 alone - train / val precision, search (rank of its atoms and parents by the bound, in the
# beam?, rank as a child), candidate?, keep test, near-copy pruning (by which rule, Jaccard, bounds).
#   screen -dmS trace bash -c "bash scripts/trace_lead.sh; exec bash"
#   other rules / options: bash scripts/trace_lead.sh --pr_min_lead 5 --pr_hyp configs/hyp/junction_follow.json \
#       --pr_trace configs/hyp/junction_follow.json        (the later --pr_trace wins)
# Output: sumo_lead_l0/sync/<time>_trace_lead/trace.md (./sync_results.sh -e sumo_lead_l0)
EXP=${EXP:-sumo_lead_l0}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
mkdir -p logs
echo "[tr] start ($(date '+%F %T'))"
./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $EXP --machine dgx-jing --pr_workers 12 --pr_head AV-Brake \
    --pr_timing False --pr_scorecard False --pr_trace configs/hyp/trace_pool_junction.json "$@" > logs/tr_lead.log 2>&1 \
    || { echo "[tr] FAILED (logs/tr_lead.log)"; tail -n 15 logs/tr_lead.log; exit 1; }
p=$(grep -aoE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" logs/tr_lead.log | tail -1)
OUT=$OUT_ROOT/$EXP/sync/$(date '+%Y%m%d-%H%M%S')_trace_lead
mkdir -p "$OUT"; cp "$p" "$OUT/prim_rules.md"; cp "${p%.md}.json" "$OUT/prim_rules.json"
sed -n '/^## Trace of given rules/,/^## /p' "$p" | sed '$d' > "$OUT/trace.md"
grep -E "^\[Prim\] (trace|keep test|val: .* rules pass)" logs/tr_lead.log
grep -E "^\| P[0-9]" "$OUT/trace.md" | awk -F'|' '{print $2 "|" $3 "|" $4 "|" $6 "|" $7 "|" $8 "|" $9}' | cut -c1-260
sed -n '/^## Hypothesis rules/,/^## /p' "$p" | grep -E "^\|" | cut -d'|' -f2-8
echo "[tr] done; $OUT/trace.md (./sync_results.sh -e $EXP)"
