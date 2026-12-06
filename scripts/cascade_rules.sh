#!/bin/bash
# Multi-step reasoning with learned rules (2026-12-06; the user: predict whether the other vehicles will brake, then
# whether the ego brakes; e.g. sumo_00331 f67: the lead slows for its turn, the ego follows). Two stages, L2:
#   1 agent rules: prim_rules --pr_head veh:Brake (every vehicle class; one row per vehicle and frame), two variants:
#       box  (scene + self: atoms only)   abk  (+ the agent's bk: right of way, distance to its stop line, its lead...)
#     -> cascade_spec.json (rule set R by atom names)
#   2 ego rules for AV-Brake with --pr_cascade <spec>: the agent rules predict per vehicle and frame "it will brake
#     soon" -> label p:Brake (veh.lead:p:Brake, veh.any:p:Brake@[0-5), ...) in the ego's language; vs the same ego run
#     without it (base). Each with the timing corrector / timing rules; W 5 and W 20 (earlier warnings).
#   screen -dmS cascade bash -c "bash scripts/cascade_rules.sh; exec bash"
# Logs: logs/cr_*.log; summary: sumo_ped_l2/sync/<time>_cascade_rules_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
EXP=sumo_ped_l2
mkdir -p logs
prim() {    # prim <tag> [args]
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp $EXP --machine dgx-jing --pr_workers 10 --pr_scorecard False \
      "${@:2}" > "logs/cr_$1.log" 2>&1 || echo "[cr] $1 FAILED, see logs/cr_$1.log"
  echo "[cr] $1 done ($(date '+%F %T'))"
}
echo "[cr] start ($(date '+%F %T'))"
prim agent_box --pr_head veh:Brake --pr_abk False --pr_neg_keep 0.15 & sleep 3
prim agent_abk --pr_head veh:Brake --pr_abk True --pr_neg_keep 0.15 & sleep 3
prim ego_base --pr_head AV-Brake --pr_timing True &
sleep 3
prim ego_base_w20 --pr_head AV-Brake --pr_timing True --pr_window 20 &
wait
SB=$(grep -oE "/storage-01/[^ ]*/cascade_spec.json" logs/cr_agent_box.log | tail -1)
SA=$(grep -oE "/storage-01/[^ ]*/cascade_spec.json" logs/cr_agent_abk.log | tail -1)
echo "[cr] specs: box $SB; abk $SA"
[ -n "$SB" ] && { prim ego_cas_box --pr_head AV-Brake --pr_timing True --pr_cascade "$SB" & sleep 3; }
[ -n "$SA" ] && { prim ego_cas_abk --pr_head AV-Brake --pr_timing True --pr_cascade "$SA" & sleep 3; }
[ -n "$SA" ] && { prim ego_cas_abk_w20 --pr_head AV-Brake --pr_timing True --pr_window 20 --pr_cascade "$SA" & sleep 3; }
wait
OUT=$OUT_ROOT/$EXP/sync/$(date '+%Y%m%d-%H%M%S')_cascade_rules_all
mkdir -p "$OUT"
{
  echo "# Multi-step reasoning: agent rules (veh:Brake) -> predicted agent label p:Brake -> ego rules (AV-Brake), L2"
  for t in agent_box agent_abk ego_base ego_cas_box ego_cas_abk ego_base_w20 ego_cas_abk_w20; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/cr_$t.log" | tail -1)
    echo; echo "## $t"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$t.md"; cp "${p%.md}.json" "$OUT/prim_rules_$t.json" 2>/dev/null
      [ -f "$(dirname "$p")/cascade_spec.json" ] && cp "$(dirname "$p")/cascade_spec.json" "$OUT/cascade_spec_$t.json"
      grep -E "^\[Prim\] (train|test):|^\[Prim\] cascade" "logs/cr_$t.log" | cut -c1-220
      grep -E "^\| R: |^\| gradient-boosted model at FA/min <= R" "$p"
      sed -n '/^| cause | test onsets | p1/,/^$/p' "$p"
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| (R |GBM)"
      echo "Kept rules with a predicted agent label (p:):"; grep -E "^\| [0-9]+ \|.*p:" "$p" | head -15
    else
      echo "missing (logs/cr_$t.log)"; tail -n 15 "logs/cr_$t.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| R: A \+ residual rules|^\| gradient-boosted model at FA/min <= R|^\| R \+ timing" "$OUT/summary.md"
echo "[cr] all done ($(date '+%F %T')); summary: $OUT/summary.md"
