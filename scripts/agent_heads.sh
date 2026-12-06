#!/bin/bash
# Other agents' heads (2026-12-06; the user: carry every ego contribution over to the other traffic participants and
# see how well we predict THEIR actions). prim_rules agent mode (--pr_head <class>:<label>): one row per (agent, frame);
# scene atoms (as for the ego, with the ego's navigation bk) + the agent's own self: atoms + its background knowledge
# abk: (the ego's bk transferred to the agent: right of way of its arm, distance / time to its stop line, time since it,
# required deceleration, headway / TTC to its lead and whether the lead brakes, conflicts near it; SUMO truth, tier C).
# Per head two variants: box (self: + scene only) and abk; residual invention + timing corrector as for the ego; events
# per agent track (an alarm episode must begin <= 5 s before the onset), FA per agent-minute.
# Baselines in the same event evaluation: GBM (same atoms), AtomFormer (factor) and the rule-lab rules (alarm_eval
# --ae_export: their per-frame scores per tube uid; the AtomFormer is trained first if missing).
#   screen -dmS agents bash -c "bash scripts/agent_heads.sh [GPU]; exec bash"
#   (L2 on gallus: its atoms are in the local cache; PAR prim runs at once, 8 workers each)
# Logs: logs/ah_*.log; summary: sumo_ped_l2/sync/<time>_agent_heads_all/summary.md (sync with ./sync_results.sh)
GPU=${1:-3}
PAR=${PAR:-6}
HEADS=${HEADS:-"Car:Brake Car:Stop Car:Jun Car:TurLft Car:TurRht Car:MovAway Car:MovTow Car:XingFmLft Car:XingFmRht Car:IncomLane MedVeh:Brake Ped:Wait2X"}
VARIANTS=${VARIANTS:-"box abk"}
EXP=${EXP:-sumo_ped_l2}
RUN=${RUN:-20261206-pedl2}
TAG=${TAG:-l2all}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
SC=$OUT_ROOT/$EXP/baselines/agent_scores_${RUN}.json
COMMON="--exp $EXP --machine dgx-jing --shape_phases True --num_epochs 100 --run_id $RUN"
AEH=$(echo $HEADS | tr ' ' ',')
mkdir -p logs
echo "[ah] start ($(date '+%F %T')); $EXP, heads $HEADS; variants $VARIANTS"

# 1. the baselines' per-frame scores of the agent heads
if [ ! -s "$SC" ]; then
  echo "[ah] AtomFormer / rule-lab scores ($(date '+%F %T'))"
  if ! ./run_roadpp_docker.sh --gpu "$GPU" --alarm_eval -- $COMMON --lab_former factor --ae_rules "*_$TAG" \
        --ae_heads "$AEH" --ae_export "$SC" > logs/ah_export.log 2>&1; then
    if grep -q "no AtomFormer" logs/ah_export.log; then
      echo "[ah] training the AtomFormer ($(date '+%F %T'))"
      ./run_roadpp_docker.sh --gpu "$GPU" --rule_lab -- $COMMON --lab_mlp_only True --lab_former factor \
          > logs/ah_former.log 2>&1
      ./run_roadpp_docker.sh --gpu "$GPU" --alarm_eval -- $COMMON --lab_former factor --ae_rules "*_$TAG" \
          --ae_heads "$AEH" --ae_export "$SC" > logs/ah_export.log 2>&1 \
          || echo "[ah] alarm_eval FAILED (logs/ah_export.log): prim runs without the baselines"
    else
      echo "[ah] alarm_eval FAILED (logs/ah_export.log): prim runs without the baselines"
    fi
  fi
fi
EXT=""
[ -s "$SC" ] && EXT="--pr_ext $SC"

# 2. prim_rules per head and variant, PAR at once
for H in $HEADS; do
  for V in $VARIANTS; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 30; done
    AB=False; [ "$V" = abk ] && AB=True
    LOG="logs/ah_${H/:/_}_$V.log"
    echo "[ah] $H $V ($(date '+%F %T'))"
    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp "$EXP" --machine dgx-jing --pr_workers 8 --pr_head "$H" \
        --pr_abk $AB --pr_neg_keep 0.15 --pr_timing True $EXT > "$LOG" 2>&1 || echo "[ah] $H $V prim FAILED ($LOG)" &
    sleep 5
  done
done
wait

# 3. summary
OUT=$OUT_ROOT/$EXP/sync/$(date '+%Y%m%d-%H%M%S')_agent_heads_all
mkdir -p "$OUT"
cp logs/ah_export.log "$OUT/" 2>/dev/null
a=$(grep -oE "/storage-01/[^ ]*_alarm_eval[a-z0-9_]*/alarm_eval.md" logs/ah_export.log | tail -1)
[ -n "$a" ] && [ -f "$a" ] && cp "$a" "$OUT/alarm_eval.md"
{
  echo "# Other agents' heads: rules (box / abk) vs GBM vs AtomFormer vs rule-lab rules ($EXP, one event evaluation)"
  echo
  echo "Per head and variant: the baselines table (event P / R / FA per agent-minute at R's FA) and the rule set R."
  for H in $HEADS; do
    for V in $VARIANTS; do
      LOG="logs/ah_${H/:/_}_$V.log"
      p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "$LOG" | tail -1)
      echo; echo "## $H $V"; echo
      if [ -n "$p" ] && [ -f "$p" ]; then
        f="${H/:/_}_$V"
        cp "$p" "$OUT/prim_rules_$f.md"; cp "${p%.md}.json" "$OUT/prim_rules_$f.json" 2>/dev/null
        grep -E "^\[Prim\] (train|test):" "$LOG" | tail -2
        echo
        sed -n '/^## Baselines in the same event/,/^Recall per cause/p' "$p" | sed '1,4d;$d'
        echo
        grep -E "^\| (p1: all kept rules|R: A \+ residual rules|gradient-boosted model at FA/min <= R's)" "$p" | head -3
        echo
        sed -n '/^### Form A rules/,/^### Form B/p' "$p" | sed '1,2d;$d' | head -14
      else
        echo "missing ($LOG)"; tail -n 12 "$LOG"
      fi
    done
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules) \|" "$OUT/summary.md"
echo "[ah] all done ($(date '+%F %T')); summary: $OUT/summary.md"
