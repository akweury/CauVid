#!/bin/bash
# Rerun the min-lead (0.5 s) runs of L2 with the corrected target (2026-12-07: with --pr_min_lead the rules are now
# trained to predict the onset 0.5-1.0 s ahead; before, they were trained on the last 0.5 s, which the evaluation
# ignores). The overnight baselines' scores (AtomFormer, rule-lab, nav knowledge) and the L2 cascade spec are reused.
#   screen -dmS l2lead bash -c "bash scripts/l2_lead.sh; exec bash"
# Summary: sumo_ped_l2/sync/<time>_l2_lead_all/summary.md
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HEADS=${HEADS:-"AV-Brake AV-Stop AV-Mov AV-TurLft AV-TurRht"}
SC=$OUT_ROOT/sumo_ped_l2/baselines/night_scores_20261206-pedl2_nav.json
SPEC=$OUT_ROOT/sumo_ped_l2/sync/20261206-182339_prim_rules_bk_ag_abk/cascade_spec.json
EXT=""; [ -s "$SC" ] && EXT="--pr_ext $SC"
CAS=""; [ -s "$SPEC" ] && CAS="--pr_cascade $SPEC"
mkdir -p logs
echo "[ll] start ($(date '+%F %T')); baselines $([ -n "$EXT" ] && echo ok || echo MISSING), cascade $([ -n "$CAS" ] && echo ok || echo MISSING)"
for H in $HEADS; do
  ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l2 --machine dgx-jing --pr_workers 10 \
      --pr_scorecard False --pr_head "$H" --pr_timing True --pr_min_lead 5 $CAS $EXT > "logs/ll_$H.log" 2>&1 \
      || echo "[ll] $H FAILED (logs/ll_$H.log)" &
  sleep 5
done
wait
OUT=$OUT_ROOT/sumo_ped_l2/sync/$(date '+%Y%m%d-%H%M%S')_l2_lead_all
mkdir -p "$OUT"
{
  echo "# L2, min lead 0.5 s, corrected target: the method vs GBM / AtomFormer / rule-lab rules"
  for H in $HEADS; do
    p=$(grep -oE "/storage-01/[^ ]*_prim_rules[a-z0-9_]*/prim_rules.md" "logs/ll_$H.log" | tail -1)
    echo; echo "## $H"; echo
    if [ -n "$p" ] && [ -f "$p" ]; then
      cp "$p" "$OUT/prim_rules_$H.md"; cp "${p%.md}.json" "$OUT/prim_rules_$H.json" 2>/dev/null
      sed -n '/^## Baselines in the same event/,/^Recall per cause/p' "$p" | sed '1,4d;$d'
      sed -n '/^## Timing corrector/,/^| cause/p' "$p" | grep -E "^\| R \+ timing corrector"
    else
      echo "missing (logs/ll_$H.log)"; tail -n 12 "logs/ll_$H.log"
    fi
  done
} > "$OUT/summary.md"
grep -E "^## |^\| (rules R \(prim\)|GBM \(same atoms\)|AtomFormer|rule-lab rules|R \+ timing corrector) \|" "$OUT/summary.md" | cut -c1-150
echo "before the fix (overnight ml5, recall): Brake R 0.632 AF 0.699 GBM 0.816; Stop R 0.444 AF 0.349 GBM 0.627; TurRht R 0.393 AF 0.820"
echo "[ll] done ($(date '+%F %T')); summary: $OUT/summary.md"
