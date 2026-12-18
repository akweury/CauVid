#!/bin/bash
# Simulated annotator bias on SUMO pedestrians (2026-12-18, after ROAD++ ped_viz: moving pedestrians are labelled
# late, only once close). prim_rules --pr_label_gate gates the head's label of train / val (and of test unless
# --pr_label_gate_test true):
#   g0  no gate (clean labels)
#   g1  det:D               labelled from the first frame the pedestrian is closer than D m
#   g2  soft:D:delay:drop   random attention distance [D/2, 3D/2), random start delay, a track never labelled (drop)
# Each gate is evaluated on gated test labels (the benchmark score) and on true test labels (the behaviour).
# Rules (R + timing + list) and the GBM baseline, same flags as the ROAD++ heads (rpp_heads.sh). Summary (Mac):
#   python scripts/label_gate_table.py   (after ./sync_results.sh -e sumo_ped_l2)
# Run from the repo root on a server with the sumo_ped_l2 atoms (scripts/atoms_share.sh pull sumo_ped_l2):
#   screen -dmS lgate bash -c "bash scripts/label_gate.sh 2>&1 | tee logs/label_gate.log; exec bash"
EXP=${EXP:-sumo_ped_l2}
HEADS=${HEADS:-"Ped:Mov Ped:Xing Ped:Wait2X"}
D=${D:-15}
G2=${G2:-"soft:$D:3:0.3"}
PAR=${PAR:-10}
WORKERS=${WORKERS:-8}
mkdir -p logs
B="--exp $EXP --machine dgx-jing --pr_workers $WORKERS --pr_abk False --pr_neg_keep 0.15 --pr_timing True \
--pr_scorecard False --pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_r_pool True --pr_hp_max 20 \
--pr_hp_min_new 1 --pr_rule_list True"

JOBS=()
for H in $HEADS; do
  JOBS+=("g0 gated $H")
  for g in g1 g2; do for te in gated true; do JOBS+=("$g $te $H"); done; done
done

job() {
  local g=$1 te=$2 H=$3 spec=""
  case $g in g1) spec="det:$D" ;; g2) spec="$G2" ;; esac
  local T=lg_${g}_${te}_${H/:/_}
  echo "[lgate] start $T ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $B --pr_head "$H" --pr_tag "$T" \
      ${spec:+--pr_label_gate $spec --pr_label_gate_test $te} > "logs/$T.log" 2>&1 \
    && echo "[lgate] done  $T ($(date '+%F %T'))" || echo "[lgate] FAILED $T (logs/$T.log)"
}
export -f job; export B D G2
echo "[lgate] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T')); D=$D, g2=$G2"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[lgate] all done ($(date '+%F %T'))"
