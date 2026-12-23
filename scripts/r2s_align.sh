#!/usr/bin/env bash
# (2026-12-22) Real to sim, step 1: language alignment (notes_positioning sec. 24 / 24a). The ROAD++ main setting's
# atoms computed on a SUMO dataset by the SAME code path:
#   G1  the 3D quantities: SUMO world -> wod3d-format npz (scripts/sumo_wod3d.py; --pr_wod3d)
#   G2  the GEO cuts of the ROAD++ run (--pr_geo_cuts_from; the atom names carry the cut values)
#   G3  the ROAD++ state detectors (--pr_states, the ROAD++ spec; SUMO videos get the full models)
# no map / truth atoms (--pr_bk False --pr_abk False), no labels; QUICK (no GBM). Both sides with --pr_atom_rates:
# scripts/r2s_align_table.py compares the atoms' rates per family.
#   1. ROAD++ reference (once, 8 heads):  QUICK=1 SETS=d3hpssofcnlr HEADS="..." bash scripts/rpp_heads.sh
#   2. this script (waits for nothing: run it after 1):
#      screen -dmS r2s bash -c "bash scripts/r2s_align.sh 2>&1 | tee logs/r2s.log; exec bash"
set -u
cd "$(dirname "$0")/.."
EXP=${EXP:-sumo_ped_l2}; WORKERS=${WORKERS:-24}; PAR=${PAR:-8}   # CPU only (no GPU step)
# GBM=1 (2026-12-23): the same runs WITH the GBM baseline (tag r2sg_<exp>_<head>): the SUMO-native GBM, the reference of
# the GBM transfer (scripts/r2s_apply.sh); the 3D npz / cuts steps are skipped when present
GBM=${GBM:-}
HEADS=${HEADS:-"AV-Stop AV-Mov Car:Stop Car:MovAway Car:MovTow Car:TurRht Car:TurLft Car:Brake"}
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$EXP
W=${W:-$DATA/meta/wod3d}
STATES=${STATES:-/storage-01/ml-jsha/CauVid_Data/roadpp/state_detect/split_211_f0_s2/spec.json}
REF_LOG=${REF_LOG:-logs/rph_d3hpssofcnlrq-s211f0_AV-Stop.log}     # any ROAD++ reference log: the cuts are per fold
CUTS=$DATA/meta/r2s_geo_cuts.json
mkdir -p logs
log() { echo "[r2s] $* ($(date '+%F %T'))"; }

[ -d "$DATA/gt" ] || { log "no dataset $DATA"; exit 1; }
if [ -f "$W/summary.json" ]; then log "3D npz exist ($W)"; else
  log "G1: $EXP world -> $W"
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w cauvid-pipeline \
    python scripts/sumo_wod3d.py --data "$DATA" --out "$W" --workers 32 > logs/r2s_wod3d_$EXP.log 2>&1 \
    || { log "sumo_wod3d FAILED (logs/r2s_wod3d_$EXP.log)"; exit 1; }
  tail -n 1 logs/r2s_wod3d_$EXP.log
fi
[ -f "$REF_LOG" ] || { log "no ROAD++ reference log $REF_LOG (step 1 first)"; exit 1; }
python3 - "$REF_LOG" "$CUTS" <<'EOF' || { log "no GEO cuts line in $REF_LOG"; exit 1; }
import json, sys
ln = [x for x in open(sys.argv[1], errors="replace") if "GEO cuts (train quantiles): " in x]
cuts = {}
for part in ln[-1].split("GEO cuts (train quantiles): ", 1)[1].strip().split("; "):
    k, _s, v = part.partition(" ")
    cuts[k] = json.loads(v)
json.dump(cuts, open(sys.argv[2], "w"))
print("[r2s] G2: GEO cuts", cuts)
EOF

job() {   # job <head>
  local H=$1 T=${1/:/_}
  local X="--exp $EXP --machine dgx-jing --pr_workers $WORKERS --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03 --pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1 \
--pr_rule_list True --pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True \
--pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 \
--pr_list_score noisyor --pr_list_tau_log True --pr_bk False --pr_abk False --pr_geo_cuts_from $CUTS \
--pr_atom_rates True --pr_sel_diag False"
  local TAG=r2s_${EXP}_$T
  if [ -n "$GBM" ]; then TAG=r2sg_${EXP}_$T; else X="$X --pr_baseline False"; fi
  local L=logs/$TAG.log
  log "start $H ($TAG)"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $X --pr_tag "$TAG" > "$L" 2>&1 \
    && log "done  $H" || log "FAILED $H ($L)"
}
for H in $HEADS; do
  job "$H" & sleep 3
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
done
wait
log "all done; ./sync_results.sh -e $EXP and -e full, then python scripts/r2s_align_table.py"
