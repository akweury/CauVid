#!/usr/bin/env bash
# (2026-12-22) Real to sim, G5: the rules learned on ROAD++ (R + the ranked list, main setting) evaluated on a SUMO
# dataset WITHOUT learning there (--pr_apply_from): same language as scripts/r2s_align.sh (3D npz, the ROAD++ GEO cuts,
# the ROAD++ state detectors). Per head: R's events, R + list at FA/min budgets (theta / tau on SUMO val; the timing
# corrector is not transferred), the source's own tau zero-shot, frame AP. Compare with the SUMO-native rules of
# r2s_align.sh (scripts/r2s_apply_table.py).
# Source: the newest <ROOT>/CauVid_output/roadpp/full/sync/*/prim_rules.json with tag $SRC_PREFIX<head>. Runs older than
# 2026-12-22 have no "rules_export": R / list are parsed from the texts and the list score is the best firing rule
# (no noisy-OR clusters); rerun the references for the exact noisy-OR (QUICK=1 SETS=d3hpssofcnlr ... rpp_heads.sh).
#   screen -dmS r2sa bash -c "bash scripts/r2s_apply.sh 2>&1 | tee logs/r2sa.log; exec bash"
# CROSS=1 (wrong-head control): per target head the rules of every OTHER head of its kind (ego: AV-Stop <-> AV-Mov;
# Car: the other Car heads; self: atoms do not exist for an ego head), tag r2sx_<exp>_<target>_from_<source>; the
# diagonal (r2sa) should beat the off-diagonal cells, which should fall towards chance:
#   screen -dmS r2sx bash -c "CROSS=1 bash scripts/r2s_apply.sh 2>&1 | tee logs/r2sx.log; exec bash"
set -u
cd "$(dirname "$0")/.."
EXP=${EXP:-sumo_ped_l2}; WORKERS=${WORKERS:-24}; PAR=${PAR:-8}; CROSS=${CROSS:-}   # CPU only
HEADS=${HEADS:-"AV-Stop AV-Mov Car:Stop Car:MovAway Car:MovTow Car:TurRht Car:TurLft Car:Brake"}
ROOT=${ROOT:-/storage-01/ml-jsha}
DATA=$ROOT/CauVid_Data/synthetic/$EXP
W=${W:-$DATA/meta/wod3d}
STATES=${STATES:-$ROOT/CauVid_Data/roadpp/state_detect/split_211_f0_s2/spec.json}
SRC_DIR=${SRC_DIR:-$ROOT/CauVid_output/roadpp/full/sync}
# (2026-12-23) default source: d3hpssofcnlrg (rules_export + the exported GBM -> noisy-OR list and the GBM transfer);
# the older QUICK references: SRC_PREFIX=rph_d3hpssofcnlrq-s211f0_
SRC_PREFIX=${SRC_PREFIX:-rph_d3hpssofcnlrg-s211f0_}
CUTS=$DATA/meta/r2s_geo_cuts.json
mkdir -p logs
log() { echo "[r2sa] $* ($(date '+%F %T'))"; }
[ -f "$CUTS" ] || { log "no $CUTS (run scripts/r2s_align.sh first)"; exit 1; }
[ -f "$W/summary.json" ] || { log "no 3D npz $W (run scripts/r2s_align.sh first)"; exit 1; }

src_of() {   # src_of <tag>: the newest prim_rules.json of that tag (the tag sits in the first bytes)
  python3 - "$SRC_DIR" "$1" <<'EOF'
import glob, os, sys
d, tag = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(os.path.join(d, "*", "prim_rules.json")), key=os.path.getmtime, reverse=True):
    with open(f, errors="replace") as fh:
        if f'"tag": "{tag}"' in fh.read(4000):
            print(f)
            break
EOF
}

job() {   # job <target head> [<source head>]
  local H=$1 T=${1/:/_} SH=${2:-$1}
  local TS=${SH/:/_}
  local S
  S=$(src_of "$SRC_PREFIX$TS")
  [ -n "$S" ] || { log "no source run $SRC_PREFIX$TS in $SRC_DIR; $H skipped"; return; }
  local TAG="r2sa_${EXP}_$T"
  [ "$SH" = "$H" ] || TAG="r2sx_${EXP}_${T}_from_$TS"
  local X="--exp $EXP --machine dgx-jing --pr_workers $WORKERS --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03 --pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1 \
--pr_rule_list True --pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True \
--pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 \
--pr_list_score noisyor --pr_list_tau_log True --pr_bk False --pr_abk False --pr_geo_cuts_from $CUTS \
--pr_baseline False --pr_sel_diag False --pr_apply_from $S"
  local L=logs/$TAG.log
  log "start $TAG (source $S)"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $X --pr_tag "$TAG" > "$L" 2>&1 \
    && log "done  $TAG" || log "FAILED $TAG ($L)"
}
for H in $HEADS; do
  if [ -n "$CROSS" ]; then
    for SH in $HEADS; do
      [ "$SH" = "$H" ] && continue
      case "$H$SH" in AV-*Car:*|Car:*AV-*) continue ;; esac      # (ego vs agent heads: different atoms)
      job "$H" "$SH" & sleep 3
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    done
  else
    job "$H" & sleep 3
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  fi
done
wait
log "all done; ./sync_results.sh -e $EXP, then python scripts/r2s_apply_table.py"
