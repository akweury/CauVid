#!/usr/bin/env bash
# (2026-12-23) C2 "grounded" (notes_positioning 25a / notes_timeline): does the main system's explanation name the object
# that caused the ego's brake? SUMO why datasets (synth/sumo/run.py --why_from: per AV-Brake onset of the test videos
# the candidate objects and the injected / but-for causes). Per dataset one prim_rules run, head AV-Brake, with the
# ROAD++ main language as scripts/r2s_align.sh (G1 the 3D quantities from the SUMO world, G2 the ROAD++ GEO cuts, G3
# the ROAD++ state detectors; perception only, no map / truth atoms) and:
#   - the ego's own speed / deceleration atoms dropped (ego:v< / ego:dec> / ego:speed<>: the brake itself, they name no
#     object; the GBM gets the same atoms);
#   - anticipation (alarm within 2 s before the onset; DELAY=20: detection [o, o + 2 s) instead);
#   - --pr_why <exp>_why (why_diag): the rules-only system (budgets_list_pure) and the GBM on the same atoms (the
#     component swap, the rest unchanged) per budget: which candidate's removal (atoms recomputed) removes the alarms,
#     vs the causes; score level; the rules' explanations grounded per rule; lead-first / nearest / random.
# The test split = the why videos (step_dataset split.json of each exp; sumo_lead_l0 has no test split: not here).
# LABELS=1 (2026-12-23): the language component swapped - perception + the annotated labels (the simulator's action /
# location / signal-colour labels, the ego's own labels dropped; tag why_<exp>_lab): is the grounding limited by the
# language (proxies such as "a signal ahead", the closing speed of others) or by the reasoner?
#   screen -dmS why bash -c "bash scripts/why_c2.sh 2>&1 | tee logs/why_c2.log; exec bash"
# then ./sync_results.sh -e <exp> -s /storage-01/ml-jsha per exp, python3 scripts/why_table.py
set -u
cd "$(dirname "$0")/.."
EXPS=${EXPS:-"sumo_ped_l1 sumo_ped_l0s sumo_ped_l0 sumo_maps_v8"}
WORKERS=${WORKERS:-24}; PAR=${PAR:-4}; DELAY=${DELAY:-0}; LABELS=${LABELS:-}
STATES=${STATES:-/storage-01/ml-jsha/CauVid_Data/roadpp/state_detect/split_211_f0_s2/spec.json}
REF_LOG=${REF_LOG:-logs/rph_d3hpssofcnlrq-s211f0_AV-Stop.log}     # any ROAD++ reference log: the GEO cuts per fold
DROP='^.?ego:(v|dec|speed)[<>]'
mkdir -p logs
log() { echo "[why] $* ($(date '+%F %T'))"; }
chain() {   # chain <exp>: G1 3D npz (if missing), G2 GEO cuts, the prim_rules run
  local EXP=$1
  local DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$EXP
  local W=$DATA/meta/wod3d CUTS=$DATA/meta/r2s_geo_cuts.json
  [ -d "$DATA/gt" ] || { log "no dataset $DATA"; return 1; }
  [ -f "/storage-01/ml-jsha/CauVid_Data/synthetic/${EXP}_why/meta/why_events.json" ] || { log "no ${EXP}_why"; return 1; }
  if [ -f "$W/summary.json" ]; then log "$EXP: 3D npz exist"; else
    log "$EXP: G1 world -> $W"
    docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w cauvid-pipeline \
      python scripts/sumo_wod3d.py --data "$DATA" --out "$W" --workers 16 > logs/why_wod3d_$EXP.log 2>&1 \
      || { log "$EXP: sumo_wod3d FAILED (logs/why_wod3d_$EXP.log)"; return 1; }
  fi
  if [ -f "$CUTS" ] && [ ! -f "$REF_LOG" ]; then log "$EXP: GEO cuts exist ($CUTS)"; else
  [ -f "$REF_LOG" ] || { log "no ROAD++ reference log $REF_LOG"; return 1; }
  python3 - "$REF_LOG" "$CUTS" <<'EOF' || { log "$EXP: no GEO cuts line in $REF_LOG"; return 1; }
import json, sys
ln = [x for x in open(sys.argv[1], errors="replace") if "GEO cuts (train quantiles): " in x]
cuts = {}
for part in ln[-1].split("GEO cuts (train quantiles): ", 1)[1].strip().split("; "):
    k, _s, v = part.partition(" ")
    cuts[k] = json.loads(v)
json.dump(cuts, open(sys.argv[2], "w"))
EOF
  fi
  local X="--exp $EXP --machine dgx-jing --pr_workers $WORKERS --pr_head AV-Brake --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03 --pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1 \
--pr_rule_list True --pr_wod3d $W --pr_heading True --pr_two_sided True \
--pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 \
--pr_list_score noisyor --pr_list_tau_log True --pr_bk False --pr_abk False --pr_geo_cuts_from $CUTS \
--pr_sel_diag False --pr_why ${EXP}_why"
  local TAG=why_$EXP
  if [ -n "$LABELS" ]; then X="$X --pr_no_labels False --pr_own_labels drop"; TAG=${TAG}_lab
  else X="$X --pr_no_labels True"; fi
  if [ "$DELAY" -gt 0 ]; then X="$X --pr_label_delay $DELAY"; TAG=${TAG}_d$DELAY; fi
  log "$EXP: start ($TAG)"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $X --pr_drop_atoms "$DROP" --pr_tag "$TAG" > "logs/$TAG.log" 2>&1 \
    && log "$EXP: done ($(grep -c 'C2 why (' "logs/$TAG.log") C2 lines)" || log "$EXP: FAILED (logs/$TAG.log)"
}
for E in $EXPS; do
  chain "$E" & sleep 3
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
done
wait
log "all done; per exp ./sync_results.sh -e <exp> -s /storage-01/ml-jsha, then python3 scripts/why_table.py"
