#!/usr/bin/env bash
# (2026-12-15) ROAD++ predictability over all heads with enough events (tab_roadpp table 7: the mean over the heads).
# 1. scripts/roadpp_heads.py counts the onsets of every head per split (prim_rules' definitions) and selects those
#    with train >= MIN_TRAIN and test >= MIN_TEST onsets (the others: too few events, not run);
# 2. per selected head prim_rules runs through a queue of PAR parallel jobs; logs/rph_<setting>[_former]_<head>.log.
#    Settings - the alarm window relative to the onset o, on boxes (b) or + 3D (3, causal wod3d_c):
#      f3     forecast    alarm in [o - 4 s, o - 2 s)   (--pr_event_lead 40 --pr_min_lead 20)
#      b, 3   anticipate  alarm in [o - 2 s, o)         (the default)
#      db, d3 detect      alarm in [o, o + 2 s)         (--pr_label_delay 20: the current state; the target's own
#                                                        action labels are dropped from the atoms)
#      d3h, 3h            d3 / 3 + --pr_heading True (the agents' yaw rate and heading relative to the ego)
#      d3hs               d3h + --pr_two_sided True (opening>, dist_steady, v_obj>=, acc>)
#      d3hr               d3h + --pr_refine True (the rules' thresholds tuned on fine ladders after the search)
#      d3hp               d3h + --pr_no_labels True (perception only: boxes, tracks, classes, lidar, odometry; no label)
#    PERCEPTION ONLY (the default since 2026-12-16):
#      d3hp   detect (main)     d3hps   + two-sided     dbp   detect, 2D boxes only (no lidar / heading)
#      f3hp   forecast          3hp     anticipate
#      d3hps4 d3hps + --pr_max_len 4 (rules of up to 4 atoms instead of 3; 2026-12-16)
#      d3hpsa d3hps + --pr_track_age (age<c / age>=c: how long the agent has been visible; 2026-12-16)
#      d3hpsw d3hps + --pr_window_fix (supplements of R where only a literal's window mismatches; 2026-12-16)
#      d3hpst d3hps + --pr_temporal --pr_past_pose (was[a-b): past motion / heading / side states: orders; 2026-12-16)
#      d3hpso d3hps + --pr_order (ever:X / seq:A->B over the last 8 s: heading / side / turn order, no fixed windows; 2026-12-16)
#      d3hpsp d3hps + --pr_r_pool (R selected on train + val pooled evidence, not val alone; 2026-12-17)
#      d3hpsop d3hpso + --pr_r_pool
#      d3hpspx d3hpsp + --pr_hp_max 20 --pr_hp_min_new 1 (pooled R may take more rules: spare precision -> recall; 2026-12-17)
#      d3hpsl  d3hps + --pr_rule_list (the other kept rules as a ranked list below R + timing: recall past R's cap; 2026-12-17)
#      d3hpss  d3hps + detected agent states st_* (state_detect.py); d3hpsso + their order (2026-12-17)
#      d3hpslt d3hps + literal test of R (natural contrasts, report); d3hpslta: redundant literals dropped (2026-12-17)
#      d3hpsc  d3hps + city invariance keep test (val); d3hpscp: on train + val (2026-12-17)
#      d3hpsf  d3hps + the list uncapped (precision >= 0.05, 1 video): fill the FA budget; d3hpsf5 + keep test 0.5 (2026-12-17)
#    (3l, --pr_min_lead 20 with the default event lead 20, had an EMPTY window [o - 2 s, o - 2 s): recall 0 by
#    construction - replaced by f3 on 2026-12-15; prim_rules now refuses it.)
#   screen -dmS rpp_heads bash -c "PAR=8 bash scripts/rpp_heads.sh 2>&1 | tee logs/rpp_heads.log; exec bash"
# MODEL=former: the Transformer in the GBM's place (and the rules again), one job per GPU of GPUS (lock dirs
#   logs/.rph_gpu<g>), e.g. on felis:
#   screen -dmS rph_former bash -c "MODEL=former GPUS='3 4 5 7' PAR=4 SETS='d3' HEADS='...' bash scripts/rpp_heads.sh \
#     2>&1 | tee logs/rph_former.log; exec bash"
# SPLIT=<split.json as the container sees it>: --pr_split_file (a machine whose atoms link of exp full dangles would
#   otherwise fall back to <output>/prim_split.json or an own split from the gt split_ids - not the split of the runs
#   so far: val = 119 videos), e.g. SPLIT=/storage-01/ml-jsha/CauVid_output/roadpp/full/meta/split_atoms.json
# SPLIT_TAG=<name> (2026-12-16, with SPLIT): part of the run tag (rph_<setting>-<name>[_former]_<head>) and log name,
#   e.g. SPLIT=.../meta/split_111_f0.json SPLIT_TAG=s111f0 (scripts/make_split.py); roadpp_det_table.py --split s111f0
# DEFAULT (2026-12-16): SPLIT=$META/split_211_f$FOLD.json, SPLIT_TAG=s211f$FOLD with FOLD=0 (2:1:1: 4 folds of 4
#   hash-ordered video groups G0-G3; fold k: test G_k, val G_k+1, train the other two; every video is a test video in
#   exactly one fold). SPLIT=main: the old 556 / 119 / 119 split.
# HEADS="..." skips the count. Runs that exist already (SKIP, setting:head) are not repeated.
# VIZ=<n> (2026-12-16): no search - failure clips of the finished runs (setting x head x split; the latest sync run
#   with the same tag): n missed onsets + n false alarms + 4 detections of the test videos as mp4 (prim_rules
#   --pr_viz_spec auto, src/exp_roadpp/rule_viz.py) -> <output>/sync/<time>_rule_viz_<tag>/, logs/rph_..._viz.log, e.g.
#   screen -dmS rph_viz bash -c "VIZ=12 PAR=2 SETS='d3hps' HEADS='Car:MovAway Car:MovTow' bash scripts/rpp_heads.sh \
#     2>&1 | tee logs/rph_viz.log; exec bash"
# VIZ_TP=<n> (2026-12-17): detected onsets (success examples), one per rule of R first; VIZ=0 VIZ_TP=8: successes only
set -u
cd "$(dirname "$0")/.."
MIN_TRAIN=${MIN_TRAIN:-50}; MIN_TEST=${MIN_TEST:-20}; SETS=${SETS:-"d3hpssofcnl"}; PAR=${PAR:-8}
# (2026-12-18) default setting: semantic states + order, the uncapped rule list, budget thresholds on a held-out
# calibration half of val (d3hpssofc: mean area .570 vs GBM .548 on the 8 main heads; test FA within the budgets)
VIZ=${VIZ:-}; VIZ_TP=${VIZ_TP:-}; QUICK=${QUICK:-}; COV=${COV:-}; CTX=${CTX:-}; FAITH=${FAITH:-}; FAITH_N=${FAITH_N:-}; WORKERS=${WORKERS:-24}; SKIP=${SKIP:-""}; MODEL=${MODEL:-hgb}; GPUS=${GPUS:-"0"}; SPLIT=${SPLIT:-}; SPLIT_TAG=${SPLIT_TAG:-}
# (2026-12-16, the user) the default split: 2:1:1, fold FOLD (0-3; scripts/make_split.py --ratio 2:1:1);
# SPLIT=main: the old 556 / 119 / 119 split (no --pr_split_file, no tag)
META=/storage-01/ml-jsha/CauVid_output/roadpp/full/meta; FOLD=${FOLD:-0}
if [ -z "$SPLIT" ]; then SPLIT=$META/split_211_f$FOLD.json; SPLIT_TAG=${SPLIT_TAG:-s211f$FOLD}; fi
if [ "$SPLIT" = main ]; then SPLIT=""; SPLIT_TAG=""; fi
if [ -n "$SPLIT" ] && [ ! -f "$SPLIT" ]; then
  echo "[heads] split $SPLIT missing (python3 scripts/make_split.py --ratio 2:1:1)"; exit 1
fi
echo "[heads] split: ${SPLIT:-556 / 119 / 119 (main)} (tag ${SPLIT_TAG:-none})"
if [ "$MODEL" = former ]; then for g in $GPUS; do rm -rf logs/.rph_gpu$g; done; fi   # (stale locks of OUR GPUs:
# two former queues on disjoint GPUS can run side by side)
W=/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c
STATES=${STATES:-/storage-01/ml-jsha/CauVid_Data/roadpp/state_detect/split_211_f0_s2/spec.json}
ENVMAP=${ENVMAP:-/storage-01/ml-jsha/CauVid_Data/roadpp/city_splits/video_env.json}
mkdir -p logs

if [ -z "${HEADS:-}" ]; then
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v "$PWD":/w -w /w cauvid-pipeline \
    python scripts/roadpp_heads.py --min_train "$MIN_TRAIN" --min_test "$MIN_TEST" > logs/roadpp_heads.log 2>&1 \
    || { echo "[heads] count FAILED (logs/roadpp_heads.log)"; exit 1; }
  HEADS=$(tail -1 logs/roadpp_heads.log)
  sed -n '/^head |/,/^\[heads\]/p' logs/roadpp_heads.log
fi
echo "[heads] heads: $HEADS"

job() {   # job <setting> <head>
  local s=$1 H=$2 T=${2/:/_}
  local B="--exp full --machine dgx-jing --pr_workers ${WORKERS:-24} --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_min_box_h 0.03 \
--pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1 --pr_rule_list True"
  # (2026-12-17, the user) + the ranked rule list below R + timing by default (d3hpsl, 12 heads: mean recall @0.25
  # .27 -> .41, GBM .28; runs before 2026-12-17 13:00 have no list rows)
  # (2026-12-17, the user) R selected on train + val pooled, <= 20 rules, >= 1 new onset each: the default of every
  # setting from now on (d3hpspx on folds 0 + 1: mean recall @0.25 .30 -> .35 over d3hps, FA <= .12); runs before
  # 2026-12-17 10:40 used val alone, <= 12 rules, >= 2 new onsets
  local X
  case $s in
    b)  X="" ;;
    3)  X="--pr_wod3d $W" ;;
    f3) X="--pr_wod3d $W --pr_event_lead 40 --pr_min_lead 20" ;;
    d3) X="--pr_wod3d $W --pr_label_delay 20" ;;
    db) X="--pr_label_delay 20" ;;
    d3h) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True" ;;     # (2026-12-16) + agent orientation / yaw rate
    3h)  X="--pr_wod3d $W --pr_heading True" ;;
    d3hs) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_two_sided True" ;;   # + both ladder sides
    d3hk) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_keep_event True --pr_min_val_onsets 4 --pr_min_lb 0.6" ;;   # stricter val keep test
    d3hr) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_refine True" ;;   # thresholds tuned
    d3hp) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True" ;;   # perception only
    # (2026-12-16) perception-only inputs = the default from now on
    d3hps) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True" ;;
    d3hps4) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_max_len 4" ;;   # rules of up to 4 atoms
    d3hpsa) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_track_age True" ;;   # + track age
    d3hpsw) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_window_fix True" ;;   # + R window fix
    d3hpst) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_temporal True --pr_past_pose True" ;;   # + past states (order)
    d3hpso) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_order True" ;;   # + order states (ever / seq)
    d3hpsp) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_r_pool True" ;;   # + pooled R selection
    d3hpsop) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_order True --pr_r_pool True" ;;   # + order + pooled R
    d3hpspx) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1" ;;   # + pooled R, more rules
    d3hpsl) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_rule_list True" ;;   # + ranked rule list below R + timing (2026-12-17)
    # (2026-12-17, the user: use the whole FA budget) the list uncapped, down to precision 0.05 and 1 video; f5: also a
    # looser keep test (val precision >= 0.5 instead of 0.7: more candidate rules)
    # (2026-12-17, the user: shortcuts on ROAD++) rule-level invariance over the Waymo cities (sf / phx / other):
    # a kept rule must reach val precision 0.7 (Wilson upper bound) in every city it fires in; c: on val, cp: train + val
    d3hpsc)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_env_map $ENVMAP --pr_env_key city --pr_env_on val" ;;
    d3hpscp) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_env_map $ENVMAP --pr_env_key city --pr_env_on pool" ;;
    # (2026-12-17, the user: shortcuts by natural contrasts) per rule of R and literal: the rule without it on train +
    # val (its alarms where the literal is false); lt: report only, lta: redundant literals dropped (R stays >= hp)
    # (2026-12-17, the user: rules over semantic states) detected agent states (state_detect.py) as labels st_*;
    # ss: the states, sso: + their order (ever / seq over 8 s); the GBM gets the same atoms
    d3hpss)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order False" ;;
    d3hpsso) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True" ;;
    # (2026-12-18) pedestrian labels are noisy (ped_viz): g = annotation-gating control, rules + GBM see only the
    # target's box height / distance / track age; ssonp = states without the pedestrian states (are they needed?)
    d3hpsg)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_track_age True --pr_gate_only True" ;;
    d3hpssonp) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_states_groups veh,cyc" ;;
    # (2026-12-18) states + order + the uncapped list (fill): the rules use the whole FA budget
    d3hpssof) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1" ;;
    # (2026-12-18, AV-Mov diagnosis) + the ego's measured kinematics two-sided with held-for windows (GBM: same atoms)
    d3hpssoek) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_ego_kin True" ;;
    d3hpssoeky) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_ego_kin True --pr_ego_yaw True" ;;   # + the ego's yaw rate
    # (2026-12-18) + half of val held out to choose the budget thresholds (val under-estimated test FA)
    d3hpssofc) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5" ;;
    # (2026-12-18) on the calibrated default: n = the list's evidence summed (noisy-OR over clusters of near-duplicate
    # rules); ky = + the ego's kinematics and yaw rate (all atom families on)
    d3hpssofcn)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor" ;;
    d3hpssofcnl)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True" ;;
    # (2026-12-22, information gap) the default setting d3hpssofcnl with the alarm window moved before the onset:
    # f3: forecast [o - 4 s, o - 2 s), 3: anticipate [o - 2 s, o); same atoms, states, list, calibration (no label delay)
    f3hpssofcnl)  X="--pr_wod3d $W --pr_event_lead 40 --pr_min_lead 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True" ;;
    3hpssofcnl)   X="--pr_wod3d $W --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True" ;;
    # (2026-12-22, interpretability) + predicate invention after the search (--pr_abstract): ab = the list kept by
    # cover (only abstract rules that add a selection onset), aba = every abstract rule in the list
    d3hpssofcnlab)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_abstract True --pr_abs_merge any" ;;
    d3hpssofcnlaba) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_abstract True --pr_abs_list all --pr_abs_merge any" ;;
    # (2026-12-22) v2: merges only into coherent predicates (one subject, <= 3 stems); ab2 list cover, ab2a list all
    d3hpssofcnlab2)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_abstract True" ;;
    d3hpssofcnlab2a) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_abstract True --pr_abs_list all" ;;
    d3hpssofcnlnd)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_child_dominate 0" ;;   # (2026-12-20, search ablation) no dominance pruning
    d3hpssofcnlns)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_child_seeds 0" ;;   # (2026-12-20, search ablation) no representative (seed) slots
    d3hpssofcnlpb)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_child_dominate 0 --pr_child_seeds 0" ;;   # (2026-12-20, search ablation) plain beam: neither
    d3hpssofcnlrd)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_child_dominate 0.95 --pr_child_dom_mode relaxed" ;;   # (2026-12-20, search ablation) relaxed dominance
    # (2026-12-22, real to sim) the default + the atom rates per split (json atom_rates; the json also records the
    # GEO cuts): the ROAD++ side of the language alignment check (scripts/r2s_align.sh)
    d3hpssofcnlr)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_atom_rates True" ;;
    # (2026-12-23, real to sim G5) + the GBM pickled with its feature atoms (--pr_gbm_export): the source of
    # scripts/r2s_apply.sh for the rules-vs-GBM transfer (run WITHOUT QUICK, so the GBM is trained)
    d3hpssofcnlrg) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_atom_rates True --pr_gbm_export True" ;;
    d3hpssofcnlc40)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_children 40" ;;   # (2026-12-20, search ablation) full method, 40 children per parent
    d3hpssofcnlpbc40)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_list_score noisyor --pr_list_tau_log True --pr_child_dominate 0 --pr_child_seeds 0 --pr_children 40" ;;   # (2026-12-20, search ablation) plain beam, 40 children
    d3hpssofcky) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_states $STATES --pr_st_order True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 --pr_ego_kin True --pr_ego_yaw True" ;;
    d3hpslt)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_lit_test diag" ;;
    d3hpslta) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_lit_test apply" ;;
    d3hpsf)  X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1" ;;
    d3hpsf5) X="--pr_wod3d $W --pr_label_delay 20 --pr_heading True --pr_no_labels True --pr_two_sided True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_min_prec 0.5" ;;
    f3hp)  X="--pr_wod3d $W --pr_event_lead 40 --pr_min_lead 20 --pr_heading True --pr_no_labels True" ;;
    3hp)   X="--pr_wod3d $W --pr_heading True --pr_no_labels True" ;;
    dbp)   X="--pr_label_delay 20 --pr_no_labels True" ;;   # 2D boxes only (no lidar, no heading)
    *)  echo "[heads] unknown setting $s"; return 1 ;;
  esac
  [ -n "$SPLIT" ] && X="$X --pr_split_file $SPLIT"
  # (2026-12-17) QUICK=1: no GBM, no R-selection diagnosis (the GBM does not change with R-side changes; its numbers
  # stay in the full runs); tag <setting>q so the tables keep the full runs
  [ -n "$QUICK" ] && { X="$X --pr_baseline False --pr_sel_diag False"; s=${s}q; }
  # (2026-12-18) COV=1: the list coverage diagnosis (--pr_cov_diag; needs the GBM: not with QUICK), tag suffix d
  [ -n "$COV" ] && { X="$X --pr_cov_diag True"; s=${s}d; }
  # (2026-12-19) CTX=1: the context (shortcut) audit (--pr_ctx_audit; diagnosis only), tag suffix x
  [ -n "$CTX" ] && { X="$X --pr_ctx_audit True"; s=${s}x; }
  # (2026-12-23) FAITH=1: the faithfulness test C1 (--pr_faith; diagnosis only), tag suffix f; FAITH_N alarms per
  # system and budget (default 200). With QUICK: the rules systems only (no GBM; its side from a run without QUICK)
  [ -n "$FAITH" ] && { X="$X --pr_faith True --pr_faith_n ${FAITH_N:-200}"; s=${s}f; }
  local V=""
  [ -n "$VIZ" ] && { X="$X --pr_viz_spec auto --pr_viz_num $VIZ --pr_viz_tp ${VIZ_TP:-4}"; V=_viz; }
  local G=none M=""
  if [ "$MODEL" = former ]; then    # the first free GPU (mkdir: an atomic lock), one job per card
    M=_former; X="$X --pr_baseline_model former"
    while [ "$G" = none ]; do
      for g in $GPUS; do mkdir logs/.rph_gpu$g 2>/dev/null && { G=$g; break; }; done
      [ "$G" = none ] && sleep 30
    done
  fi
  local ST=${SPLIT_TAG:+-$SPLIT_TAG}
  local L=logs/rph_${s}${ST}${M}_$T$V.log
  echo "[heads] start $s$M $H (gpu $G, $(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$G" --prim_rules -- $B --pr_tag "rph_${s}${ST}${M}_$T" $X > "$L" 2>&1 \
    && echo "[heads] done  $s$M $H ($(date '+%F %T'))" || echo "[heads] FAILED $s$M $H ($L)"
  [ "$G" != none ] && rmdir logs/.rph_gpu$G
  return 0
}
export -f job; export W STATES ENVMAP MODEL GPUS SPLIT SPLIT_TAG VIZ VIZ_TP QUICK COV CTX WORKERS FAITH FAITH_N

JOBS=()
for s in $SETS; do for H in $HEADS; do     # setting-major: the first setting finishes first on every head
  case " $SKIP " in *" $s:$H "*) continue ;; esac
  JOBS+=("$s $H")
done; done
echo "[heads] ${#JOBS[@]} runs, $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[heads] all done ($(date '+%F %T'))"
