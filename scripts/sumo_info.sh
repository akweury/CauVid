#!/usr/bin/env bash
# (2026-12-22) SUMO information ablation: which information does a forecast need? (notes_positioning sec. 20-21;
# the ROAD++ counterpart: rpp_heads.sh f3hpssofcnl / 3hpssofcnl / d3hpssofcnl.)
# Per head x horizon x information configuration one prim_rules run (rules + GBM on the same atoms), on a SUMO dataset
# whose agents' labels, map and ego speed are known exactly. The base configuration P mirrors ROAD++'s perception-only
# inputs (boxes, tracks, classes, ground-plane depth, the ego's odometry; no label, no map); the others give label
# families / map knowledge back:
#   P    perception only (--pr_no_labels, --pr_bk False --pr_abk False, --pr_ego_speed odom)
#   A    P + every annotation family of ROAD++ (actions, locations, indicators, traffic-light colours of the agents)
#   AM   A + map / right of way / navigation (bk: of the ego, abk: of the target agent; ROAD++: only via a Waymo map join)
#   PI   P + indicators (IncatLft / IncatRht / HazLit)     PT  P + light colours (Red / Green)
#   PL   P + locations                                     PA  P + actions
#   PM   P + map (bk / abk)
#   AM-a / AM-l / AM-i / AM-t   AM without actions / locations / indicators / light colours (necessity)
#   O    ORACLE ceiling (2026-12-22): AM + the target vehicle's route turn (--pr_intent, from its future roads) + the
#        ego's world quantities (--pr_truth: speeds, gaps, TTCs, light distances, its route): how predictable the head
#        is in this world at all, given (nearly) its full state; low O = the future is not in the state (randomness)
# Horizons (onset o): d detect [o, o+2 s) (--pr_label_delay 20: the target's own action labels dropped), a anticipate
#   [o-2 s, o), f1 [o-3 s, o-1 s) (2026-12-22), f forecast [o-4 s, o-2 s), f6 far [o-6 s, o-4 s) (agent heads: --pr_max_early 70, an alarm may start
#   7 s before the onset).
# Caveats: injected rules (R1 pedestrian starts crossing -> brake, R3 lead brake -> brake) are defined on labels, so
#   for the Brake heads "labels are needed" is partly by construction (read the native heads first: Stop, MovAway,
#   MovTow, TurRht, TurLft, AV-Stop, AV-Mov); SUMO's P has no agent yaw (ROAD++'s P has it from the lidar boxes).
# Logs logs/si_<cfg>_<hz>_<head>.log, tag si_<cfg>_<hz>_<head>; table: scripts/sumo_info_table.py (local, after sync).
#   screen -dmS sumo_info bash -c "PAR=8 bash scripts/sumo_info.sh 2>&1 | tee logs/sumo_info.log; exec bash"
set -u
cd "$(dirname "$0")/.."
EXP=${EXP:-sumo_ped_l2}; PAR=${PAR:-8}; WORKERS=${WORKERS:-12}; QUICK=${QUICK:-}
CFGS=${CFGS:-"P A AM"}; HZS=${HZS:-"d a f"}
HEADS=${HEADS:-"AV-Stop AV-Mov Car:Stop Car:MovAway Car:MovTow Car:TurRht Car:TurLft Car:Brake"}
mkdir -p logs

ACT="Brake,Stop,Mov,MovAway,MovTow,MovLft,MovRht,TurLft,TurRht,Wait2X,Xing,XingFmLft,XingFmRht"
LOC="IncomLane,OutgoLane,VehLane,Jun,LftPav,RhtPav,xing"
IND="IncatLft,IncatRht,HazLit"
TL="Red,Green"
NOMAP="--pr_bk False --pr_abk False"; MAP="--pr_bk True --pr_abk True"

job() {   # job <cfg> <hz> <head>
  local c=$1 z=$2 H=$3 T=${3/:/_}
  local B="--exp $EXP --machine dgx-jing --pr_workers $WORKERS --pr_head $H --pr_timing True --pr_scorecard False \
--pr_r_mode precise --pr_hp_select 0.9,0.85,0.8,0.75 --pr_r_pool True --pr_hp_max 20 --pr_hp_min_new 1 \
--pr_rule_list True --pr_two_sided True --pr_list_max 0 --pr_list_min_prec 0.05 --pr_list_videos 1 --pr_calib_frac 0.5 \
--pr_list_score noisyor --pr_list_tau_log True --pr_no_labels True --pr_ego_speed odom"
  local K="" M="$NOMAP"
  case $c in
    P)    ;;
    A)    K="$ACT,$LOC,$IND,$TL" ;;
    AM)   K="$ACT,$LOC,$IND,$TL"; M="$MAP" ;;
    PI)   K="$IND" ;;
    PT)   K="$TL" ;;
    PL)   K="$LOC" ;;
    PA)   K="$ACT" ;;
    PM)   M="$MAP" ;;
    AM-a) K="$LOC,$IND,$TL"; M="$MAP" ;;
    AM-l) K="$ACT,$IND,$TL"; M="$MAP" ;;
    AM-i) K="$ACT,$LOC,$TL"; M="$MAP" ;;
    AM-t) K="$ACT,$LOC,$IND"; M="$MAP" ;;
    O)    K="$ACT,$LOC,$IND,$TL"; M="$MAP --pr_truth True"; [[ $H == *:* ]] && M="$M --pr_intent True" ;;
    *) echo "[si] unknown configuration $c"; return 1 ;;
  esac
  local Z
  case $z in
    d)  Z="--pr_label_delay 20" ;;
    a)  Z="" ;;
    f1) Z="--pr_event_lead 30 --pr_min_lead 10" ;;
    f)  Z="--pr_event_lead 40 --pr_min_lead 20" ;;
    f6) Z="--pr_event_lead 60 --pr_min_lead 40"; [[ $H == *:* ]] && Z="$Z --pr_max_early 70" ;;
    *) echo "[si] unknown horizon $z"; return 1 ;;
  esac
  local X="$B $M $Z"
  [ -n "$K" ] && X="$X --pr_keep_labels $K"
  local tg=si_${c/-/}_${z}
  [ -n "$QUICK" ] && { X="$X --pr_baseline False --pr_sel_diag False"; tg=${tg}q; }
  local L=logs/${tg}_$T.log
  echo "[si] start $c $z $H ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu none --prim_rules -- $X --pr_tag "${tg}_$T" > "$L" 2>&1 \
    && echo "[si] done  $c $z $H ($(date '+%F %T'))" || echo "[si] FAILED $c $z $H ($L)"
  return 0
}
export -f job; export EXP WORKERS QUICK ACT LOC IND TL NOMAP MAP

JOBS=()
for z in $HZS; do for c in $CFGS; do for H in $HEADS; do JOBS+=("$c $z $H"); done; done; done   # horizon-major
echo "[si] $EXP: ${#JOBS[@]} runs ($CFGS x $HZS x $(echo $HEADS | wc -w) heads), $PAR parallel ($(date '+%F %T'))"
printf '%s\n' "${JOBS[@]}" | xargs -P "$PAR" -L 1 bash -c 'job "$@"' _
echo "[si] all done ($(date '+%F %T'))"
