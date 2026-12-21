#!/bin/bash
# (2026-12-14) Queue int_chain runs of one run type (default fplain, the Transformer without the intervention
# information) on one GPU, one dataset after the other (several former jobs at once on one GPU ran out of memory).
#   GPU=4 bash scripts/fplain_queue.sh v100 g80 tl90 e100
# Tags: v<R> (V1 truck), g<R> (V1g close lead), tl<R> (V2 red light), e<R> (E1 yield), pw<R> (B1b crossing).
GPU=${GPU:?set GPU}; RUN=${RUN:-fplain}   # (2026-12-21) RUN may list several run types: RUN="frozen gbb"
for tag in "$@"; do
  R=${tag//[a-z]/}
  case $tag in
    v*)  E=(PREFIX=sumo_confv_  CFG=confv  CAUSE=vehc   DIST=vehd CLASS=veh "NOISE_ARG=--pr_obj_drop vehc:") ;;
    g*)  E=(PREFIX=sumo_confg_  CFG=confg  CAUSE=vehc   DIST=vehd CLASS=veh "NOISE_ARG=--pr_obj_drop vehc:") ;;
    tl*) E=(PREFIX=sumo_conftl_ CFG=conftl CAUSE=__tl__ DIST=vehd CLASS=veh "NOISE_ARG=--pr_tl_noise ") ;;
    e*)  E=(PREFIX=sumo_conf2_  CFG=conf   CAUSE=none   DIST=ped  CLASS=ped "NOISE_ARG=--pr_bk_noise ") ;;
    pw*) E=(PREFIX=sumo_confpw_ CFG=confpw CAUSE=pedc   DIST=pedd CLASS=ped "NOISE_ARG=--pr_obj_drop pedc:") ;;
    *) echo "unknown tag $tag"; continue ;;
  esac
  echo "[queue gpu $GPU] $tag $RUN ($(date '+%F %T'))"
  env "${E[@]}" R=$R TAG0=$tag "RUNS=$RUN" FG=1 FBAN_GPU=$GPU FBAN_PAR=${FBAN_PAR:-2} bash scripts/int_chain.sh
done
echo "[queue gpu $GPU] all done ($(date '+%F %T'))"
