#!/usr/bin/env bash
# Pull the result folder <output_dir>/sync/ of a roadpp experiment from the server (rsync: only new or changed files).
# Every diagnostic run (hand_rules, arm_former, jun_visible, jun_keyframes) writes its report there, one folder per run;
# models and data stay outside (`config.sync_dir`).
#
#   ./sync_results.sh                         # once: sumo_maps_v8 from the default host
#   ./sync_results.sh -w 60                   # keep pulling every 60 s (Ctrl-C to stop)
#   ./sync_results.sh -e sumo_maps_v8 -h <other host>
#   ./sync_results.sh -e sumo_confg_100 -s /storage-02/ml-jsha     # (2026-12-12) only this storage root
# Default roots: /storage-01/ml-jsha, then /storage-02/ml-jsha when 01 does not answer (rsync --timeout; the results
# are mirrored by scripts/storage_mirror.sh).
#
set -euo pipefail

HOST="ml-jsha@130.83.66.204"                             # user@host (not in ~/.ssh/config)
EXP="sumo_maps_v8"
WATCH=0
ROOTS="/storage-01/ml-jsha /storage-02/ml-jsha"
while getopts "h:e:w:s:" opt; do
  case $opt in
    h) HOST="$OPTARG" ;;
    e) EXP="$OPTARG" ;;
    w) WATCH="$OPTARG" ;;
    s) ROOTS="$OPTARG" ;;
    *) echo "usage: $0 [-h host] [-e exp] [-w seconds] [-s storage root]"; exit 1 ;;
  esac
done

LOCAL="$(cd "$(dirname "$0")" && pwd)/src/exp_roadpp/output/roadpp/${EXP}/sync/"
mkdir -p "$LOCAL"

pull() {
  local root remote
  for root in $ROOTS; do
    remote="${root}/CauVid_output/roadpp/${EXP}/sync/"
    if rsync -az --timeout=60 -e "ssh -o ConnectTimeout=15" "${HOST}:${remote}" "$LOCAL"; then
      echo "[sync] $(date '+%H:%M:%S') ${HOST}:${remote} -> ${LOCAL}"
      return 0
    fi
    echo "[sync] ${root} failed or timed out; next root" >&2
  done
  return 1
}

if [[ "$WATCH" -gt 0 ]]; then
  while true; do pull || echo "[sync] failed, retrying"; sleep "$WATCH"; done
else
  pull
fi
