#!/usr/bin/env bash
# Pull the result folder <output_dir>/sync/ of a roadpp experiment from the server (rsync: only new or changed files).
# Every diagnostic run (hand_rules, arm_former, jun_visible, jun_keyframes) writes its report there, one folder per run;
# models and data stay outside (`config.sync_dir`).
#
#   ./sync_results.sh                         # once: sumo_maps_v8 from the default host
#   ./sync_results.sh -w 60                   # keep pulling every 60 s (Ctrl-C to stop)
#   ./sync_results.sh -e sumo_maps_v8 -h 130.83.185.153
#
set -euo pipefail

HOST="130.83.185.147"                                   # an ssh host of ~/.ssh/config (user ml-jsha)
EXP="sumo_maps_v8"
WATCH=0
while getopts "h:e:w:" opt; do
  case $opt in
    h) HOST="$OPTARG" ;;
    e) EXP="$OPTARG" ;;
    w) WATCH="$OPTARG" ;;
    *) echo "usage: $0 [-h host] [-e exp] [-w seconds]"; exit 1 ;;
  esac
done

REMOTE="/storage-01/ml-jsha/CauVid_output/roadpp/${EXP}/sync/"
LOCAL="$(cd "$(dirname "$0")" && pwd)/src/exp_roadpp/output/roadpp/${EXP}/sync/"
mkdir -p "$LOCAL"

pull() {
  rsync -az "${HOST}:${REMOTE}" "$LOCAL"
  echo "[sync] $(date '+%H:%M:%S') ${HOST}:${REMOTE} -> ${LOCAL}"
}

if [[ "$WATCH" -gt 0 ]]; then
  while true; do pull || echo "[sync] failed, retrying"; sleep "$WATCH"; done
else
  pull
fi
