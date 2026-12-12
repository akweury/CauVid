#!/bin/bash
# Keep a second copy of everything on the other storage (2026-12-12: /storage-01 hung on gallus and felis; the user:
# all data and results on /storage-01 and /storage-02). rsync of CauVid_Data/ and CauVid_output/ from one root to the
# other: only new or changed files, --update (a newer file on the target is kept), never deletes. Symlinks are copied
# as symlinks (the atoms links point into each machine's local ~/cauvid_local_cache, not on the storage).
#   bash scripts/storage_mirror.sh once                       01 -> 02, once (the first run copies everything: long)
#   bash scripts/storage_mirror.sh watch 1800                 every 30 min (run it in a screen on ONE machine)
#   bash scripts/storage_mirror.sh once --from /storage-02/ml-jsha --to /storage-01/ml-jsha    back, after an outage
#   DIRS="CauVid_output/roadpp" bash scripts/storage_mirror.sh once         only some folders
#   bash scripts/storage_mirror.sh check                      sizes and free space (no copy)
# Both roots are checked first (timeout 10 s): a hung root is skipped, the script does not hang with it.
source "$(dirname "$0")/storage_env.sh"
MODE=${1:-once}; shift
SECS=1800
[ "$MODE" = watch ] && [[ "${1:-}" =~ ^[0-9]+$ ]] && { SECS=$1; shift; }
FROM=$CAUVID_STORAGE_PRIMARY
TO=$CAUVID_STORAGE_SECONDARY
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=$2; shift 2 ;;
    --to) TO=$2; shift 2 ;;
    *) echo "usage: $0 once|watch [secs]|check [--from root] [--to root]"; exit 1 ;;
  esac
done
DIRS=${DIRS:-"CauVid_Data CauVid_output"}
PROGRESS=$(rsync --help 2>&1 | grep -q -- "--info" && echo "--info=progress2")
log() { echo "[mirror] $* ($(date '+%F %T'))"; }

one() {
  storage_alive "$FROM" || { log "$FROM does not answer: skipped"; return 1; }
  storage_alive "$TO" || { log "$TO does not answer: skipped"; return 1; }
  local rc=0
  for d in $DIRS; do
    [ -d "$FROM/$d" ] || { log "$FROM/$d missing: skipped"; continue; }
    mkdir -p "$TO/$d"
    log "$FROM/$d -> $TO/$d"
    rsync -a --update --timeout=300 $PROGRESS "$FROM/$d/" "$TO/$d/" || { rc=$?; log "rsync $d failed ($rc)"; }
  done
  log "done (rc $rc)"
  return $rc
}

case $MODE in
  once) one ;;
  watch) while true; do one; sleep "$SECS"; done ;;
  check)
    for r in "$FROM" "$TO"; do
      if storage_alive "$r"; then
        df -h "$r" | tail -1
        for d in $DIRS; do [ -d "$r/$d" ] && timeout 600 du -sh "$r/$d"; done
      else
        log "$r does not answer"
      fi
    done ;;
  *) echo "usage: $0 once|watch [secs]|check [--from root] [--to root]"; exit 1 ;;
esac
