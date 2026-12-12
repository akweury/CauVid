#!/bin/bash
# Move an experiment's atoms between the DGX machines through the shared disk (2026-12-04). The atom files live on
# the local disk of the machine that built them (`step_dataset.local_atoms_folder`: <exp>/step_dataset_output/atoms
# on /storage-01 is a symlink into $CAUVID_LOCAL_CACHE, default ~/cauvid_local_cache, the same path on every
# machine); everything else (prepared data, rule_lab, AtomFormer, sync) is on /storage-01 already.
#   push: on the machine with the atoms, copy them to /storage-01/ml-jsha/CauVid_output/atoms_share/<exp>/
#   pull: on another machine, copy them from there to the symlink's target, so the symlink resolves there too
#   clean: remove the shared copy
# rsync: only new or changed files; a second push / pull is quick.
#   gallus:  bash scripts/atoms_share.sh push sumo_ped_l0s sumo_ped_l1
#   felis:   bash scripts/atoms_share.sh pull sumo_ped_l0s sumo_ped_l1
MODE=$1; shift
source "$(dirname "$0")/storage_env.sh"            # (2026-12-12) /storage-01 or /storage-02 (storage_mirror.sh)
OUT_ROOT=${OUT_ROOT:-$CAUVID_STORAGE/CauVid_output/roadpp}
SHARE=${SHARE:-$CAUVID_STORAGE/CauVid_output/atoms_share}
CACHE=${CAUVID_LOCAL_CACHE-$HOME/cauvid_local_cache}
PROGRESS=$(rsync --help 2>&1 | grep -q -- "--info" && echo "--info=progress2")
[ -z "$MODE" ] || [ $# -eq 0 ] && { echo "usage: $0 push|pull|clean <exp> [<exp> ...]"; exit 1; }

readable() {    # readable <dir>: the files every step reads first
  [ -f "$1/split.json" ] && [ -f "$1/unique_atoms.json" ]
}

rc=0
for exp in "$@"; do
  link=$OUT_ROOT/$exp/step_dataset_output/atoms
  case $MODE in
  push)
    if [ -L "$link" ]; then
      target=$(readlink "$link")
      if ! readable "$target"; then
        echo "[share] $exp: the atoms are not on this machine ($link -> $target)"; rc=1; continue
      fi
    elif readable "$link"; then
      echo "[share] $exp: the atoms are on /storage-01 already ($link), every machine reads them"; continue
    else
      echo "[share] $exp: no atoms ($link)"; rc=1; continue
    fi
    mkdir -p "$SHARE/$exp/atoms"
    echo "[share] $exp: $target -> $SHARE/$exp/atoms ($(du -sh "$target" | cut -f1))"
    rsync -a --exclude '*.tmp' $PROGRESS "$target/" "$SHARE/$exp/atoms/" || { rc=1; continue; }
    echo "$target" > "$SHARE/$exp/target.txt"
    echo "[share] $exp: pushed $(ls "$SHARE/$exp/atoms" | wc -l) files"
    ;;
  pull)
    if ! readable "$SHARE/$exp/atoms"; then
      echo "[share] $exp: nothing shared ($SHARE/$exp/atoms); push it on the machine with the atoms first"; rc=1; continue
    fi
    if [ -L "$link" ]; then
      target=$(readlink "$link")
    else
      target=$(cat "$SHARE/$exp/target.txt")
      echo "[share] $exp: no symlink $link; making it -> $target"
      [ -e "$link" ] && { echo "[share] $exp: $link exists and is not a symlink, left as it is"; rc=1; continue; }
      mkdir -p "$(dirname "$link")"
      ln -s "$target" "$link"
    fi
    case $target in "$CACHE"/*) ;; *) echo "[share] $exp: note, $target is not under $CACHE";; esac
    mkdir -p "$target"
    echo "[share] $exp: $SHARE/$exp/atoms -> $target"
    rsync -a $PROGRESS "$SHARE/$exp/atoms/" "$target/" || { rc=1; continue; }
    if readable "$link"; then
      echo "[share] $exp: ok, $link readable ($(ls "$target" | wc -l) files)"
    else
      echo "[share] $exp: $link still not readable"; rc=1
    fi
    ;;
  clean)
    rm -rf "${SHARE:?}/$exp" && echo "[share] $exp: removed $SHARE/$exp"
    ;;
  *)
    echo "usage: $0 push|pull|clean <exp> [<exp> ...]"; exit 1
    ;;
  esac
done
exit $rc
