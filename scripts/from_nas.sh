#!/bin/bash
# Copy a level from the shared NAS into this machine's /storage-01 (gallus; counterpart of scripts/to_nas.sh):
#   NAS=/path/to/nas/folder bash scripts/from_nas.sh sumo_ped_l2
# Then check: the atoms' split.json and the dataset's meta/maps.json exist; run the L2 steps here.
set -e
EXP=${1:?exp name, e.g. sumo_ped_l2}
NAS=${NAS:?set NAS to the shared folder}
SRC=$NAS/cauvid_transfer
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$EXP
OUT=/storage-01/ml-jsha/CauVid_output/roadpp/$EXP
mkdir -p "$OUT"
if [ -d "$SRC/data/$EXP" ]; then mkdir -p "$DATA"; rsync -a --info=progress2 "$SRC/data/$EXP/" "$DATA/"; fi
rsync -a --info=progress2 "$SRC/output/$EXP/" "$OUT/"
[ -d "$SRC/output/_search_cache" ] && mkdir -p "$(dirname "$OUT")/_search_cache" && \
  rsync -a "$SRC/output/_search_cache/" "$(dirname "$OUT")/_search_cache/"
if [ -d "$SRC/concept_truth_cache" ]; then
  for v in "$SRC"/concept_truth_cache/*; do
    [ -e "$v/$EXP" ] && mkdir -p "/storage-01/ml-jsha/CauVid_output/roadpp/concept_truth_cache/$(basename "$v")" && \
      rsync -a "$v/$EXP" "/storage-01/ml-jsha/CauVid_output/roadpp/concept_truth_cache/$(basename "$v")/"
  done
fi
for f in "$OUT/step_dataset_output/atoms/split.json" "$DATA/meta/maps.json" "$DATA/meta/world"; do
  [ -e "$f" ] && echo "[nas] ok: $f" || echo "[nas] MISSING: $f"
done
echo "[nas] done ($(du -sh "$DATA" 2>/dev/null | cut -f1) data, $(du -sh "$OUT" | cut -f1) output)"
