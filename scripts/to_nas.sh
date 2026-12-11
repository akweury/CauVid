#!/bin/bash
# Copy one SUMO level's data and its important outputs to a shared NAS (2026-12-06; felis cannot run jobs, gallus
# will). Run on the machine that holds them (felis):
#   NAS=/path/to/nas/folder bash scripts/to_nas.sh sumo_ped_l2 [full]
# Copies (rsync, resumable): the dataset (gt, meta: world / maps / results / firings / generation / splits, the SUMO
# nets; not the render videos) and the outputs needed downstream (step_dataset_output: atoms + split; runs: the rule
# nets; rule_lab; baselines; with "full" also data_cache (training data, large but saves a rebuild) and the concept
# truth cache). Not copied: sync/ (already synced to the laptop), render/.
set -e
EXP=${1:?exp name, e.g. sumo_ped_l2}
FULL=${2:-}
NAS=${NAS:?set NAS to the shared folder}
DATA=/storage-01/ml-jsha/CauVid_Data/synthetic/$EXP
OUT=/storage-01/ml-jsha/CauVid_output/roadpp/$EXP
DST=$NAS/cauvid_transfer
mkdir -p "$DST/data" "$DST/output/$EXP"
echo "[nas] sizes:"; du -sh "$DATA" "$OUT" 2>/dev/null || true
# (2026-12-11) an exp may have no dataset of its own (the _flip exps reuse it: only their split / atoms differ) or no
# output yet (the _do datasets): copy what exists
[ -d "$DATA" ] && rsync -a --info=progress2 --exclude render/ "$DATA/" "$DST/data/$EXP/" || echo "[nas] no dataset dir $DATA"
for d in step_dataset_output runs rule_lab baselines; do
  [ -e "$OUT/$d" ] && rsync -a --info=progress2 "$OUT/$d" "$DST/output/$EXP/"
done
if [ "$FULL" = full ]; then
  [ -e "$OUT/data_cache" ] && rsync -a --info=progress2 "$OUT/data_cache" "$DST/output/$EXP/"
  for c in /storage-01/ml-jsha/CauVid_output/roadpp/concept_truth_cache/*/"$EXP"; do
    [ -e "$c" ] && mkdir -p "$DST/concept_truth_cache/$(basename "$(dirname "$c")")" && \
      rsync -a "$c" "$DST/concept_truth_cache/$(basename "$(dirname "$c")")/"
  done
fi
SC=/storage-01/ml-jsha/CauVid_output/roadpp/_search_cache       # (2026-12-11) keyed by the data: safe to share
[ -d "$SC" ] && mkdir -p "$DST/output/_search_cache" && rsync -a "$SC/" "$DST/output/_search_cache/"
echo "[nas] done: $DST ($(du -sh "$DST" | cut -f1))"
