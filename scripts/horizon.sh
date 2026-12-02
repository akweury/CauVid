#!/bin/bash
# How far ahead can each model predict? (2026-12-02, the user: ego left turns, rules vs AtomFormer at 1, 3 and 5 s.)
# Target "the head switches on within W s" for W = 1, 3, 5 (--clause_slots W: the rules are mined and fit for that
# window; the AtomFormer, trained once with windows 1..10 s, is read at its W s window: no retraining). sumo_maps_v8,
# test split, heads av:AV-TurLft and av:AV-TurRht. One GPU per window, in parallel.
# Logs: logs/hz_<W>_<rules|former>.log; summary: <output>/sumo_maps_v8/sync/<time>_horizon/summary.md.
# Run from the repo root:  screen -dmS horizon bash scripts/horizon.sh [GPU_1s] [GPU_3s] [GPU_5s]
GPUS=(${1:-2} ${2:-3} ${3:-4})
WINDOWS=(1 3 5)
HEADS=av:AV-TurLft,av:AV-TurRht
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --run_id 20261125-v8_lab --num_epochs 100"
LAB=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/rule_lab
mkdir -p logs

one() {     # one <W> <gpu>
  local W=$1 G=$2
  echo "[hz] ${W}s: rules ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$G" --rule_lab -- $COMMON --clause_slots $W --lab_mlp False --lab_fast True \
    --lab_variants relaxed+exh_nn --lab_check True --lab_heads $HEADS --lab_tag hz$W > logs/hz_${W}_rules.log 2>&1 \
    || echo "[hz] ${W}s: rules FAILED, see logs/hz_${W}_rules.log"
  echo "[hz] ${W}s: former ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$G" --rule_lab -- $COMMON --clause_slots $W --lab_mlp_only True --lab_former factor \
    --lab_heads $HEADS --lab_tag hz$W > logs/hz_${W}_former.log 2>&1 \
    || echo "[hz] ${W}s: former FAILED, see logs/hz_${W}_former.log"
}

echo "[hz] start ($(date '+%F %T'))"
for i in 0 1 2; do one ${WINDOWS[$i]} ${GPUS[$i]} & done
wait

OUT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/sync/$(date '+%Y%m%d-%H%M%S')_horizon
mkdir -p "$OUT"
python3 - "$LAB" "$OUT" <<'EOF'
import glob, json, os, sys
lab, out = sys.argv[1], sys.argv[2]
newest = lambda p: max(glob.glob(os.path.join(lab, p)), key=os.path.getmtime, default=None)
rows, md = {}, ["# How far ahead: rules vs AtomFormer (sumo_maps_v8, test split), AP of \"the head switches on within W s\"", ""]
for W in (1, 3, 5):
    fr, ff = newest(f"rule_lab_*_hz{W}.json"), newest(f"mlp_only_*_hz{W}.json")
    r = json.load(open(fr)) if fr else None
    f = json.load(open(ff)) if ff else None
    for h in ("av:AV-TurLft", "av:AV-TurRht"):
        rp = (r["per_head"].get(h) or {}).get(r["best"]) if r else None
        fp = (f["per_head"].get(h) or {}).get("mlp") if f else None
        on = ((r or {}).get("per_head", {}).get(h) or {}).get("onsets")
        win = r.get("mlp_window") if r else None
        rows[(h, W)] = (rp, fp, on, win)
fmt = lambda v: "-" if v is None else f"{v:.3f}"
md += ["| head | window | rules | AtomFormer | gap (former - rules) | eval onsets |", "|---|---|---|---|---|---|"]
for (h, W), (rp, fp, on, win) in sorted(rows.items()):
    md.append(f"| {h} | {W} s (former window {win} frames) | {fmt(rp)} | {fmt(fp)} | "
              f"{fmt(fp - rp) if rp is not None and fp is not None else '-'} | {on or '-'} |")
open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
EOF
echo "[hz] all done ($(date '+%F %T')); summary: $OUT/summary.md"
