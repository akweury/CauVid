#!/bin/bash
# Time to the junction as a concept (2026-12-04 evening). brake_random v2b: no random brake in L0s / L1; the "open road"
# brakes are SUMO's junction slow-down 30-60 m before the stop line, and the speed adds to the distance (a time, not
# a distance). New SUMO-truth concepts junction_reach_lt_2/4/6 s (world_preds w2: distance to the junction / speed)
# for box_invent's concept teacher; from the boxes it can be read as the looming of the junction's landmarks (tau).
# Also brake_causes with approach <= 60 m and "car following" (default since today), so every cause table is
# re-categorised.
#   1. brake_causes again (CPU, both datasets in parallel)
#   2. box_invent --bi_depth geo,size with the new concepts -> box_preds/predicates_<ds>z_geosize_jr.json
#      (prints which junction_reach predicates are kept and their F1)
#   3. the bp_onset representation (unified + box predicates + their onsets) with these predicates, tag <ds>ur:
#      prepare, rules || AtomFormer, sparse, why_eval injected || butfor
#   4. unexplained_causes.py (column "+junction reach") and one summary
# felis (both atoms there), L0s on GPUs A/B, L1 on C/D:
#   screen -dmS jreach bash -c "bash scripts/junction_reach.sh 2 3 4 5; exec bash"
# Rerun one dataset after a failure (prepared data cached): ONLY=l1 RESUME=1 bash scripts/junction_reach.sh x x 4 5
# Logs: logs/jr_<ds>_<step>.log; summary: sumo_ped_l1/sync/<time>_junction_reach/summary.md (sync_results.sh -e sumo_ped_l1).
GA=${1:-0}; GB=${2:-1}; GC=${3:-2}; GD=${4:-3}
RESUME=${RESUME:-}  # 1: skip brake_causes and prepare (cached)
ONLY=${ONLY:-}      # l0s / l1: that dataset only
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
# L1 rules: AV-Brake only (2026-12-04: with the box predicate onsets the exhaustive miner kept 967k rules over the three
# heads and step 7 was killed; every analysis here reads AV-Brake only). Override: RULE_HEADS_L1=$HEADS
RULE_HEADS_L1=${RULE_HEADS_L1:-av:AV-Brake}
DUR="--durations True --duration_labels Brake,Stop,MovAway,Xing,XingFmLft,XingFmRht,Wait2X,Red,Amber"
BASE="--machine dgx-jing --shape_phases True --num_epochs 100"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[jr] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/jr_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[jr] $step FAILED (exit $rc), see logs/jr_${step}.log"
  return $rc
}

one() {     # one <ds label> <exp> <base run> <gpu A> <gpu B>
  local ds=$1 exp=$2 brun=$3 g1=$4 g2=$5 tag=${1}ur
  local root=$OUT_ROOT/$exp atoms=$OUT_ROOT/$exp/step_dataset_output/atoms
  [ -f "$atoms/split.json" ] && [ -f "$atoms/unique_atoms.json" ] \
    || { echo "[jr] $ds: the atoms of $exp are not readable here ($atoms); atoms_share.sh pull first"; return 1; }
  [ -z "$RESUME" ] && run "${ds}_causes" none --brake_causes -- --exp $exp --machine dgx-jing &
  local pred=$root/box_preds/predicates_${ds}z_geosize_jr.json
  mkdir -p "$root/box_preds"
  if [ ! -f "$pred" ]; then
    run "${ds}_invent" "$g1" --box_invent -- --exp $exp $BASE --run_id $brun --lab_former factor --bi_heads $HEADS \
        --bi_videos 300 --bi_ped_concepts True --bi_depth geo,size || return 1
    local d
    d=$(grep -o "/storage-01/[^ ]*_box_invent[^ /]*" "logs/jr_${ds}_invent.log" | tail -1)
    [ -f "$d/predicates.json" ] || { echo "[jr] $ds: no predicates.json in '$d'"; return 1; }
    cp "$d/predicates.json" "$pred"
  fi
  python3 - "$pred" <<'PY'
import json, sys
for p in json.load(open(sys.argv[1]))["predicates"]:
    if "junction" in p.get("concept", "") and p.get("row_type") == "ego":
        print(f"[jr]   {p['concept']}: test F1 {p.get('test_f1', float('nan')):.2f}, gain {p.get('gain', 0):.2f}"
              f"{'' if p.get('gain', 0) >= 0.1 else ' (dropped: gain < 0.1)'}; "
              + f" {p.get('op')} ".join(f"{q['quantity']} {q['side']} {q['cut']:.3g}" for q in p["parts"]))
PY
  local rheads=$HEADS; [ "$ds" = l1 ] && rheads=$RULE_HEADS_L1
  local c="--exp $exp $BASE --run_id 20261204-${tag}_lab --roles ahead,xing_ped $DUR --box_preds $pred --box_pred_onsets True"
  if [ -z "$RESUME" ]; then
    run "${ds}_prepare" "$g1" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
  fi
  run "${ds}_rules" "$g1" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads "$rheads" --lab_tag "$tag" &
  run "${ds}_former" "$g2" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
  wait
  run "${ds}_sparse" "$g1" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_$tag" || return 1
  local why="--lab_former factor --we_dataset ${exp}_why --we_source $exp --we_rules *_$tag"
  run "${ds}_why_injected" "$g1" --why_eval -- $c $why --we_truth injected &
  run "${ds}_why_butfor" "$g2" --why_eval -- $c $why --we_truth butfor &
  wait
}

echo "[jr] start ($(date '+%F %T'))"
[ -z "$ONLY" ] || [ "$ONLY" = l0s ] && one l0s sumo_ped_l0s 20261204-pedl0s_lab "$GA" "$GB" &
[ -z "$ONLY" ] || [ "$ONLY" = l1 ] && one l1 sumo_ped_l1 20261204-pedl1_lab "$GC" "$GD" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_junction_reach
mkdir -p "$OUT"
python3 scripts/unexplained_causes.py > logs/jr_unexplained.log 2>&1
U=$(grep -o "/storage-01/[^ ]*_unexplained_causes/summary.md" logs/jr_unexplained.log | tail -1)
python3 - "$OUT_ROOT" "$U" <<'PY' | tee "$OUT/summary.md"
import glob, json, os, re, sys
root, unexplained = sys.argv[1], sys.argv[2]
f3 = lambda x: "-" if x is None else f"{x:.3f}"
def newest(lab, pattern):
    fs = sorted(glob.glob(os.path.join(lab, pattern)), key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(lab, tag):
    f = newest(lab, f"rule_lab_*_{tag}.json")
    if not f:
        return {}
    d = json.load(open(f))
    return {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def log(name):
    try:
        return open(f"logs/{name}.log").read()
    except OSError:
        return ""
def table(text, start):
    i = text.find(start)
    out = []
    if i >= 0:
        for l in text[i:].splitlines():
            if not l.startswith("|"):
                break
            out.append(l)
    return out
md = ["# Time to the junction (junction_reach) + approach <= 60 m / car following causes (L0s, L1)", ""]
for ds, exp in (("l0s", "sumo_ped_l0s"), ("l1", "sumo_ped_l1")):
    lab = os.path.join(root, exp, "rule_lab")
    r0, r1 = rules(lab, f"{ds}uo"), rules(lab, f"{ds}ur")
    md += [f"## {exp}", "", "Kept junction predicates (box_invent, geo/size):", ""]
    try:
        pred = json.load(open(os.path.join(root, exp, "box_preds", f"predicates_{ds}z_geosize_jr.json")))
        for p in pred["predicates"]:
            if "junction" in p.get("concept", "") and p.get("row_type") == "ego":
                md.append(f"- {p['concept']}: test F1 {p.get('test_f1', float('nan')):.2f}, gain {p.get('gain', 0):.2f}"
                          + ("" if p.get("gain", 0) >= 0.1 else " (dropped)") + "; "
                          + f" {p.get('op')} ".join(f"{q['quantity']} {q['side']} {q['cut']:.3g}" for q in p["parts"]))
    except (OSError, KeyError, ValueError) as e:
        md.append(f"no predicates file ({e})")
    md += ["", "| head (test AP rules) | +bp onsets (uo) | +junction reach (ur) |", "|---|---|---|"]
    for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
        md.append(f"| {h} | {f3(r0.get(h))} | {f3(r1.get(h))} |")
    line = re.findall(r"^\[Sparse\] av:AV-Brake:.*$", log(f"jr_{ds}_sparse"), re.M)
    md += ["", f"Sparse AV-Brake, +junction reach: {line[-1][len('[Sparse] '):] if line else 'missing'}"]
    for t in ("injected", "butfor"):
        text = log(f"jr_{ds}_why_{t}")
        md += ["", f"### why_eval {t} (+junction reach)", ""] + table(text, "| method | top-1") + [""] \
              + table(text, "| method | lead")
    md.append("")
md += ["", "# Unexplained AV-Brake onsets by cause (re-categorised: approach <= 60 m, car following)", ""]
if unexplained and os.path.exists(unexplained):
    text = open(unexplained).read()
    md.append(text[text.find("\n") + 1:])
else:
    md.append("unexplained_causes failed: logs/jr_unexplained.log")
print("\n".join(md))
PY
echo "[jr] all done ($(date '+%F %T')); summary: $OUT/summary.md"
