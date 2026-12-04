#!/bin/bash
# Onset atoms + box distance predicates (geo + size Z, `box_depth`; tier A: boxes and a rough camera only, the same on
# ROAD++) on L0s and L1 (2026-12-04). The onset rules explain R1 / R3; what stays unexplained is distance-bound:
# approaching the junction, red light, SUMO's own yielding to pedestrians in the path, car following
# (`scripts/unexplained_causes.py`). Does adding the distance predicates (ped_path, lead_gap, to_junction ...) explain
# them, with few precise rules, while the open-road (random dawdling) onsets stay unexplained?
#   per dataset (L0s on GPUs A/B, L1 on C/D, in parallel):
#     predicates: L0s reuses the l0_depth geo+size predicates; L1: box_invent --bi_depth geo,size first
#     prepare, rules (tag <ds>dz) || AtomFormer, sparse AV-Brake rules; the onset sparse run again (rule x cause lists)
#   then unexplained_causes.py (base / onset / unified / onset+geosize, rule x cause matrices) and the AP table
# a machine with the atoms of sumo_ped_l0s and sumo_ped_l1 (felis after atoms_share.sh pull, or gallus):
#   screen -dmS onsetgeo bash -c "bash scripts/onset_geo.sh 0 1 2 3; exec bash"
# Resume after the L1 rules OOM (fixed 2026-12-04, `rule_lab._fit_logit_big`): L1 rules + sparse only, then the summary:
#   screen -dmS onsetgeo bash -c "RESUME=l1 bash scripts/onset_geo.sh 0 1 2 3; exec bash"
# Logs: logs/og_<ds>_<step>.log; summary: sumo_ped_l1/sync/<time>_onset_geo/summary.md (sync_results.sh -e sumo_ped_l1).
GA=${1:-0}; GB=${2:-1}; GC=${3:-2}; GD=${4:-3}
RESUME=${RESUME:-}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
DUR="--durations True --duration_labels Brake,Stop,MovAway,Xing,XingFmLft,XingFmRht,Wait2X,Red,Amber"
BASE="--machine dgx-jing --shape_phases True --num_epochs 100"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[og] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/og_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[og] $step FAILED (exit $rc), see logs/og_${step}.log"
  return $rc
}

one() {     # one <ds label> <exp> <base run> <gpu rules> <gpu former>
  local ds=$1 exp=$2 brun=$3 g1=$4 g2=$5
  local root=$OUT_ROOT/$exp atoms=$OUT_ROOT/$exp/step_dataset_output/atoms
  [ -f "$atoms/split.json" ] && [ -f "$atoms/unique_atoms.json" ] \
    || { echo "[og] $ds: the atoms of $exp are not readable here ($atoms); atoms_share.sh pull first"; return 1; }
  mkdir -p "$root/box_preds"
  local pred=$root/box_preds/predicates_${ds}z_geosize.json
  [ "$ds" = "l0s" ] && [ -f "$root/box_preds/predicates_l0z_geosize.json" ] && pred=$root/box_preds/predicates_l0z_geosize.json
  if [ -f "$pred" ]; then
    echo "[og] $ds: predicates $pred"
  else
    run "${ds}_invent" "$g1" --box_invent -- --exp $exp $BASE --run_id $brun --lab_former factor --bi_heads $HEADS \
        --bi_videos 300 --bi_ped_concepts True --bi_depth geo,size || return 1
    local d
    d=$(grep -o "/storage-01/[^ ]*_box_invent[^ /]*" "logs/og_${ds}_invent.log" | tail -1)
    [ -f "$d/predicates.json" ] || { echo "[og] $ds: no predicates.json in '$d'"; return 1; }
    cp "$d/predicates.json" "$pred"
    echo "[og] $ds: predicates from $d"
  fi
  local c="--exp $exp $BASE --run_id 20261204-${ds}dz_lab $DUR --box_preds $pred"
  if [ "$RESUME" = "$ds" ]; then
    run "${ds}_rules" "$g1" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn \
        --lab_check True --lab_heads $HEADS --lab_tag "${ds}dz" || return 1
    run "${ds}_sparse" "$g1" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake \
        --sp_definitional exclude --sp_rules "*_${ds}dz"
    return
  fi
  run "${ds}_prepare" "$g1" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
  grep -E "\[Box preds\]|\[Durations\]" "logs/og_${ds}_prepare.log" | head -3
  run "${ds}_rules" "$g1" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads $HEADS --lab_tag "${ds}dz" &
  run "${ds}_former" "$g2" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
  run "${ds}_sparse_onset" "$g2" --sparse_rules -- --exp $exp $BASE --run_id 20261204-${ds}dur_lab $DUR \
      --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude --sp_rules "*_${ds}dur" &
  wait
  run "${ds}_sparse" "$g1" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_${ds}dz"
}

echo "[og] start ($(date '+%F %T'))"
[ -z "$RESUME" ] || [ "$RESUME" = l0s ] && one l0s sumo_ped_l0s 20261204-pedl0s_lab "$GA" "$GB" &
[ -z "$RESUME" ] || [ "$RESUME" = l1 ] && one l1 sumo_ped_l1 20261204-pedl1_lab "$GC" "$GD" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_onset_geo
mkdir -p "$OUT"
python3 - "$OUT_ROOT" <<'EOF' > "$OUT/ap.md"
import glob, json, os, sys
root = sys.argv[1]
f3 = lambda x: "-" if x is None else f"{x:.3f}"
def newest(lab, pattern, keep=lambda f: True):
    fs = sorted([f for f in glob.glob(os.path.join(lab, pattern)) if keep(f)], key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(lab, tag):
    f = newest(lab, f"rule_lab_*_{tag}.json")
    if not f:
        return {}
    d = json.load(open(f))
    return {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def former(lab, keep):
    f = newest(lab, "mlp_only_atom_former_factor_*_test.json", keep)
    return {h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()} if f else {}
md = ["# AP (test): onset atoms vs onset atoms + geo/size distance predicates", ""]
for ds, exp in (("l0s", "sumo_ped_l0s"), ("l1", "sumo_ped_l1")):
    lab = os.path.join(root, exp, "rule_lab")
    onset = lambda f: "_dur_v1" in f and "_bpb" not in f and "xing_ped" not in f
    dz = lambda f: "_dur_v1" in f and "_bpb" in f and "xing_ped" not in f
    r0, r1, m0, m1 = rules(lab, f"{ds}dur"), rules(lab, f"{ds}dz"), former(lab, onset), former(lab, dz)
    md += [f"## {exp}", "", "| head | rules onset | rules onset+geosize | former onset | former onset+geosize |",
           "|---|---|---|---|---|"]
    for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
        md.append(f"| {h} | {f3(r0.get(h))} | {f3(r1.get(h))} | {f3(m0.get(h))} | {f3(m1.get(h))} |")
    try:
        line = [l for l in open(f"logs/og_{ds}_sparse.log") if l.startswith("[Sparse] av:AV-Brake:")]
    except OSError:
        line = []
    md += ["", f"Sparse AV-Brake, onset+geosize: {line[-1][len('[Sparse] '):].strip() if line else 'missing'}", ""]
print("\n".join(md))
EOF
python3 scripts/unexplained_causes.py > "logs/og_unexplained.log" 2>&1
U=$(grep -o "/storage-01/[^ ]*_unexplained_causes/summary.md" logs/og_unexplained.log | tail -1)
{ cat "$OUT/ap.md"; echo; [ -n "$U" ] && cat "$U" || { echo "unexplained_causes failed:"; tail -n 5 logs/og_unexplained.log; }; } \
  | tee "$OUT/summary.md"
echo "[og] all done ($(date '+%F %T')); summary: $OUT/summary.md"
