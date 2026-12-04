#!/bin/bash
# Onset atoms on L0s and L1 (2026-12-04). The sparse rules split R1 (a pedestrian STARTS to cross in view) and R3 (the
# vehicle ahead STARTS braking) into 3-4 rules each, every one with another context literal standing in for "it just
# began". The duration atoms (`duration.py`, --durations) say exactly that: "Ped:Xing[0-5)" = this pedestrian has been
# crossing for < 0.5 s, "Car:Brake[0-5)" in the role ahead = the vehicle ahead began braking < 0.5 s ago (age bins and
# their unions up to 8 s+). They come from the box labels only (tier A: the same on ROAD++). No ego labels (AV-*):
# they would define the heads. Same data and atoms as the baselines; only the rule-lab inputs change.
#   per dataset (L0s on GPUs A/B, L1 on GPUs C/D, in parallel): prepare, rules (tag <ds>dur) || AtomFormer, sparse
#   AV-Brake rules -> AP and sparse rules vs the baselines (pedl0s, pedl1): do R1 / R3 collapse to 1-2 rules each?
# gallus (the L0s and L1 atoms are both there):
#   screen -dmS onset bash -c "bash scripts/onset_dur.sh 1 3 4 6; exec bash"
# Logs: logs/od_<ds>_<step>.log; summary: sumo_ped_l1/sync/<time>_onset_dur/summary.md (sync_results.sh -e sumo_ped_l1).
GA=${1:-1}; GB=${2:-3}; GC=${3:-4}; GD=${4:-6}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
DUR="--durations True --duration_labels Brake,Stop,MovAway,Xing,XingFmLft,XingFmRht,Wait2X,Red,Amber"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[od] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/od_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[od] $step FAILED (exit $rc), see logs/od_${step}.log"
  return $rc
}

one() {     # one <ds label> <exp> <gpu rules> <gpu former>
  local ds=$1 exp=$2 g1=$3 g2=$4
  local c="--exp $exp --machine dgx-jing --shape_phases True --num_epochs 100 --run_id 20261204-${ds}dur_lab $DUR"
  local atoms=$OUT_ROOT/$exp/step_dataset_output/atoms
  [ -f "$atoms/split.json" ] && [ -f "$atoms/unique_atoms.json" ] \
    || { echo "[od] $ds: the atoms of $exp are not readable on this machine ($atoms)"; return 1; }
  run "${ds}_prepare" "$g1" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
  grep "\[Durations\]" "logs/od_${ds}_prepare.log" | head -2
  run "${ds}_rules" "$g1" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads $HEADS --lab_tag "${ds}dur" &
  run "${ds}_former" "$g2" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
  wait
  run "${ds}_sparse" "$g1" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_${ds}dur"
}

echo "[od] start ($(date '+%F %T'))"
one l0s sumo_ped_l0s "$GA" "$GB" &
one l1 sumo_ped_l1 "$GC" "$GD" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_onset_dur
mkdir -p "$OUT"
python3 - "$OUT_ROOT" "$OUT" <<'EOF' | tee "$OUT/summary.md"
import glob, json, os, re, shutil, sys
root, out = sys.argv[1], sys.argv[2]
DS = [("l0s", "sumo_ped_l0s", "pedl0s", "6 rules, test P 0.704, R 0.481 (R1 split into 4 context rules)"),
      ("l1", "sumo_ped_l1", "pedl1", "11 rules, test P 0.672, R 0.585 (R1 split into 3, R3 into 4 context rules)")]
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
md = ["# Onset (duration) atoms on L0s and L1", "",
      "Duration atoms of the labels Brake, Stop, MovAway, Xing, XingFmLft, XingFmRht, Wait2X, Red, Amber (box labels "
      "only, tier A). `X[0-5)` = X began < 0.5 s ago. Base = the same data without them.", ""]
for ds, exp, btag, bsparse in DS:
    lab = os.path.join(root, exp, "rule_lab")
    plain = lambda f: not any(t in f for t in ("_bpb", "_wpw", "_dur_v1"))
    cols = {"base": (rules(lab, btag), former(lab, plain)),
            "onset": (rules(lab, f"{ds}dur"), former(lab, lambda f: "_dur_v1" in f))}
    md += [f"## {exp}", "", "| head | rules base | rules onset | former base | former onset |", "|---|---|---|---|---|"]
    for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
        md.append(f"| {h} | {f3(cols['base'][0].get(h))} | {f3(cols['onset'][0].get(h))} | "
                  f"{f3(cols['base'][1].get(h))} | {f3(cols['onset'][1].get(h))} |")
    md += ["", f"Sparse AV-Brake rules, base: {bsparse}", ""]
    try:
        log = open(f"logs/od_{ds}_sparse.log").read()
    except OSError:
        log = ""
    line = re.findall(r"^\[Sparse\] av:AV-Brake:.*$", log, re.M)
    md.append(f"Sparse AV-Brake rules, onset: {line[0][len('[Sparse] '):] if line else 'missing (logs/od_' + ds + '_sparse.log)'}")
    m = re.findall(r"\[Sparse\] (\S+sparse_rules\.md)", log)
    if m and os.path.exists(m[-1]):
        text = open(m[-1]).read()
        table = [l for l in text.splitlines() if re.match(r"^\|( #|---| \d+ )", l)]
        rows = [l for l in table if re.match(r"^\| \d+ ", l)]
        n_r1 = sum(("Xing" in l or "xing" in l) for l in rows)
        n_r3 = sum("Brake" in l and "(ahead)" in l for l in rows)
        n_on = sum("[0-5)" in l or "[0-10)" in l for l in rows)
        md += ["", f"Rules with a crossing literal (R1-like): {n_r1}; with a Brake of the vehicle ahead (R3-like): {n_r3}; "
               f"with an onset bin [0-5) / [0-10): {n_on}", ""] + table
        shutil.copy(m[-1], os.path.join(out, f"sparse_rules_{ds}.md"))
    md.append("")
print("\n".join(md))
EOF
echo "[od] all done ($(date '+%F %T')); summary: $OUT/summary.md"
