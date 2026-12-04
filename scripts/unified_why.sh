#!/bin/bash
# Curriculum with the unified representation (2026-12-04, the user: keep the xing_ped role in every explanation
# experiment). L0s and L1 with the same inputs as the planned final setup: roles ahead + xing_ped, plus the onset
# (duration) atoms of the box labels; the whole pipeline incl. why_eval (injected + but-for truth), so the explanation
# accuracy of L0s -> L1 -> v8 (v8x: roles ahead + xing_ped) forms one comparable complexity curve.
# Runs next to onset_dur.sh (that one: onset atoms only, roles ahead, no why_eval).
#   per dataset (L0s, then L1, one GPU): prepare, rules (tag <ds>u), AtomFormer, sparse AV-Brake rules,
#   why_eval injected + butfor
# gallus (the L0s and L1 atoms are both there):
#   screen -dmS unified bash -c "bash scripts/unified_why.sh 0; exec bash"
# Logs: logs/uw_<ds>_<step>.log; summary: sumo_ped_l1/sync/<time>_unified_why/summary.md (sync_results.sh -e sumo_ped_l1).
GPU=${1:-0}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
DUR="--durations True --duration_labels Brake,Stop,MovAway,Xing,XingFmLft,XingFmRht,Wait2X,Red,Amber"
mkdir -p logs

run() {     # run <step> <docker args...>
  local step=$1; shift
  echo "[uw] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$GPU" "$@" > "logs/uw_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[uw] $step FAILED (exit $rc), see logs/uw_${step}.log"
  return $rc
}

one() {     # one <ds label> <exp>
  local ds=$1 exp=$2 tag=${1}u
  local c="--exp $exp --machine dgx-jing --shape_phases True --num_epochs 100 --run_id 20261204-${tag}_lab"
  c="$c --roles ahead,xing_ped $DUR"
  local atoms=$OUT_ROOT/$exp/step_dataset_output/atoms
  [ -f "$atoms/split.json" ] && [ -f "$atoms/unique_atoms.json" ] \
    || { echo "[uw] $ds: the atoms of $exp are not readable on this machine ($atoms)"; return 1; }
  run "${ds}_prepare" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
  grep -E "\[Roles\]|\[Durations\]" "logs/uw_${ds}_prepare.log" | head -3
  run "${ds}_rules" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads $HEADS --lab_tag "$tag"
  run "${ds}_former" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS
  run "${ds}_sparse" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_$tag"
  local why="--lab_former factor --we_dataset ${exp}_why --we_source $exp --we_rules *_$tag"
  run "${ds}_why_injected" --why_eval -- $c $why --we_truth injected
  run "${ds}_why_butfor" --why_eval -- $c $why --we_truth butfor
}

echo "[uw] start ($(date '+%F %T')), GPU $GPU"
one l0s sumo_ped_l0s
one l1 sumo_ped_l1

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_unified_why
mkdir -p "$OUT"
python3 - "$OUT_ROOT" <<'EOF' | tee "$OUT/summary.md"
import glob, json, os, re, sys
root = sys.argv[1]
DS = [("l0s", "sumo_ped_l0s", "pedl0s",
       "why injected: rules 1.00 / former 0.80 (10 events); sparse 6 rules, P 0.704, R 0.481"),
      ("l1", "sumo_ped_l1", "pedl1",
       "why injected: rules 0.968 / former 0.855 (pedestrian 0.96 / 0.84); butfor 0.848 / 0.835 (lead_first 0.886); "
       "sparse 11 rules, P 0.672, R 0.585")]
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
def log(name):
    try:
        return open(f"logs/uw_{name}.log").read()
    except OSError:
        return ""
md = ["# Unified representation on L0s and L1: roles ahead + xing_ped, onset (duration) atoms", "",
      "Base = the first runs (roles ahead, no onset atoms). v8 with roles ahead + xing_ped (v8x, 2026-12-04): "
      "why injected all rules 0.729 / former 0.634, pedestrian 0.655 / 0.613.", ""]
for ds, exp, btag, base in DS:
    lab = os.path.join(root, exp, "rule_lab")
    plain = lambda f: not any(t in f for t in ("_bpb", "_wpw", "_dur_v1", "xing_ped"))
    unified = lambda f: "_dur_v1" in f and "xing_ped" in f
    cols = {"base": (rules(lab, btag), former(lab, plain)), "unified": (rules(lab, f"{ds}u"), former(lab, unified))}
    md += [f"## {exp}", "", "| head | rules base | rules unified | former base | former unified |", "|---|---|---|---|---|"]
    for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
        md.append(f"| {h} | {f3(cols['base'][0].get(h))} | {f3(cols['unified'][0].get(h))} | "
                  f"{f3(cols['base'][1].get(h))} | {f3(cols['unified'][1].get(h))} |")
    line = re.findall(r"^\[Sparse\] av:AV-Brake:.*$", log(f"{ds}_sparse"), re.M)
    md += ["", f"Base: {base}", "", f"Sparse AV-Brake, unified: {line[0][len('[Sparse] '):] if line else 'missing'}"]
    for t in ("injected", "butfor"):
        text = log(f"{ds}_why_{t}")
        md += ["", f"### why_eval {t} (unified)", ""]
        for start in ("| method | top-1", "| method | lead"):
            i = text.find(start)
            if i < 0:
                continue
            block = []
            for l in text[i:].splitlines():
                if not l.startswith("|"):
                    break
                block.append(l)
            md += block + [""]
        if "| method | top-1" not in text:
            md.append(f"missing (logs/uw_{ds}_why_{t}.log)")
    md.append("")
print("\n".join(md))
EOF
echo "[uw] all done ($(date '+%F %T')); summary: $OUT/summary.md"
