#!/bin/bash
# L0 depth ladder (2026-12-03, the user: add depth / Z-axis sources as input quantities, start simple on L0; what is
# learned on SUMO must transfer to ROAD++). Z sources (`box_depth`): geo = ground-plane geometry and size = class height
# prior (observable on ROAD++ the same way), oracle = SUMO truth (upper bound only, never a final input). The concept
# teacher also gets the ego's pedestrian concepts (pedestrian in the path within 10 / 20 / 40 m, reached within 4 s,
# on a junction crossing ahead).
#   1. box_invent on L0 per arm: box (no depth), geo, size, geo+size, oracle -> concept F1 per arm (ego rows)
#   2. the predicates of the arms box, geo+size, oracle as atoms (runs 20261204-l0z_<arm>_lab): rules, AtomFormer,
#      sparse AV-Brake rules -> AP and sparse rules vs the plain L0 run (20261203-pedl0_lab)
# gallus (the L0 atoms are there):  screen -dmS l0depth bash scripts/l0_depth.sh [GPU_A] [GPU_B]
# another machine (felis):           screen -dmS l0depth bash scripts/l0_depth.sh [GPU_A] [GPU_B] regen
#   regen: the L0 atoms again on this machine's local disk (the NFS symlink's target created here; gallus keeps its
#   copy at the same path), and a fresh plain baseline (run 20261204-pedl0f_lab, tag pedl0f: rules, AtomFormer, sparse)
#   so that every arm and the baseline use the same atoms.
# straight-only L0 (after ped_l0s.sh):  screen -dmS l0depth bash scripts/l0_depth.sh [GPU_A] [GPU_B] l0s
#   (dataset sumo_ped_l0s, baseline run 20261204-pedl0s_lab, tag pedl0s; on a machine without its atoms, e.g. gallus
#   for the felis-built L0s, the atoms are rebuilt first; the baseline's results on NFS stay valid)
# Logs: logs/lz_<step>.log; summary: sumo_ped_l0/sync/<time>_l0_depth/summary.md (sync_results.sh -e sumo_ped_l0).
GA=${1:-0}
GB=${2:-$GA}
MODE=${3:-}
NAME=sumo_ped_l0
[ "$MODE" = "l0s" ] && NAME=sumo_ped_l0s
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/$NAME
LAB=$ROOT/rule_lab
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
BASE="--exp $NAME --machine dgx-jing --shape_phases True --num_epochs 100"
BRUN=20261203-pedl0_lab; BTAG=pedl0
[ "$MODE" = "l0s" ] && { BRUN=20261204-pedl0s_lab; BTAG=pedl0s; }
[ "$MODE" = "regen" ] && { BRUN=20261204-pedl0f_lab; BTAG=pedl0f; }
INVENT="$BASE --run_id $BRUN --lab_former factor --bi_heads $HEADS --bi_videos 300 --bi_ped_concepts True"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[lz] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/lz_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[lz] $step FAILED (exit $rc), see logs/lz_${step}.log"
  return $rc
}
# the output folder of a box_invent log (its last line names it)
inv_dir() { grep -o "/storage-01/[^ ]*_box_invent[^ /]*" "logs/lz_invent_$1.log" | tail -1; }

echo "[lz] start ($(date '+%F %T')), baseline run $BRUN"
# the atoms live on the local disk of the machine that built them (NFS keeps a symlink): on another machine its target
# is created here and the atoms rebuilt (the stratified split is deterministic: same videos, same split)
ATOMS=$ROOT/step_dataset_output/atoms
if [ -L "$ATOMS" ] && [ ! -e "$ATOMS" ]; then
  mkdir -p "$(readlink "$ATOMS")" && echo "[lz] created the local target $(readlink "$ATOMS")"
fi
if [ -f "$ATOMS/split.json" ] && [ -f "$ATOMS/unique_atoms.json" ]; then
  echo "[lz] dataset: atoms readable here, skipped"
else
  run dataset "$GA" -- $BASE --run_id $BRUN --dataset_only True || exit 1
fi
if [ "$MODE" = "regen" ]; then
  C0="$BASE --run_id $BRUN"
  run base_prepare "$GA" --rule_lab -- $C0 --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || exit 1
  run base_rules "$GA" --rule_lab -- $C0 --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn \
      --lab_check True --lab_heads $HEADS --lab_tag $BTAG &
  run base_former "$GB" --rule_lab -- $C0 --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
  wait
  run base_sparse "$GA" --sparse_rules -- $C0 --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_$BTAG"
fi
# 1. concept teacher per arm (short: L0 is small)
run invent_box "$GA" --box_invent -- $INVENT || exit 1
run invent_geo "$GA" --box_invent -- $INVENT --bi_depth geo
run invent_size "$GA" --box_invent -- $INVENT --bi_depth size
run invent_geosize "$GA" --box_invent -- $INVENT --bi_depth geo,size
run invent_oracle "$GA" --box_invent -- $INVENT --bi_depth oracle
for a in box geo size geosize oracle; do eval "D_$a=$(inv_dir $a)"; echo "[lz] $a: $(eval echo \$D_$a)"; done

# 2. atoms per arm: prepare, then rules (GA) and AtomFormer (GB) in parallel, then sparse AV-Brake rules
arm() {     # arm <label> <invent dir>
  local a=$1 d=$2
  [ -f "$d/predicates.json" ] || { echo "[lz] $a: no predicates.json in $d"; return 1; }
  mkdir -p $ROOT/box_preds
  local pred=$ROOT/box_preds/predicates_l0z_${a}.json
  cp "$d/predicates.json" "$pred"
  local c="$BASE --run_id 20261204-l0z_${a}_lab --box_preds $pred"
  run "prepare_$a" "$GA" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
  grep "\[Box preds\]" "logs/lz_prepare_$a.log" | head -2
  run "rules_$a" "$GA" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads $HEADS --lab_tag "l0z$a" &
  run "former_$a" "$GB" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
  wait
  run "sparse_$a" "$GA" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_l0z$a"
}
arm box "$D_box"
arm geosize "$D_geosize"
arm oracle "$D_oracle"

OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_l0_depth
mkdir -p "$OUT"
NAME=$NAME BTAG=$BTAG python3 - "$OUT" "$LAB" "$HEADS" "box=$D_box" "geo=$D_geo" "size=$D_size" "geosize=$D_geosize" "oracle=$D_oracle" \
    <<'EOF' | tee "$OUT/summary.md"
import glob, json, os, re, subprocess, sys
out, lab, heads, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(","), [a.split("=", 1) for a in sys.argv[4:]]
f3 = lambda x: "-" if x is None or x != x else f"{x:.2f}"
md = [f"# L0 depth ladder: Z sources for the box grammar ({os.environ.get('NAME', 'sumo_ped_l0')}, baseline tag "
      f"{os.environ.get('BTAG', 'pedl0')})", "",
      "geo = ground-plane geometry, size = class height prior (both observable on ROAD++); oracle = SUMO truth (upper "
      "bound only). Concept teacher on the ego rows: test F1 of the best box predicate, gain over the trivial F1 in "
      "brackets; the ped_* concepts are the ego's pedestrian concepts.", ""]
res = {}
for a, d in arms:
    try:
        res[a] = json.load(open(os.path.join(d, "box_invent.json")))["concepts"].get("ego", {})
    except (OSError, ValueError, KeyError):
        res[a] = {}
names = sorted({c for r in res.values() for c in r}, key=lambda c: (not c.startswith("ped_"), c))
md += ["| concept | prevalence | " + " | ".join(a for a, _ in arms) + " | best predicate (geosize) |",
       "|---|---|" + "---|" * len(arms) + "---|"]
for c in names:
    prev = next((r[c]["prevalence"] for r in res.values() if c in r), None)
    cells = [f"{f3(res[a][c]['test_f1'])} ({res[a][c]['gain']:+.2f})" if c in res[a] else "-" for a, _ in arms]
    md.append(f"| {c} | {f3(prev)} | " + " | ".join(cells) + f" | {res.get('geosize', {}).get(c, {}).get('box_predicate', '-')} |")

def newest(pattern, keep=lambda f: True):
    fs = sorted([f for f in glob.glob(os.path.join(lab, pattern)) if keep(f)], key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(tag):
    f = newest(f"rule_lab_*_{tag}.json")
    if not f:
        return {}
    d = json.load(open(f))
    return {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def box_tag(a):
    try:
        m = re.search(r"tag (_bpb\w+)", open(f"logs/lz_prepare_{a}.log").read())
        return m.group(1) if m else None
    except OSError:
        return None
def former(keep):
    f = newest("mlp_only_atom_former_factor_*_test.json", keep)
    return {h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()} if f else {}
cols = {"base": (rules(os.environ.get("BTAG", "pedl0")), former(lambda f: "_bpb" not in f and "_wpw" not in f))}
for a in ("box", "geosize", "oracle"):
    t = box_tag(a)
    cols[a] = (rules(f"l0z{a}"), former(lambda f, t=t: t is not None and t in f))
md += ["", "## AP (test), ego heads", "", "| head | model | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
for h in heads:
    for k, m in ((0, "rules"), (1, "former")):
        md.append(f"| {h} | {m} | " + " | ".join(f3(cols[a][k].get(h)) for a in cols) + " |")
md += ["", "## Sparse AV-Brake rules (label-defining literals excluded)", ""]
for a in ("base", "box", "geosize", "oracle"):
    log = "logs/lz_base_sparse.log" if a == "base" else f"logs/lz_sparse_{a}.log"
    line = subprocess.run(["grep", "^| av:AV-Brake", log], capture_output=True, text=True).stdout
    md.append(f"- {a}: {line.strip().splitlines()[0] if line.strip() else 'missing (' + log + ')'}")
md += ["", "Columns of the sparse lines: rules / candidates, definitional candidates, literals per rule, base rate, flagged "
       "rows, precision, onset recall, full rules same k (P / R), former same k (P / R), holding rules per flag, "
       "unexplained onsets. Base L0 (2026-12-03): 13 rules, test P 0.607, R 0.573; same k former 0.634.",
       "", "Invent folders: " + "; ".join(f"{a} `{d}`" for a, d in arms)]
print("\n".join(md))
EOF
echo "[lz] all done ($(date '+%F %T')); summary: $OUT/summary.md"
