#!/bin/bash
# Box predicates as atoms (2026-12-03, step 2 of the box predicate invention): do the observable approximations of
# the hidden SUMO concepts (box_invent's concept teacher, computed from boxes only) help the rules and the AtomFormer
# on the ego heads, and how much of the privileged world predicates' gain do they recover?
#   1. box_invent on the ego heads (300 val + 300 test videos): predicates.json, copied to <output>/box_preds/
#   2. box arm, run 20261203-v8bp_lab --box_preds <that file>: data, rules (tag bpbox), AtomFormer (100 epochs)
#   3. sparse rules (label-defining literals excluded) of the three arms: base (wpbase), box (bpbox), world (wpworld)
#   base (run 20261125-v8_lab) and world (run 20261202-v8wp_lab) come from wp_compare (already trained).
# Logs: logs/bp_<step>.log; summary: <output>/sumo_maps_v8/sync/<time>_bp_compare/summary.md (sync_results.sh).
# Run from the repo root:  screen -dmS bpcmp bash scripts/bp_compare.sh [GPU_BOX] [GPU_SPARSE] [PREDICATES_JSON]
# With PREDICATES_JSON (an earlier box_invent's predicates.json), step 1 is skipped.
GPU_BOX=${1:-3}
GPU_SP=${2:-4}
GIVEN=${3:-}
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8
LAB=$ROOT/rule_lab
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --num_epochs 100"
RULES="--lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_heads $HEADS"
FORMER="--lab_mlp_only True --lab_former factor --lab_heads $HEADS"
SPARSE="--lab_former factor --sp_heads $HEADS --sp_definitional exclude"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[bp] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/bp_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[bp] $step FAILED (exit $rc), see logs/bp_${step}.log"
  return $rc
}

echo "[bp] start ($(date '+%F %T'))"
# sparse rules of the two existing arms meanwhile
( run sparse_base "$GPU_SP" --sparse_rules -- $COMMON --run_id 20261125-v8_lab $SPARSE --sp_rules '*_wpbase'
  run sparse_world "$GPU_SP" --sparse_rules -- $COMMON --run_id 20261202-v8wp_lab --world_preds True $SPARSE \
      --sp_rules '*_wpworld' ) &

if [ -n "$GIVEN" ]; then
  SRC=$GIVEN
else
  run invent "$GPU_BOX" --box_invent -- $COMMON --run_id 20261125-v8_lab --lab_former factor --bi_heads $HEADS \
      --bi_videos 300 || { wait; exit 1; }
  SRC=$(ls -td $ROOT/sync/*_box_invent 2>/dev/null | head -1)/predicates.json
fi
mkdir -p $ROOT/box_preds
PRED=$ROOT/box_preds/predicates_$(date '+%Y%m%d-%H%M%S').json
cp "$SRC" "$PRED" || { echo "[bp] no predicates.json in $SRC"; wait; exit 1; }
echo "[bp] predicates: $PRED"
BOX="$COMMON --run_id 20261203-v8bp_lab --box_preds $PRED"
run box_prepare "$GPU_BOX" --rule_lab -- $BOX --lab_prepare_only True --lab_mlp False || { wait; exit 1; }
grep "\[Box preds\]" logs/bp_box_prepare.log | head -3
run box_rules "$GPU_BOX" --rule_lab -- $BOX $RULES --lab_tag bpbox
run box_former "$GPU_BOX" --rule_lab -- $BOX $FORMER
run sparse_box "$GPU_BOX" --sparse_rules -- $BOX $SPARSE --sp_rules '*_bpbox'
wait

OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_bp_compare
mkdir -p "$OUT"
cp "$PRED" "$OUT/predicates.json"
python3 - "$LAB" "$OUT" "$HEADS" <<'EOF'
import glob, json, os, subprocess, sys
lab, out, heads = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
def newest(pattern, keep=lambda f: True):
    fs = sorted([f for f in glob.glob(os.path.join(lab, pattern)) if keep(f)], key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(tag):
    f = newest(f"rule_lab_*_{tag}.json")
    if not f:
        return None, {}
    d = json.load(open(f))
    return f, {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def former(kind):
    keep = {"base": lambda f: "_wpw" not in f and "_bpb" not in f, "world": lambda f: "_wpw" in f,
            "box": lambda f: "_bpb" in f}[kind]
    f = newest("mlp_only_atom_former_factor_*_test.json", keep)
    return f, ({h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()} if f else {})
cols = {"rules base": rules("wpbase"), "rules box": rules("bpbox"), "rules world": rules("wpworld"),
        "former base": former("base"), "former box": former("box"), "former world": former("world")}
fmt = lambda v: "-" if v is None else f"{v:.3f}"
def closed(b, x, w):
    return None if None in (b, x, w) or abs(w - b) < 1e-6 else (x - b) / (w - b)
md = ["# Box predicates (observable) vs world predicates (privileged) as atoms, ego heads (sumo_maps_v8, test)", "",
      "Files: " + "; ".join(f"{k} `{os.path.basename(c[0]) if c[0] else 'missing'}`" for k, c in cols.items()), "",
      "Closed = (box - base) / (world - base): the share of the privileged predicates' gain the box predicates recover.",
      "", "| head | rules base | rules box | rules world | closed | former base | former box | former world | closed |",
      "|---|---|---|---|---|---|---|---|---|"]
for h in heads:
    v = {k: c[1].get(h) for k, c in cols.items()}
    md.append(f"| {h} | {fmt(v['rules base'])} | {fmt(v['rules box'])} | {fmt(v['rules world'])} | "
              f"{fmt(closed(v['rules base'], v['rules box'], v['rules world']))} | {fmt(v['former base'])} | "
              f"{fmt(v['former box'])} | {fmt(v['former world'])} | "
              f"{fmt(closed(v['former base'], v['former box'], v['former world']))} |")
md += ["", "## Sparse rules (label-defining literals excluded): macro over the ego heads", ""]
for arm in ("base", "box", "world"):
    try:
        line = subprocess.run(["grep", "^Macro over", f"logs/bp_sparse_{arm}.log"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        line = ""
    md.append(f"- {arm}: {line or 'missing (see logs/bp_sparse_' + arm + '.log)'}")
md += ["", "The rule lists: the newest sync/*_sparse_rules_exclude folders (one per arm)."]
open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
EOF
echo "[bp] all done ($(date '+%F %T')); summary: $OUT/summary.md"
