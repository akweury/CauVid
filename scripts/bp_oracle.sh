#!/bin/bash
# Oracle perception ladder (2026-12-03, after bp_compare: the box predicates recover none of the world predicates'
# gain). Which spatial information do the boxes lack, and would a pixel module (depth map, lane segmentation, stop-line
# detector) supply it? Each family of `box_oracle` is such a module's upper bound, from the SUMO truth.
#
#   v8 mode (felis: the v8 atoms are there):  bash scripts/bp_oracle.sh v8 [GPU_A] [GPU_B]
#     1. box_invent concept teacher with the grammar + one family: depth, lane, stop, all (300 val + 300 test videos)
#        -> concept F1 per family on the ego rows (base: the earlier box_invent run BASE_INVENT)
#     2. the "all" family's predicates as atoms (run 20261203-v8bo_lab): rules (tag bporacle), AtomFormer, sparse rules
#        -> AP vs base / box / world (bp_compare's arms), share of the world gain closed
#   l0 mode (gallus: the L0 atoms are there):  bash scripts/bp_oracle.sh l0 [GPU]
#     box_invent (plain grammar) on L0 (few vehicles): does the lead's TTC / the junction distance come out of the
#     boxes in simple scenes? -> concept F1 L0 vs v8
# Logs: logs/bo_<step>.log; summary: <output>/<exp>/sync/<time>_bp_oracle[_l0]/summary.md (sync_results.sh [-e]).
# Run from the repo root, e.g.  screen -dmS bporacle bash scripts/bp_oracle.sh v8 6 7  (4th arg "reuse": skip step 1)
MODE=${1:-v8}
GA=${2:-6}
GB=${3:-$GA}
OUT_ROOT=/storage-01/ml-jsha/CauVid_output/roadpp
BASE_INVENT=$OUT_ROOT/sumo_maps_v8/sync/20261203-123435_box_invent/box_invent.json
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
INVENT="--lab_former factor --bi_heads $HEADS --bi_videos 300"
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[bo] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/bo_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[bo] $step FAILED (exit $rc), see logs/bo_${step}.log"
  return $rc
}

# concept table: python3 concepts.py <out md> <label=box_invent.json>...
concepts_py='
import json, sys
out, arms = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
res = {}
for label, path in arms:
    try:
        res[label] = json.load(open(path)).get("concepts", {}).get("ego", {})
    except (OSError, ValueError):
        res[label] = {}
names = sorted({c for r in res.values() for c in r})
f3 = lambda x: "-" if x is None else f"{x:.2f}"
md = ["## Concept teacher, ego rows: test F1 of the best box predicate (trivial F1 = always true)", "",
      "| concept | trivial | " + " | ".join(l for l, _ in arms) + " | best predicate (" + arms[-1][0] + ") |",
      "|---|---|" + "---|" * len(arms) + "---|"]
for c in names:
    triv = next((r[c]["trivial_f1"] for r in res.values() if c in r), None)
    best = res[arms[-1][0]].get(c, {}).get("box_predicate", "-")
    md.append(f"| {c} | {f3(triv)} | " + " | ".join(f3(res[l].get(c, {}).get("test_f1")) for l, _ in arms)
              + f" | {best} |")
for l, p in arms:
    md.append(f"\n{l}: `{p}`" + ("" if res[l] else " (missing)"))
open(out, "a").write("\n".join(md) + "\n")
print("\n".join(md))
'

if [ "$MODE" = "l0" ]; then
  ROOT=$OUT_ROOT/sumo_ped_l0
  run l0_invent "$GA" --box_invent -- --exp sumo_ped_l0 --machine dgx-jing --shape_phases True --num_epochs 100 \
      --run_id 20261203-pedl0_lab $INVENT || exit 1
  L0=$(ls -td $ROOT/sync/*_box_invent 2>/dev/null | head -1)/box_invent.json
  OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_bp_oracle_l0
  mkdir -p "$OUT"
  echo -e "# Box predicates in simple scenes: L0 (pedestrians, few vehicles) vs sumo_maps_v8\n" > "$OUT/summary.md"
  python3 -c "$concepts_py" "$OUT/summary.md" "v8=$BASE_INVENT" "L0=$L0"
  echo "[bo] l0 done ($(date '+%F %T')); summary: $OUT/summary.md"
  exit 0
fi

ROOT=$OUT_ROOT/sumo_maps_v8
LAB=$ROOT/rule_lab
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --num_epochs 100"
echo "[bo] start ($(date '+%F %T'))"
# 1. concept teacher per family (two GPUs, two families each)
inv() { run "invent_$1" "$2" --box_invent -- $COMMON --run_id 20261125-v8_lab $INVENT --bi_oracle "$1"; }
if [ "${4:-}" = "reuse" ]; then             # 4th argument "reuse": step 1 done earlier, its newest folders
  echo "[bo] step 1 skipped: reusing the newest box_invent_o* folders"
else
  ( inv depth "$GA"; inv lane "$GA" ) &
  ( inv stop "$GB"; inv all "$GB" ) &
  wait
fi
newest() { ls -td $ROOT/sync/*_box_invent_o$1 2>/dev/null | head -1; }
D_DEPTH=$(newest depth); D_LANE=$(newest lane); D_STOP=$(newest stop); D_ALL=$(newest depth-lane-stop)
[ -f "$D_ALL/predicates.json" ] || { echo "[bo] no predicates.json of the all-family run"; exit 1; }
mkdir -p $ROOT/box_preds
PRED=$ROOT/box_preds/predicates_oracle_$(date '+%Y%m%d-%H%M%S').json
cp "$D_ALL/predicates.json" "$PRED"
echo "[bo] predicates: $PRED"

# 2. the all-family predicates as atoms
MARK=$(mktemp)
BOX="$COMMON --run_id 20261203-v8bo_lab --box_preds $PRED"
run prepare "$GA" --rule_lab -- $BOX --lab_prepare_only True --lab_mlp False || exit 1
grep "\[Box preds\]" logs/bo_prepare.log | head -3
run rules "$GA" --rule_lab -- $BOX --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
    --lab_heads $HEADS --lab_tag bporacle &
run former "$GB" --rule_lab -- $BOX --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
wait
run sparse "$GA" --sparse_rules -- $BOX --lab_former factor --sp_heads $HEADS --sp_definitional exclude \
    --sp_rules '*_bporacle'

OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_bp_oracle
mkdir -p "$OUT"
cp "$PRED" "$OUT/predicates.json"
echo -e "# Oracle perception ladder: which pixel module would close the box predicates' gap (sumo_maps_v8, ego heads)\n" \
    > "$OUT/summary.md"
python3 -c "$concepts_py" "$OUT/summary.md" "base=$BASE_INVENT" "depth=$D_DEPTH/box_invent.json" \
    "lane=$D_LANE/box_invent.json" "stop=$D_STOP/box_invent.json" "all=$D_ALL/box_invent.json"
python3 - "$LAB" "$OUT" "$HEADS" "$MARK" <<'EOF' | tee -a "$OUT/summary.md"
import glob, os, subprocess, sys
lab, out, heads, mark = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
t0 = os.path.getmtime(mark)
def newest(pattern, keep=lambda f: True):
    fs = sorted([f for f in glob.glob(os.path.join(lab, pattern)) if keep(f)], key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(tag):
    import json
    f = newest(f"rule_lab_*_{tag}.json")
    if not f:
        return None, {}
    d = json.load(open(f))
    return f, {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def former(keep):
    import json
    f = newest("mlp_only_atom_former_factor_*_test.json", keep)
    return f, ({h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()} if f else {})
cols = {"rules base": rules("wpbase"), "rules box": rules("bpbox"), "rules oracle": rules("bporacle"),
        "rules world": rules("wpworld"),
        "former base": former(lambda f: "_wpw" not in f and "_bpb" not in f),
        "former box": former(lambda f: "_bpb228a7dc" in f),
        "former oracle": former(lambda f: "_bpb" in f and os.path.getmtime(f) > t0),
        "former world": former(lambda f: "_wpw" in f)}
fmt = lambda v: "-" if v is None else f"{v:.3f}"
def closed(b, x, w):
    return None if None in (b, x, w) or abs(w - b) < 1e-6 else (x - b) / (w - b)
md = ["", "## AP (test) with the all-family oracle predicates as atoms", "",
      "Closed = (arm - base) / (world - base): share of the privileged world predicates' gain recovered.", "",
      "| head | model | base | box | oracle | world | closed box | closed oracle |", "|---|---|---|---|---|---|---|---|"]
for h in heads:
    for m in ("rules", "former"):
        v = {a: cols[f"{m} {a}"][1].get(h) for a in ("base", "box", "oracle", "world")}
        md.append(f"| {h} | {m} | {fmt(v['base'])} | {fmt(v['box'])} | {fmt(v['oracle'])} | {fmt(v['world'])} | "
                  f"{fmt(closed(v['base'], v['box'], v['world']))} | {fmt(closed(v['base'], v['oracle'], v['world']))} |")
md += ["", "Files: " + "; ".join(f"{k} `{os.path.basename(c[0]) if c[0] else 'missing'}`" for k, c in cols.items()),
       "", "## Sparse rules (label-defining literals excluded), macro over the ego heads", ""]
line = subprocess.run(["grep", "^Macro over", "logs/bo_sparse.log"], capture_output=True, text=True).stdout.strip()
md += [f"- oracle: {line or 'missing (logs/bo_sparse.log)'}",
       "- base: rules 19.0 per head, precision 0.769, onset recall 0.437; box: 0.760 / 0.439; world: 0.822 / 0.507 "
       "(bp_compare 2026-12-03)", "", "Rule list: the newest sync/*_sparse_rules_exclude folder."]
print("\n".join(md))
EOF
rm -f "$MARK"
echo "[bo] all done ($(date '+%F %T')); summary: $OUT/summary.md"
