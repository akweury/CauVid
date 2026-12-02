#!/bin/bash
# The invented predicates as atoms (2026-12-02): rules and AtomFormer with and without the world predicates
# (world_preds.py, SUMO truth), on sumo_maps_v8, the 24 heads pred_invent analysed. Does the rules' gap to the
# AtomFormer close (the atoms' abstraction level) or not (the rule search / language)?
#   base  (GPU 1st arg): run 20261125-v8_lab, its data and its trained AtomFormer; rules (tag wpbase), former eval
#   world (GPU 2nd arg): run 20261202-v8wp_lab --world_preds True: data + row sample, rules (tag wpworld), the
#                        AtomFormer trained on the new atoms (100 epochs, the same recipe), former eval
# Logs: logs/wp_<arm>_<step>.log; summary: <output>/sumo_maps_v8/sync/<time>_wp_compare/summary.md (sync_results.sh).
# Run from the repo root:  screen -dmS wpcmp bash scripts/wp_compare.sh [GPU_BASE] [GPU_WORLD]
GPU_BASE=${1:-2}
GPU_WORLD=${2:-3}
HEADS="Car:Stop,Ped:Mov,Car:Brake,av:AV-Brake,av:AV-Mov,Ped:RhtPav,Ped:LftPav,av:AV-Stop,Ped:Wait2X,Ped:MovAway,\
Ped:MovTow,MedVeh:Stop,Ped:xing,Car:MovAway,Car:Jun,MedVeh:Brake,LarVeh:Stop,Car:OutgoLane,Bus:Stop,Bus:Brake,\
LarVeh:Brake,Ped:Xing,Car:TurRht,Car:TurLft"
COMMON="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --num_epochs 100"
RULES="--lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True --lab_heads $HEADS"
FORMER="--lab_mlp_only True --lab_former factor --lab_heads $HEADS"
LAB=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/rule_lab
mkdir -p logs

run() {     # run <arm> <step> <gpu> <docker args...>
  local arm=$1 step=$2 gpu=$3; shift 3
  echo "[wp] $arm: $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/wp_${arm}_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[wp] $arm: $step FAILED (exit $rc), see logs/wp_${arm}_${step}.log"
  return $rc
}

base() {
  local C="$COMMON --run_id 20261125-v8_lab"
  run base rules "$GPU_BASE" --rule_lab -- $C $RULES --lab_tag wpbase
  run base former "$GPU_BASE" --rule_lab -- $C $FORMER
}
world() {
  local C="$COMMON --run_id 20261202-v8wp_lab --world_preds True"
  run world prepare "$GPU_WORLD" --rule_lab -- $C --lab_prepare_only True --lab_mlp False || return 1
  run world rules "$GPU_WORLD" --rule_lab -- $C $RULES --lab_tag wpworld
  run world former "$GPU_WORLD" --rule_lab -- $C $FORMER
}

echo "[wp] start ($(date '+%F %T')): base on GPU $GPU_BASE, world on GPU $GPU_WORLD"
base &
world &
wait

OUT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8/sync/$(date '+%Y%m%d-%H%M%S')_wp_compare
mkdir -p "$OUT"
python3 - "$LAB" "$OUT" <<'EOF'
import glob, json, os, sys
lab, out = sys.argv[1], sys.argv[2]
def newest(pattern):
    fs = sorted(glob.glob(os.path.join(lab, pattern)), key=os.path.getmtime)
    return fs[-1] if fs else None
def rules(tag):
    f = newest(f"rule_lab_*_{tag}.json")
    if not f:
        return None, {}
    d = json.load(open(f))
    return f, {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def former(world):
    fs = [f for f in glob.glob(os.path.join(lab, "mlp_only_atom_former_factor_*_test.json")) if ("_wpw" in f) == world]
    f = max(fs, key=os.path.getmtime) if fs else None
    return f, ({h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()} if f else {})
cols = {"rules": rules("wpbase"), "rules+wp": rules("wpworld"), "former": former(False), "former+wp": former(True)}
heads = sorted(set().union(*[set(c[1]) for c in cols.values()]))
fmt = lambda v: "-" if v is None else f"{v:.3f}"
md = ["# World predicates as atoms: rules and AtomFormer, with and without (sumo_maps_v8, test split)", "",
      "Files: " + "; ".join(f"{k} `{os.path.basename(c[0]) if c[0] else 'missing'}`" for k, c in cols.items()), "",
      "| head | rules | rules+wp | former | former+wp | gap before | gap after |", "|---|---|---|---|---|---|---|"]
macro = {k: [] for k in cols}
for h in heads:
    v = {k: c[1].get(h) for k, c in cols.items()}
    gb = v["former"] - v["rules"] if v["former"] is not None and v["rules"] is not None else None
    ga = v["former+wp"] - v["rules+wp"] if v["former+wp"] is not None and v["rules+wp"] is not None else None
    md.append(f"| {h} | {fmt(v['rules'])} | {fmt(v['rules+wp'])} | {fmt(v['former'])} | {fmt(v['former+wp'])} | "
              f"{fmt(gb)} | {fmt(ga)} |")
    if all(x is not None for x in v.values()):
        for k in cols:
            macro[k].append(v[k])
n = len(macro["rules"])
m = {k: sum(x) / n if n else None for k, x in macro.items()}
md += ["", f"Macro AP over the {n} heads with all four: rules {fmt(m['rules'])} -> {fmt(m['rules+wp'])}, former "
       f"{fmt(m['former'])} -> {fmt(m['former+wp'])}; gap (former - rules) "
       f"{fmt(m['former'] - m['rules'] if n else None)} -> {fmt(m['former+wp'] - m['rules+wp'] if n else None)}"]
open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
EOF
echo "[wp] all done ($(date '+%F %T')); summary: $OUT/summary.md"
