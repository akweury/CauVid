#!/bin/bash
# The xing_ped role on sumo_maps_v8 (2026-12-03): on L0 (few pedestrians) binding the crossing pedestrian over time
# did not matter (R1 by hand P 0.99 either way) and the learned AV-Brake AP rose 0.595 -> 0.644 with the role. v8 has
# many pedestrians (pedestrian causes: rules 0.557 / former 0.529 top-1, injected): does the role (the crossing
# pedestrian of frame t-1, its atoms over the whole memory) help where "some pedestrian" is ambiguous?
#   1. rule-lab data of run 20261203-v8x_lab (--roles ahead,xing_ped; base run 20261125-v8_lab has roles ahead)
#   2. rules on the ego heads (tag v8x), 3. AtomFormer (100 epochs, the role as input too)
#   4. why_eval injected + butfor with the v8x models (accuracies, paired tests, complexity diagnosis)
#   5. summary: AV-Brake AP base vs role; per-event paired comparison of the blamed object, base vs role models, on
#      the same events (McNemar), overall and per cause kind
# Logs: logs/v8x_<step>.log; summary: <output>/sumo_maps_v8/sync/<time>_v8_xing/summary.md
# Run from the repo root:  screen -dmS v8x bash -c "bash scripts/v8_xing.sh [GPU_A] [GPU_B]; exec bash"
GA=${1:-3}
GB=${2:-4}
ROOT=/storage-01/ml-jsha/CauVid_output/roadpp/sumo_maps_v8
HEADS="av:AV-Brake,av:AV-Stop,av:AV-Mov"
C="--exp sumo_maps_v8 --machine dgx-jing --shape_phases True --num_epochs 100 --run_id 20261203-v8x_lab --roles ahead,xing_ped"
WHY="--lab_former factor --we_dataset sumo_maps_v8_why --we_rules *_v8x"
BASE_INJ=$ROOT/sync/20261202-234227_why_eval_injected/why_eval.json
BASE_BUT=$ROOT/sync/20261202-234018_why_eval_butfor/why_eval.json
mkdir -p logs

run() {     # run <step> <gpu> <docker args...>
  local step=$1 gpu=$2; shift 2
  echo "[v8x] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/v8x_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[v8x] $step FAILED (exit $rc), see logs/v8x_${step}.log"
  return $rc
}

echo "[v8x] start ($(date '+%F %T'))"
run prepare "$GA" --rule_lab -- $C --lab_prepare_only True --lab_mlp False || exit 1
run rules "$GA" --rule_lab -- $C --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
    --lab_heads $HEADS --lab_tag v8x &
run former "$GB" --rule_lab -- $C --lab_mlp_only True --lab_former factor --lab_heads $HEADS &
wait
run why_injected "$GA" --why_eval -- $C $WHY --we_truth injected &
run why_butfor "$GB" --why_eval -- $C $WHY --we_truth butfor &
wait

OUT=$ROOT/sync/$(date '+%Y%m%d-%H%M%S')_v8_xing
mkdir -p "$OUT"
NEW_INJ=$(grep -o "/storage[^ ]*why_eval_injected" logs/v8x_why_injected.log | tail -1)/why_eval.json
NEW_BUT=$(grep -o "/storage[^ ]*why_eval_butfor" logs/v8x_why_butfor.log | tail -1)/why_eval.json
python3 - "$ROOT/rule_lab" "$OUT" "$BASE_INJ" "$NEW_INJ" "$BASE_BUT" "$NEW_BUT" <<'PY'
import glob, json, math, os, sys
lab, out = sys.argv[1], sys.argv[2]
pairs = {"injected": sys.argv[3:5], "butfor": sys.argv[5:7]}
md = ["# The xing_ped role on sumo_maps_v8: base (roles ahead) vs role (ahead, xing_ped)", ""]

def newest(pattern):
    fs = sorted(glob.glob(os.path.join(lab, pattern)), key=os.path.getmtime)
    return fs[-1] if fs else None
def rules_ap(tag):
    f = newest(f"rule_lab_*_{tag}.json")
    if not f:
        return {}
    d = json.load(open(f))
    return {h: v.get(d["best"]) for h, v in d["per_head"].items()}
def former_ap(keep):
    fs = [f for f in glob.glob(os.path.join(lab, "mlp_only_atom_former_factor_*_test.json")) if keep(f)]
    if not fs:
        return {}
    f = max(fs, key=os.path.getmtime)
    return {h: v["mlp"] for h, v in json.load(open(f))["per_head"].items()}
base_r, role_r = rules_ap("wpbase"), rules_ap("v8x")
base_f = former_ap(lambda f: "raheadL_" in f and "_wpw" not in f and "_bpb" not in f)
role_f = former_ap(lambda f: "xing" in f)
fmt = lambda v: "-" if v is None else f"{v:.3f}"
md += ["## Test AP (ego heads)", "", "| head | rules base | rules role | former base | former role |",
       "|---|---|---|---|---|"]
for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
    md.append(f"| {h} | {fmt(base_r.get(h))} | {fmt(role_r.get(h))} | {fmt(base_f.get(h))} | {fmt(role_f.get(h))} |")

def mcnemar(a, b):
    b10 = sum(x and not y for x, y in zip(a, b)); b01 = sum(y and not x for x, y in zip(a, b))
    n, k = b10 + b01, min(b10, b01)
    if n == 0:
        return b10, b01, 1.0
    lc = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
    return b10, b01, min(1.0, 2 * sum(math.exp(lc(i)) for i in range(k + 1)))
def hits(path, m):
    """{(vid, t_brake): (hit, cause kinds)} of the single-cause events: the largest drop of method m is a cause."""
    res = {}
    for r in json.load(open(path))["results"]:
        if r["label"] != "single":
            continue
        scored = [c for c in r["candidates"] if c.get("drop")]
        top = max(scored, key=lambda c: c["drop"][m]) if scored else None
        res[(r["vid"], r["t_brake"])] = (bool(top and top["cause"]), {c["kind"] for c in r["candidates"] if c["cause"]})
    return res
md += ["", "## Blamed object, base vs role model on the same single-cause events (McNemar)", "",
       "b10 = the role model right and the base model wrong, b01 = the reverse.", "",
       "| truth | model | subset | n | base | role | diff | b10 | b01 | p |", "|---|---|---|---|---|---|---|---|---|---|"]
for truth, (bf, nf) in pairs.items():
    if not (os.path.exists(bf) and os.path.exists(nf)):
        md.append(f"| {truth} | missing {bf if not os.path.exists(bf) else nf} |||||||||")
        continue
    for m in ("rules", "former"):
        b, n = hits(bf, m), hits(nf, m)
        keys = sorted(set(b) & set(n))
        for sub in ("all", "pedestrian", "lead", "junction_vehicle"):
            ks = [k for k in keys if sub == "all" or sub in b[k][1]]
            if not ks:
                continue
            x, y = [n[k][0] for k in ks], [b[k][0] for k in ks]
            b10, b01, p = mcnemar(x, y)
            md.append(f"| {truth} | {m} | {sub} | {len(ks)} | {sum(y) / len(ks):.3f} | {sum(x) / len(ks):.3f} | "
                      f"{(sum(x) - sum(y)) / len(ks):+.3f} | {b10} | {b01} | {p:.2g} |")
open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
PY
echo; echo "--- pedestrian diagnosis with the role (injected) ---"
sed -n '/^### cause = pedestrian/,/^Causes not/p' logs/v8x_why_injected.log
echo "[v8x] all done ($(date '+%F %T')); summary: $OUT/summary.md"
