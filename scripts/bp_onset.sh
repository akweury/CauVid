#!/bin/bash
# Onsets of the distance box predicates (2026-12-04): the unified representation (roles ahead + xing_ped, label onset
# atoms) plus the geo/size box predicates and their onsets (`box_preds.ONSET_CONCEPTS`, --box_pred_onsets True:
# "bp:ego_lead_gap_lt_10[0-10)" = the gap to the lead fell below ~10 m less than 1 s ago; tier A, boxes only).
# Why: onset_geo showed the distance predicates as states barely enter the rules (they hold for many frames, the brake
# begins in one); unified_why showed the rules miss the but-for lead causes (car following: 24/35, lead_first 35/35)
# and brake_causes files car following as "open road". Do the onsets explain car following, the junction approach and
# the pedestrians in the path, and do the rules then win the but-for lead causes?
# why_eval recomputes the ego's box predicates without the removed agent's box (2026-12-04).
#   per dataset (L0s on GPUs A/B, L1 on C/D, in parallel): prepare; rules (tag <ds>uo) || AtomFormer;
#   sparse AV-Brake rules; why_eval injected || butfor || generalize
#   then unexplained_causes.py (+ column "unified+bp onsets") and one summary
# a machine with the atoms of sumo_ped_l0s and sumo_ped_l1 and both predicate files (gallus):
#   screen -dmS bponset bash -c "bash scripts/bp_onset.sh 0 1 2 3; exec bash"
# Resume (the prepared data is cached; rules OOM in _pack and the former's 255-char file name fixed 2026-12-04):
#   screen -dmS bponset bash -c "RESUME=1 bash scripts/bp_onset.sh 0 0 1 1; exec bash"
# one dataset only (e.g. L0s on GPUs 0 and 2 while L1 still runs): ONLY=l0s RESUME=1 bash scripts/bp_onset.sh 0 2
# Logs: logs/bo_<ds>_<step>.log; summary: sumo_ped_l1/sync/<time>_bp_onset/summary.md (sync_results.sh -e sumo_ped_l1).
GA=${1:-0}; GB=${2:-1}; GC=${3:-2}; GD=${4:-3}
RESUME=${RESUME:-}
ONLY=${ONLY:-}      # l0s / l1: that dataset only (its summary section; the other one's from the latest logs)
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
  echo "[bo] $step ($(date '+%F %T'))"
  ./run_roadpp_docker.sh --gpu "$gpu" "$@" > "logs/bo_${step}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && echo "[bo] $step FAILED (exit $rc), see logs/bo_${step}.log"
  return $rc
}

one() {     # one <ds label> <exp> <predicates> <gpu A> <gpu B>
  local ds=$1 exp=$2 pred=$3 g1=$4 g2=$5 tag=${1}uo
  local atoms=$OUT_ROOT/$exp/step_dataset_output/atoms
  [ -f "$atoms/split.json" ] && [ -f "$atoms/unique_atoms.json" ] \
    || { echo "[bo] $ds: the atoms of $exp are not readable here ($atoms); atoms_share.sh pull first"; return 1; }
  [ -f "$pred" ] || { echo "[bo] $ds: no predicates $pred (onset_geo.sh makes them)"; return 1; }
  local rheads=$HEADS; [ "$ds" = l1 ] && rheads=$RULE_HEADS_L1
  local c="--exp $exp $BASE --run_id 20261204-${tag}_lab --roles ahead,xing_ped $DUR --box_preds $pred --box_pred_onsets True"
  if [ -z "$RESUME" ]; then
    run "${ds}_prepare" "$g1" --rule_lab -- $c --lab_prepare_only True --lab_mlp False --lab_eval_split valtest || return 1
    grep -E "\[Box preds\]|\[Durations\]" "logs/bo_${ds}_prepare.log" | head -3
  fi
  # one GPU per dataset (g1 = g2): one job at a time on it (2026-12-04: rules mining OOM next to the AtomFormer, 20 GB
  # each); two GPUs: the rules and the AtomFormer in parallel
  local par=""; [ "$g1" != "$g2" ] && par=1
  run "${ds}_rules" "$g1" --rule_lab -- $c --lab_mlp False --lab_fast True --lab_variants relaxed+exh_nn --lab_check True \
      --lab_heads "$rheads" --lab_tag "$tag" &
  [ -z "$par" ] && wait
  run "${ds}_former" "$g2" --rule_lab -- $c --lab_mlp_only True --lab_former factor --lab_heads $HEADS
  wait
  run "${ds}_sparse" "$g1" --sparse_rules -- $c --lab_former factor --sp_heads av:AV-Brake --sp_definitional exclude \
      --sp_rules "*_$tag" || return 1
  local why="--lab_former factor --we_dataset ${exp}_why --we_source $exp --we_rules *_$tag"
  run "${ds}_why_injected" "$g1" --why_eval -- $c $why --we_truth injected &
  [ -z "$par" ] && wait
  run "${ds}_why_butfor" "$g2" --why_eval -- $c $why --we_truth butfor &
  [ -z "$par" ] && wait
  run "${ds}_gen" "$g1" --generalize -- $c --lab_former factor --gen_rules "*_$tag"
  wait
}

echo "[bo] start ($(date '+%F %T'))"
[ -z "$ONLY" ] || [ "$ONLY" = l0s ] && one l0s sumo_ped_l0s "$OUT_ROOT/sumo_ped_l0s/box_preds/predicates_l0z_geosize.json" "$GA" "$GB" &
[ -z "$ONLY" ] || [ "$ONLY" = l1 ] && one l1 sumo_ped_l1 "$OUT_ROOT/sumo_ped_l1/box_preds/predicates_l1z_geosize.json" "$GC" "$GD" &
wait

OUT=$OUT_ROOT/sumo_ped_l1/sync/$(date '+%Y%m%d-%H%M%S')_bp_onset
mkdir -p "$OUT"
python3 scripts/unexplained_causes.py > logs/bo_unexplained.log 2>&1
U=$(grep -o "/storage-01/[^ ]*_unexplained_causes/summary.md" logs/bo_unexplained.log | tail -1)
python3 - "$OUT_ROOT" "$U" <<'PY' | tee "$OUT/summary.md"
import glob, json, os, re, sys
root, unexplained = sys.argv[1], sys.argv[2]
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
        return open(f"logs/bo_{name}.log").read()
    except OSError:
        return ""
def table(text, start):
    i = text.find(start)
    if i < 0:
        return []
    out = []
    for l in text[i:].splitlines():
        if not l.startswith("|"):
            break
        out.append(l)
    return out
hits = lambda cell: tuple(int(x) for x in re.search(r"\((\d+)/(\d+)\)", cell).groups())
# unified (no box predicates), unified_why 2026-12-04 17:08
REF = {"l0s": {"why": "injected rules 1.000 (35/35) / former 0.943; butfor all methods 0.906",
               "sparse": "9 rules, P 0.895, R 0.541"},
       "l1": {"why": "injected rules 0.984 (61/62) / former 0.903; butfor rules 0.835, former 0.848, lead_first 0.886; "
                     "lead causes (butfor, single): rules 24/35, former 27/35, lead_first 35/35",
              "sparse": "12 rules, P 0.855, R 0.567"}}
md = ["# Onsets of the distance box predicates: unified + geo/size box predicates + their onsets (L0s, L1)", ""]
for ds, exp in (("l0s", "sumo_ped_l0s"), ("l1", "sumo_ped_l1")):
    lab = os.path.join(root, exp, "rule_lab")
    uni = lambda f: "_dur_v1" in f and "xing_ped" in f and not re.search(r"_bp[a-z0-9]+?[0-9a-f]{6}", f)
    uo = lambda f: "_dur_v1" in f and "xing_ped" in f and re.search(r"_bp[a-z0-9]+?[0-9a-f]{6}o", f)
    r0, r1, m0, m1 = rules(lab, f"{ds}u"), rules(lab, f"{ds}uo"), former(lab, uni), former(lab, uo)
    md += [f"## {exp}", "", "| head (test AP) | rules unified | rules +bp onsets | former unified | former +bp onsets |",
           "|---|---|---|---|---|"]
    for h in ("av:AV-Brake", "av:AV-Stop", "av:AV-Mov"):
        md.append(f"| {h} | {f3(r0.get(h))} | {f3(r1.get(h))} | {f3(m0.get(h))} | {f3(m1.get(h))} |")
    line = re.findall(r"^\[Sparse\] av:AV-Brake:.*$", log(f"{ds}_sparse"), re.M)
    md += ["", f"Sparse AV-Brake, +bp onsets: {line[-1][len('[Sparse] '):] if line else 'missing'} "
               f"(unified: {REF[ds]['sparse']})", "", f"Unified reference: {REF[ds]['why']}"]
    for t in ("injected", "butfor"):
        text = log(f"{ds}_why_{t}")
        md += ["", f"### why_eval {t} (+bp onsets)", ""]
        main = table(text, "| method | top-1")
        md += main + [""] + table(text, "| method | lead") + [""]
        if not main:
            md.append(f"missing (logs/bo_{ds}_why_{t}.log)")
        elif t == "butfor":
            md += ["Lead causes (single cause minus single cause without a lead cause):", ""]
            for l in main[2:]:
                cells = [x.strip() for x in l.strip("|").split("|")]
                try:
                    (a, n), (b, m) = hits(cells[1]), hits(cells[3])
                    md.append(f"- {cells[0]}: {a - b}/{n - m}" + (f" = {(a - b) / (n - m):.3f}" if n > m else ""))
                except (AttributeError, IndexError):
                    pass
    g = re.findall(r"\[Gen\] (\S*generalize\.md)", log(f"{ds}_gen"))
    md += ["", "### Generalized rules (+bp onsets)", ""]
    if g and os.path.exists(g[-1]):
        text = open(g[-1]).read()
        md += table(text, "| head") + [""]
        i = text.find("### Selected generalized rules")
        md += [l for l in text[i:text.find("### Per sparse rule", i)].splitlines() if l.startswith("|")] if i >= 0 else []
    else:
        md.append(f"missing (logs/bo_{ds}_gen.log)")
    md.append("")
md += ["", "# Unexplained AV-Brake onsets by cause (column \"unified+bp onsets\")", ""]
if unexplained and os.path.exists(unexplained):
    text = open(unexplained).read()
    md.append(text[text.find("\n") + 1:])
else:
    md.append("unexplained_causes failed: logs/bo_unexplained.log")
print("\n".join(md))
PY
echo "[bo] all done ($(date '+%F %T')); summary: $OUT/summary.md"
