#!/usr/bin/env python3
"""(2026-12-22) Real to sim, step 1: is an atom the same thing on ROAD++ and on SUMO? Method-free: compares the atom
rates (prim_rules --pr_atom_rates; train split: rate in the head's positive rows / in the negative rows) of the ROAD++
reference runs (tag rph_d3hpssofcnlrq-s211f0_<head>) and the aligned SUMO runs (tag r2s_<exp>_<head>,
scripts/r2s_align.sh), per head and atom family, over the atoms the ROAD++ list rules use (top --top rules; bound
atoms veh.v:{...} are run-specific and counted apart) and over all shared atoms.

Per family: atoms used by the ROAD++ rules; share that hold at all on SUMO; median ratio SUMO / ROAD++ of the
negative-row rate (1 = as frequent); share of the ROAD++-informative atoms (lift = pos / neg rate >= 1.5) that also
point the same way on SUMO (lift > 1); Spearman correlation of the negative-row rates over all shared atoms.
Standard library only.
  python3 scripts/r2s_align_table.py [--exp sumo_ped_l2] [--out docs/paper/r2s_align.md]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "exp_roadpp", "output", "roadpp")
FAMILY = {"3D metric": ("hw", "v_obj", "acc", "dec", "z", "latm", "opening", "closing", "ttc", "lat_out", "lat_in",
                        "dist_steady", "in_lane", "out_lane", "left_of_me", "right_of_me", "speed", "v"),
          "2D box": ("h", "bottom", "off", "grows", "shrinks", "size_steady", "from_centre", "to_centre",
                     "lateral_steady", "tau", "tau_lat"),
          "heading": ("yaw_r", "yaw_l", "hd_opp", "hd_same", "hd_left", "hd_right")}


def family(atom):
    a = re.sub(r"@\[[^\]]*\)", "", atom.lstrip("!"))
    body = a.split(":", 1)[1] if ":" in a else a
    if body.startswith(("st_", "seq:", "ever:")):
        return "states"
    prim = re.split(r">=|<=|<|>", body)[0]
    for f, ps in FAMILY.items():
        if prim in ps:
            return f
    return "other"


def split_top(s):
    out, dep, cur, i = [], 0, "", 0
    while i < len(s):
        dep += (s[i] == "{") - (s[i] == "}")
        if dep == 0 and s.startswith(" & ", i):
            out.append(cur)
            cur, i = "", i + 3
            continue
        cur += s[i]
        i += 1
    return out + [cur]


def newest(pattern, tag):
    best = None
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            txt = fh.read(4000)                 # "tag" is among the first keys of prim_rules.json
        if f'"tag": "{tag}"' in txt:
            best = f
    return best


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="sumo_ped_l2")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="docs/paper/r2s_align.md")
    a = ap.parse_args()
    heads = ["AV-Stop", "AV-Mov", "Car_Stop", "Car_MovAway", "Car_MovTow", "Car_TurRht", "Car_TurLft", "Car_Brake"]
    L = [f"# Real to sim, step 1: atom alignment ROAD++ -> {a.exp} ({a.split} rates; atoms of the top {a.top} ROAD++ "
         "list rules)", "",
         "cells: atoms | hold on SUMO | median neg-rate ratio SUMO/ROAD++ | informative on ROAD++ (lift >= 1.5) -> "
         "same direction on SUMO | Spearman of the neg rates (all shared atoms of the family)", ""]
    fams = ["3D metric", "states", "2D box", "heading", "other"]
    L += ["| head | bound atoms | " + " | ".join(fams) + " |", "|---" * (len(fams) + 2) + "|"]
    tot = defaultdict(lambda: [0, 0, [], 0, 0])
    for h in heads:
        fr = newest(os.path.join(ROOT, "full", "sync", "*", "prim_rules.json"), f"rph_d3hpssofcnlrq-s211f0_{h}")
        fs = newest(os.path.join(ROOT, a.exp, "sync", "*", "prim_rules.json"), f"r2s_{a.exp}_{h}")
        if not fr or not fs:
            L.append(f"| {h} | missing ({'ROAD++' if not fr else ''} {'SUMO' if not fs else ''}) |" + " |" * len(fams))
            continue
        R, S = json.load(open(fr)), json.load(open(fs))
        rr = ((R.get("atom_rates") or {}).get(a.split) or {}).get("rates") or {}
        rs = ((S.get("atom_rates") or {}).get(a.split) or {}).get("rates") or {}
        used, bound = set(), 0
        for r in (R.get("rule_list") or {}).get("rules", [])[:a.top]:
            for lit in split_top(r["rule"]):
                lit = lit.strip().lstrip("!")
                if ".v:{" in lit:
                    bound += 1
                else:
                    used.add(lit)
        row = [h, str(bound)]
        for f in fams:
            at = [x for x in used if family(x) == f]
            hold = [x for x in at if rs.get(x, [0, 0])[0] + rs.get(x, [0, 0])[1] > 0]
            ratio = [rs[x][1] / rr[x][1] for x in hold if x in rr and rr[x][1] > 0]
            inf = [x for x in at if x in rr and rr[x][1] > 0 and rr[x][0] / rr[x][1] >= 1.5]
            same = [x for x in inf if x in rs and rs[x][1] > 0 and rs[x][0] / rs[x][1] > 1]
            sh = [x for x in rr if x in rs and family(x) == f and ".v:{" not in x]
            rho = spearman([rr[x][1] for x in sh], [rs[x][1] for x in sh])
            t = tot[f]
            t[0] += len(at); t[1] += len(hold); t[2] += ratio; t[3] += len(inf); t[4] += len(same)
            row.append(f"{len(at)} \\| {len(hold)} \\| {med(ratio):.2f} \\| {len(same)}/{len(inf)} \\| {rho:.2f}"
                       if at else f"– \\| – \\| – \\| – \\| {rho:.2f}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "All heads: " + "; ".join(
        f"{f}: {t[1]}/{t[0]} hold, ratio {med(t[2]):.2f}, same direction {t[4]}/{t[3]}" for f, t in tot.items() if t[0])]
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
