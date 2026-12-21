#!/usr/bin/env python3
"""(2026-12-21, direction 1) Who finds the shortcut: the rules (audit -> do-pairs -> ban) vs the black box (grouped
permutation importance -> do-pairs on its top agent class -> the same verification and ban), with the same k = 2
do-pairs. Reads the conf_noise summaries (scripts/int_chain.sh runs frozen / noint / gdata / gban / gbb / fplain / fbb,
optionally with INT_SEED -> suffix _s<seed>) of each benchmark and prints, per environment and eps, on the FLIPPED test
at --budget FA/min (val thresholds): event precision / recall / FA/min of
  rules (ours)        frozen: R + timing corrector after the audit-requested interventions
  rules no-int        noint
  GBM                 the plain GBM (frozen run's baseline: no intervention information)
  GBM + data          gdata: the do-pair arms as training rows
  GBM + own discovery gbb: the GBM picks the class to intervene on (rank of the distractor class among the agent
                      classes by permutation importance; the ban only if it picks it)
  Transformer (+ own) fplain / fbb
plus who requested do(distractor class): the rules' audit (targets) and the black box (its ranking). GBM + our ban
(gban) is shown separately: it uses the rules' finding, not a baseline. Seeds: mean over the seeds found (n shown).
Standard library only.
  python3 scripts/bb_table.py [--budget 0.25] [--out docs/paper/bb_discover.md]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "exp_roadpp", "output", "roadpp")
ENVS = [("V1 truck", "sumo_confv_"), ("V1g close lead", "sumo_confg_"), ("V2 red light", "sumo_conftl_"),
        ("E1 yield", "sumo_conf2_"), ("B1b crossing", "sumo_confpw_")]
RUNS = [("frozen", "rules (ours)", "timed"), ("noint", "rules no-int", "timed"), ("frozen", "GBM", "gbm_val"),
        ("gdata", "GBM + do data", "gbm_val"), ("gbb", "GBM + own discovery", "gbm_val"),
        ("fplain", "Transformer", "gbm_val"), ("fbb", "Transformer + own discovery", "gbm_val"),
        ("gban", "(GBM + our ban)", "gbm_val")]
DIR_RE = re.compile(r"_conf_noise_([a-z]+)(?:_s(\d+))?$")


def latest_dirs(exp):
    """{(run, seed): newest summary dir} of one exp."""
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, exp, "sync", "*_conf_noise_*"))):
        m = DIR_RE.search(d)
        if m:
            out[(m.group(1), m.group(2) or "-")] = d      # sorted by time: the newest wins
    return out


def load(d, exp, eps):
    f = os.path.join(d, f"prim_rules_{exp}_flip_n{eps}.json")
    return json.load(open(f)) if os.path.isfile(f) else None


def at_budget(J, key, budget):
    for b in ((J or {}).get("timing") or {}).get("budgets") or []:
        if abs(float(b.get("budget", -1)) - budget) < 1e-9:
            t = b.get(key) or {}
            if "event_recall" in t:
                return t.get("event_precision"), t.get("event_recall"), t.get("fa_per_min")
    return None


def mean_cells(cells):
    cells = [c for c in cells if c is not None]
    if not cells:
        return "–"
    m = [sum(c[i] for c in cells) / len(cells) for i in range(3)]
    return f"{m[0]:.2f} / {m[1]:.2f} / {m[2]:.2f}" + (f" (n {len(cells)})" if len(cells) > 1 else "")


def who(J, kind):
    ir = (J or {}).get("int_request") or {}
    if not ir:
        return "–"
    if kind == "bb":
        if "bb" not in ir:
            return "–"
        rk = ", ".join(f"{r['group']} {r['perm_drop']:+.3f}" for r in ir["bb"]["ranking"] if r["agent"])
        return f"rank {ir.get('class_rank')} ({'runs' if ir.get('run') else 'missed'}; {rk})"
    if "bb" in ir:
        return "–"
    return f"{'requests' if ir.get('run') else 'no request'} {','.join(ir.get('targets') or []) or '-'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument("--rhos", default="100 90")
    ap.add_argument("--noises", default="0 0.1 0.3")
    ap.add_argument("--out", default="docs/paper/bb_discover.md")
    a = ap.parse_args()
    L = [f"# Who finds the shortcut: rules vs black box + permutation importance (flipped test @ {a.budget} FA/min, "
         "event P / R / FA/min, val thresholds)", "",
         "Same k = 2 do-pairs on the distractor's class for everyone; 'own discovery' = the black box intervenes only "
         "if the distractor's class is its top agent class by grouped permutation importance on val, then the same "
         "verification + ban. (GBM + our ban) uses the rules' finding: not a baseline. n = intervention seeds.", ""]
    for env, pre in ENVS:
        for rho in a.rhos.split():
            exp = pre + rho
            dirs = latest_dirs(exp)
            if not dirs:
                continue
            L += [f"## {env}, rho {rho} ({exp})", "",
                  "| eps | " + " | ".join(lbl for _r, lbl, _k in RUNS) + " | rules request | GBM discovery |",
                  "|---" * (len(RUNS) + 3) + "|"]
            for eps in a.noises.split():
                row = [eps]
                for run, _lbl, key in RUNS:
                    cells = [at_budget(load(d, exp, eps), key, a.budget) for (r, _s), d in dirs.items() if r == run]
                    row.append(mean_cells(cells))
                fz = [load(d, exp, eps) for (r, _s), d in sorted(dirs.items()) if r == "frozen"]
                gb = [load(d, exp, eps) for (r, _s), d in sorted(dirs.items()) if r == "gbb"]
                row.append("; ".join(who(J, "rules") for J in fz if J) or "–")
                row.append("; ".join(who(J, "bb") for J in gb if J) or "–")
                L.append("| " + " | ".join(row) + " |")
            L.append("")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
