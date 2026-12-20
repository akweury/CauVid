"""(2026-12-20) ROAD++ search ablation: the rule search's pruning (strict dominance, representative seed slots,
children per parent) vs the detection result, 8 heads, per fold and pooled.

Per variant (rph_<setting>-s211f<k>_<head>, QUICK runs; baseline d3hpssofcnlq = the full method): the budget-matched
recall of R + T + list at 0.05 / 0.25 / 1 FA/min and the area over (0, 1] (mean over heads), the kept pool, |R|, the
list size and the search time (mean over heads), and the paired area difference to the baseline per fold.
Usage: python scripts/search_ablation_table.py [--folds 0] [--out docs/paper/search_ablation_roadpp.md]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadpp_det_table as T  # noqa: E402

VARIANTS = [("d3hpssofcnlq", "full: strict dominance + seed slots, 150 children"),
            ("d3hpssofcnlndq", "no dominance"),
            ("d3hpssofcnlnsq", "no seed slots"),
            ("d3hpssofcnlpbq", "plain beam (neither)"),
            ("d3hpssofcnlrdq", "relaxed dominance (0.95)"),
            ("d3hpssofcnlc40q", "full, 40 children"),
            ("d3hpssofcnlpbc40q", "plain beam, 40 children")]
BS = (0.05, 0.25, 1.0)


def sizes(sync, run):
    j = json.loads((Path(sync) / run["dir"] / "prim_rules.json").read_text())
    return (len(j.get("kept") or []), len(((j.get("timing") or {}).get("rules") or {}).get("R_rules") or []),
            (j.get("rule_list") or {}).get("n") or 0, (j.get("time_s") or {}).get("search") or 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--out", default="docs/paper/search_ablation_roadpp.md")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    R = {f: T.collect(a.sync, f"s211f{f}") for f in folds}
    md = [f"# ROAD++ search ablation (folds {a.folds}, 8 heads, R + T + list, perception only)", "",
          "Budget-matched test recall (mean over heads and folds); area = mean recall over FA in (0, 1]; d area = paired "
          "difference to the full method per fold; sizes and search time = mean per head.", "",
          "| variant | heads | " + " | ".join(f"@{b:g}" for b in BS) + " | area | d area per fold | kept | R | list | "
          "search s |", "|---|---|" + "---|" * (len(BS) + 6)]
    base = {}
    for s, name in VARIANTS:
        rows, d_f, sz, nh = [], [], [], 0
        for f in folds:
            per_h, per_hb = [], []
            for h in T.HEADS:
                r = R[f].get((h, s, "hgb"))
                if not r or not r["pts"]["list"]:
                    continue
                q = r["pts"]["list"]
                v = [T.matched(q, b) for b in BS] + [T.matched_auc(q)]
                rows.append(v)
                sz.append(sizes(a.sync, r))
                nh += 1
                b0 = R[f].get((h, VARIANTS[0][0], "hgb"))
                if b0 and b0["pts"]["list"]:
                    per_h.append(v[-1])
                    per_hb.append(T.matched_auc(b0["pts"]["list"]))
            if per_h:
                d_f.append(np.mean(per_h) - np.mean(per_hb))
        if not rows:
            md.append(f"| {name} | 0 |" + " - |" * (len(BS) + 6))
            continue
        m = np.mean(rows, 0)
        zs = np.mean(sz, 0)
        md.append(f"| {name} (`{s}`) | {nh} | " + " | ".join(f"{x:.3f}" for x in m[:-1]) + f" | {m[-1]:.3f} | "
                  + " ".join(f"{x:+.3f}" for x in d_f) + f" | {zs[0]:.0f} | {zs[1]:.0f} | {zs[2]:.0f} | {zs[3]:.0f} |")
        base[s] = m
    Path(a.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
