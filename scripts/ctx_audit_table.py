"""(2026-12-19, shortcut audit step 5 on ROAD++) Summary of prim_rules --pr_ctx_audit over heads and folds.

Per head the context literals (other agents, traffic lights) that R and the ranked list use most; per literal the
test onsets with / without it in the detection window and, at the budget-1 val thresholds, the recall of R + T + list
(rules), the GBM and the Transformer in both groups (counts summed over the folds found). A rule system that leans on
a context literal loses recall where it is absent; a true cause lowers the baselines too, so the flag compares the
gaps: candidate = rules' gap (with - without) exceeds the GBM's by >= --gap with >= --min_on onsets in each group.
The flag only nominates a literal for the intervention / query step; it decides nothing.
Usage: python scripts/ctx_audit_table.py [--setting d3hpssofcnlx] [--folds 0,1,2,3] [--out docs/paper/ctx_audit_roadpp.md]"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

HEADS = ["Car:Stop", "Car:Brake", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft", "AV-Stop", "AV-Mov"]


def runs(sync, setting, folds):
    """{(head, fold, model): ctx_audit dict}, the latest run per key (model hgb / former)."""
    out = {}
    for d in sorted(Path(sync).glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if not f.exists():
            continue
        try:
            j = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        m = re.match(r"rph_([a-z0-9]+)-s211f(\d)(_former)?_(.+)$", j.get("tag") or "")
        if not m or m.group(1) != setting or int(m.group(2)) not in folds:
            continue
        ca = (j.get("timing") or {}).get("ctx_audit")
        if ca:
            h = m.group(4).replace("_", ":", 1) if "_" in m.group(4) else m.group(4)
            out[(h, int(m.group(2)), "former" if m.group(3) else "hgb")] = ca
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--setting", default="d3hpssofcnlx")
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--top", type=int, default=8, help="literals per head")
    ap.add_argument("--gap", type=float, default=0.2)
    ap.add_argument("--min_on", type=int, default=10)
    ap.add_argument("--out", default="docs/paper/ctx_audit_roadpp.md")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    R = runs(a.sync, a.setting, folds)
    print(f"[ctx] runs found: {len(R)} ({sum(k[2] == 'hgb' for k in R)} hgb, {sum(k[2] == 'former' for k in R)} former)")
    md = [f"# Context (shortcut) audit, ROAD++ perception only, setting {a.setting}, folds {a.folds}", "",
          "Recall at the budget-1 val thresholds, test onsets without / with the literal in the detection window "
          "(summed over folds). Use = R rules x5 + admitted list rules, summed over folds; folds = folds whose R or "
          f"admitted list uses it. flag: rules' gap (with - without) exceeds the GBM's by >= {a.gap}, >= {a.min_on} "
          "onsets per group (a candidate for an intervention / query, not a verdict).", ""]
    n_flag = 0
    for h in HEADS:
        agg = defaultdict(lambda: defaultdict(float))
        for (hh, f, mdl), ca in R.items():
            if hh != h:
                continue
            for r in ca["literals"]:
                g = agg[r["literal"]]
                if mdl == "hgb":
                    g["use"] += 5 * r["in_R"] + r["in_list_b1"]
                    g["folds"] += bool(r["in_R"] or r["in_list_b1"])
                    for gn in ("without", "with"):
                        g[f"on_{gn}"] += r[f"onsets_{gn}"]
                        g[f"rules_{gn}"] += r[f"rules_recall_{gn}"] * r[f"onsets_{gn}"]
                        g[f"gbm_{gn}"] += r[f"base_recall_{gn}"] * r[f"onsets_{gn}"]
                        g[f"rfa_{gn}"] += r[f"rules_fa_{gn}"] * r[f"min_{gn}"]
                        g[f"min_{gn}"] += r[f"min_{gn}"]
                else:
                    for gn in ("without", "with"):
                        g[f"tf_on_{gn}"] += r[f"onsets_{gn}"]
                        g[f"tf_{gn}"] += r[f"base_recall_{gn}"] * r[f"onsets_{gn}"]
        if not agg:
            md += [f"## {h}", "", "(no runs)", ""]
            continue
        md += [f"## {h}", "", "| literal | use | folds | onsets w/o / with | rules w/o / with | GBM w/o / with | "
               "Tf w/o / with | rules FA/min w/o / with | flag |", "|---|---|---|---|---|---|---|---|---|"]
        top = sorted(agg.items(), key=lambda kv: -kv[1]["use"])[:a.top]
        for lit, g in top:
            r_w, r_o = g["rules_with"] / max(g["on_with"], 1), g["rules_without"] / max(g["on_without"], 1)
            b_w, b_o = g["gbm_with"] / max(g["on_with"], 1), g["gbm_without"] / max(g["on_without"], 1)
            t_w = g["tf_with"] / max(g["tf_on_with"], 1) if g["tf_on_with"] else None
            t_o = g["tf_without"] / max(g["tf_on_without"], 1) if g["tf_on_without"] else None
            fa_w = g["rfa_with"] / max(g["min_with"], 1e-9)
            fa_o = g["rfa_without"] / max(g["min_without"], 1e-9)
            flag = (min(g["on_with"], g["on_without"]) >= a.min_on and (r_w - r_o) - (b_w - b_o) >= a.gap)
            n_flag += flag
            tf_ = f"{t_o:.2f} / {t_w:.2f}" if t_o is not None and t_w is not None else "-"
            md.append(f"| `{lit}` | {g['use']:.0f} | {g['folds']:.0f} | {g['on_without']:.0f} / {g['on_with']:.0f} | "
                      f"{r_o:.2f} / {r_w:.2f} | {b_o:.2f} / {b_w:.2f} | {tf_} | {fa_o:.2f} / {fa_w:.2f} | "
                      f"{'**candidate**' if flag else ''} |")
        md.append("")
    md.insert(4, f"Candidates flagged: {n_flag}.")
    md.insert(5, "")
    Path(a.out).write_text("\n".join(md) + "\n")
    print(f"[ctx] {n_flag} candidates -> {a.out}")


if __name__ == "__main__":
    main()
