"""(2026-12-22) ROAD++ interpretability: the model before / after predicate invention (prim_rules --pr_abstract).
Per head (fold k, QUICK runs): rules (R + list), literals, invented predicates, and the budget-matched recall of
R + T + list at 0.25 / 1 FA/min, the area over (0, 1] and the list frame AP - base d3hpssofcnlq vs d3hpssofcnlabq
(list by cover) and d3hpssofcnlabaq (all abstract rules).
Usage: python scripts/abstract_table.py [--fold 0] [--out docs/paper/abstract_roadpp.md]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadpp_det_table as T  # noqa: E402

VARIANTS = [("d3hpssofcnlq", "base"), ("d3hpssofcnlabq", "abstract, list cover"), ("d3hpssofcnlabaq", "abstract, list all")]


def sizes(sync, run):
    j = json.loads((Path(sync) / run["dir"] / "prim_rules.json").read_text())
    ab = j.get("abstract")
    if ab:
        b = ab["before"]
        return {"R": ab["R"], "list": ab["list"], "lits": ab["R_literals"] + ab["list_literals"],
                "preds": ab["predicates"], "before": (b["R"], b["list"], b["R_literals"] + b["list_literals"]),
                "R_rules": ab.get("R_rules") or [], "pred_list": ab.get("predicates_list") or []}
    rl = (j.get("rule_list") or {}).get("rules") or []
    R = ((j.get("timing") or {}).get("rules") or {}).get("R_rules") or []
    return {"R": len(R), "list": len(rl), "lits": None, "preds": 0, "before": None, "R_rules": R, "pred_list": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default="docs/paper/abstract_roadpp.md")
    a = ap.parse_args()
    R = T.collect(a.sync, f"s211f{a.fold}")
    md = [f"# ROAD++ predicate invention for readability (fold {a.fold}, R + T + list, perception only, QUICK runs)", "",
          "rules = R + list; lits = literals of all rules (before -> after); preds = invented predicates (ORs of >= 2 "
          "atoms) in the final model; recall = budget-matched test recall; area over FA/min (0, 1]; AP = list frame AP.",
          "", "| head | variant | R | list | lits | preds | @0.25 | @1 | area | AP |", "|---|---|---|---|---|---|---|---|---|---|"]
    mean = {s: [] for s, _n in VARIANTS}
    detail = []
    for h in T.HEADS:
        for s, nm in VARIANTS:
            r = R.get((h, s, "hgb"))
            if r is None:
                continue
            z = sizes(a.sync, r)
            q = r["pts"]["list"]
            v = (T.matched(q, 0.25), T.matched(q, 1.0), T.matched_auc(q), r["fap"].get("rules_list"))
            mean[s].append(v + (z["R"] + z["list"],))
            lits = f"{z['before'][2]} -> {z['lits']}" if z["before"] else "-"
            md.append(f"| {h} | {nm} | {z['R']} | {z['list']} | {lits} | {z['preds']} | "
                      + " | ".join("-" if x is None else f"{x:.3f}" for x in v) + " |")
            if z["pred_list"] and s == "d3hpssofcnlabq":
                detail += [f"### {h}", "", "R':", ""] + [f"- {t}" for t in z["R_rules"]] + ["", "predicates (uses):", ""] \
                    + [f"- ({p['uses']}) {p['predicate']}" for p in z["pred_list"][:12]] + [""]
    md += ["", "| variant | heads | rules | @0.25 | @1 | area | AP |", "|---|---|---|---|---|---|---|"]
    for s, nm in VARIANTS:
        v = [x for x in mean[s] if None not in x]
        if v:
            md.append(f"| {nm} | {len(v)} | {sum(x[4] for x in v) / len(v):.0f} | "
                      + " | ".join(f"{sum(x[i] for x in v) / len(v):.3f}" for i in range(4)) + " |")
    md += ["", "## Abstract models (list cover)", ""] + detail
    Path(a.out).write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))
    print(f"[abstract_table] -> {a.out}")


if __name__ == "__main__":
    main()
