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

VARIANTS = [("d3hpssofcnlq", "base"), ("d3hpssofcnlabq", "v1, list cover"), ("d3hpssofcnlabaq", "v1, list all"),
            ("d3hpssofcnlab2q", "v2 coherent, list cover"), ("d3hpssofcnlab2aq", "v2 coherent, list all")]
DETAIL = "d3hpssofcnlab2q"


def sizes(sync, run):
    j = json.loads((Path(sync) / run["dir"] / "prim_rules.json").read_text())
    ab = j.get("abstract")
    if ab:
        b = ab["before"]
        rd = ab.get("readability") or {}
        return {"R": ab["R"], "list": ab["list"], "lits": ab["R_literals"] + ab["list_literals"], "rd": rd,
                "named": ab.get("named") or {},
                "preds": ab["predicates"], "before": (b["R"], b["list"], b["R_literals"] + b["list_literals"]),
                "R_rules": ab.get("R_rules") or [], "pred_list": ab.get("predicates_list") or []}
    rl = (j.get("rule_list") or {}).get("rules") or []
    R = ((j.get("timing") or {}).get("rules") or {}).get("R_rules") or []
    return {"R": len(R), "list": len(rl), "lits": None, "preds": 0, "before": None, "R_rules": R, "pred_list": [],
            "rd": {}, "named": {}}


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
          "size = atoms of the model, each predicate defined once (concepts: variants of one stem count once); expl = "
          "atoms (concepts) of the smallest rule explaining a selection onset; reuse = predicates used by >= 2 rules / "
          "all; coh = coherent predicates (one subject, <= 3 stems).", "",
          "| head | variant | R | list | lits | preds | size | expl | reuse | coh | @0.25 | @1 | area | AP |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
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
            mean[s].append(v + (z["R"] + z["list"], h))
            lits = f"{z['before'][2]} -> {z['lits']}" if z["before"] else "-"
            rd = z["rd"]
            size = (f"{rd['size_before']} -> {rd['size_after']} ({rd.get('concepts_after', '-')})" if rd else "-")
            ex = (f"{rd['explanation_atoms_before']:.1f} -> {rd['explanation_atoms_after']:.1f} "
                  f"({rd.get('explanation_concepts_after') or 0:.1f})" if rd and rd.get("explanation_atoms_after") else "-")
            ru = f"{rd['predicates_reused']}/{rd['predicates']}" if rd else "-"
            co = f"{rd['predicates_coherent']}/{rd['predicates']}" if rd else "-"
            md.append(f"| {h} | {nm} | {z['R']} | {z['list']} | {lits} | {z['preds']} | {size} | {ex} | {ru} | {co} | "
                      + " | ".join("-" if x is None else f"{x:.3f}" for x in v) + " |")
            if s == DETAIL and z["named"]:
                nm_ = z["named"]
                detail += [f"### {h}", "", "R':", ""] + [f"- {t}  (P {p:.2f})" for t, p in nm_.get("R", [])] \
                    + ["", "motifs:", ""] + [f"- {d['name']} ({d['uses']}) = {d['definition']}" for d in nm_.get("motifs", [])] \
                    + ["", "predicates:", ""] + [f"- {d['name']} ({d['uses']} uses) = {d['definition']}"
                                                 for d in nm_.get("predicates", [])[:20]] + [""]
    md += ["", "Paired means (the heads every variant with runs has):", "",
           "| variant | heads | rules | @0.25 | @1 | area | AP |", "|---|---|---|---|---|---|---|"]
    have = [s for s, _n in VARIANTS if mean[s]]
    common = set.intersection(*[{x[5] for x in mean[s] if None not in x} for s in have]) if have else set()
    for s, nm in VARIANTS:
        v = [x for x in mean[s] if None not in x and x[5] in common]
        if v:
            md.append(f"| {nm} | {len(v)} | {sum(x[4] for x in v) / len(v):.0f} | "
                      + " | ".join(f"{sum(x[i] for x in v) / len(v):.3f}" for i in range(4)) + " |")
    md += ["", "## Abstract models (v2, list cover)", ""] + detail
    Path(a.out).write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))
    print(f"[abstract_table] -> {a.out}")


if __name__ == "__main__":
    main()
