"""C1 faithfulness table (prim_rules --pr_faith, 2026-12-23; scripts/rpp_heads.sh FAITH=1) -> docs/paper/faith.md.

Per head and budget, each system's explanation of its own test alarms (first frame of an alarm episode):
  rules only  R alone or the ranked list, no timing corrector (budgets_list_pure): the stated rules decide
  R+T+list    + the timing corrector T (a GBM on context), the accuracy variant (budgets_list)
  GBM anchor  the fewest literals raising the GBM's alarm in >= 95 % of fit contexts (as Anchors; the strongest
              post-hoc explanation; capped at 30 literals); GBM occl@5: top 5 of leave-one-out occlusion
  random      random atoms of the model's vocabulary, same size (control)
Tests: suff ctx = share of held-out non-alarm contexts in which inserting the explanation raises the alarm; suff 0 = in
the empty scene; comp = falsifying it removes the alarm. Rules from --prefix runs (a QUICK run is enough: the rules do
not depend on the GBM), the GBM from --gbm_prefix runs (falls back to --prefix). Standard library only."""
import argparse
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "exp_roadpp", "output", "roadpp")
HEADS = ["AV-Stop", "AV-Mov", "Car:Stop", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft", "Car:Brake"]


def newest(pattern, tag):
    best = None
    for f in sorted(glob.glob(pattern)):        # (folders start with the time: the last match is the newest)
        with open(f) as fh:
            if f'"tag": "{tag}"' in fh.read(4000):
                best = f
    return json.load(open(best)) if best else None


def p(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def med(s):
    return "-" if not s or not s.get("n") else f"{s['median']:g}"


def anchor_size(G):
    if not G:
        return "-"
    if (G.get("anchor_fail") or 0) >= 0.5:
        return f">30 ({p(G.get('anchor_fail'))})"
    return f"{med(G.get('anchor_size'))} ({p(G.get('anchor_fail'))})"


def row_at(J, key, B, sub):
    for r in ((J or {}).get("timing") or {}).get(key) or []:
        if abs(float(r.get("budget", -1)) - B) < 1e-9:
            t = r.get(sub) or {}
            if "event_recall" in t:
                return f"{t['event_recall']:.2f} / {t['fa_per_min']:.2f}"
    return "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="rph_d3hpssofcnlrgqf-s211f0_", help="runs with the rules-only system")
    ap.add_argument("--gbm_prefix", default="rph_d3hpssofcnlrgf-s211f0_", help="runs with the GBM")
    ap.add_argument("--old_prefix", default="rph_d3hpssofcnlrg-s211f0_", help="the GBM on the old threshold grid")
    ap.add_argument("--exp", default="full")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "paper",
                                                  "faith.md"))
    a = ap.parse_args()
    pat = os.path.join(ROOT, a.exp, "sync", "*", "prim_rules.json")
    JR, JG, J0 = {}, {}, {}
    for h in HEADS:
        k = h.replace(":", "_")
        JG[h] = newest(pat, a.gbm_prefix + k)
        JR[h] = newest(pat, a.prefix + k) or JG[h]
        J0[h] = newest(pat, a.old_prefix + k)
    F = lambda J: ((J or {}).get("timing") or {}).get("faith") or {}
    Bs = sorted({b for h in HEADS for b in (F(JR[h]).get("budgets") or {})}, key=float, reverse=True)
    md = ["# C1 faithfulness: is the explanation the decision? (ROAD++, perception only, s211f0)", "",
          "Each system explains its own test alarms (first frame of an alarm episode; up to 200) at its val operating "
          "point of the budget. Size: median atoms. suff ctx: share of held-out contexts without an alarm in which "
          "inserting the explanation raises the alarm (is it the reason whatever else holds?); comp: falsifying it "
          "removes the alarm. Rules only = R alone or the ranked list (no timing corrector): sufficient by "
          "construction, the test checks it. R+T+list adds the timing corrector T (a GBM on context). GBM anchor: the "
          "fewest literals raising the alarm in >= 95 % of separate fit contexts (Anchors-style, capped at 30 "
          "literals; '>30 (share)': most alarms have no such anchor); occl@5: top 5 of leave-one-out occlusion.", "",
          f"Rules runs: `{a.prefix}*` (fallback `{a.gbm_prefix}*`); GBM runs: `{a.gbm_prefix}*`.", ""]
    for B in Bs:
        md += [f"## Budget {float(B):g} FA/min", "",
               "| head | rules only: alarms, size | suff ctx | comp | R+T+list: alarms (list / R+T) | suff ctx "
               "(list / R+T) | GBM: alarms | anchor size (fail) | anchor suff ctx | anchor comp | occl@5 suff ctx "
               "| random suff ctx R / G |", "|" + "---|" * 12]
        acc = {}
        for h in HEADS:
            res = (F(JR[h]).get("budgets") or {}).get(B) or {}
            G = ((F(JG[h]).get("budgets") or {}).get(B) or {}).get("gbm") or res.get("gbm") or {}
            R = res.get("rules") or {}
            Q = res.get("rules_pure") or {}
            if Q.get("same_as"):
                Q = R
            br = R.get("by_route") or {}
            rt = R.get("route") or {}
            nRT = rt.get("R+T", 0)
            if not (R or Q or G):
                continue
            md.append("| " + " | ".join([
                h, f"{Q.get('alarms', '-')}, {med(Q.get('size'))}", p(Q.get("suff_ctx")), p(Q.get("comp")),
                f"{R.get('alarms', '-')} ({rt.get('list', 0)} / {nRT})",
                f"{p((br.get('list') or {}).get('suff_ctx'))} / {p((br.get('R+T') or {}).get('suff_ctx'))}",
                str(G.get("alarms", "-")), anchor_size(G), p(G.get("anchor_suff_ctx")), p(G.get("anchor_comp")),
                p(G.get("loo5_suff_ctx")), f"{p(Q.get('rand_suff_ctx'))} / {p(G.get('rand_suff_ctx'))}"]) + " |")
            for k, v in (("q", Q.get("suff_ctx")), ("r", R.get("suff_ctx")), ("g", G.get("anchor_suff_ctx")),
                         ("o", G.get("loo5_suff_ctx")), ("qs", (Q.get("size") or {}).get("median"))):
                if v is not None:
                    acc.setdefault(k, []).append(v)
        mean = lambda k: (sum(acc[k]) / len(acc[k])) if acc.get(k) else None
        md += ["", f"Mean over heads, suff ctx: rules only {p(mean('q'))} (size {p(mean('qs'), 1)}), R+T+list "
                   f"{p(mean('r'))}, GBM anchor {p(mean('g'))}, GBM occl@5 {p(mean('o'))}.", ""]
    # the price of faithfulness: accuracy of the three systems
    md += ["## Accuracy: the price of faithfulness (recall / FA per min on test, val thresholds; frame AP)", "",
           "| head | rules only @.25 | R+T+list @.25 | GBM @.25 | rules only @1 | R+T+list @1 | GBM @1 | "
           "AP rules only | AP R+T+list | AP GBM |", "|---|---|---|---|---|---|---|---|---|---|"]
    for h in HEADS:
        J, Jg = JR[h], JG[h] or JR[h]
        if not J:
            continue
        fa = (J.get("timing") or {}).get("frame_ap") or {}
        fg = ((Jg or {}).get("timing") or {}).get("frame_ap") or {}
        md.append("| " + " | ".join([
            h, row_at(J, "budgets_list_pure", .25, "timed"), row_at(J, "budgets_list", .25, "timed"),
            row_at(Jg, "budgets", .25, "gbm_val"), row_at(J, "budgets_list_pure", 1.0, "timed"),
            row_at(J, "budgets_list", 1.0, "timed"), row_at(Jg, "budgets", 1.0, "gbm_val"),
            p(fa.get("rules_pure"), 3), p(fa.get("rules_list"), 3), p(fg.get("base"), 3)]) + " |")
    md.append("")
    # the GBM threshold grid (2026-12-23)
    md += ["## GBM threshold grid check (recall / FA per min on test; thresholds on val)", "",
           "Old grid: 120 linear quantiles to .9995; new: + 80 log-spaced tail quantiles + the 50 largest scores. Ties: "
           "distinct values among the top 1 % of the GBM's val scores / frames (max tie).", "",
           "| head | GBM @.25 old | GBM @.25 new | GBM @1 old | GBM @1 new | GBM top-1 % distinct / frames (max tie) |",
           "|---|---|---|---|---|---|"]
    for h in HEADS:
        if not J0[h] and not JG[h]:
            continue
        gv = ((JG[h] or {}).get("timing") or {}).get("gbm_val_scores") or {}
        md.append(f"| {h} | {row_at(J0[h], 'budgets', .25, 'gbm_val')} | {row_at(JG[h], 'budgets', .25, 'gbm_val')} | "
                  f"{row_at(J0[h], 'budgets', 1.0, 'gbm_val')} | {row_at(JG[h], 'budgets', 1.0, 'gbm_val')} | "
                  f"{gv.get('top1pct_unique', '-')} / {gv.get('top1pct', '-')} ({gv.get('top1pct_max_tie', '-')}) |")
    md.append("")
    ex = []
    for h in HEADS:
        res = (F(JR[h]).get("budgets") or {}).get("1.0") or {}
        Q = res.get("rules_pure") or {}
        if Q.get("same_as") or not Q:
            Q = res.get("rules") or {}
        for e in (Q.get("examples") or [])[:2]:
            ex.append(f"- {h} rules ({e['route']}, {'true' if e['true'] else 'false'} alarm): "
                      + " OR ".join(f"`{r}`" for r in e["rules"]))
        G = ((F(JG[h]).get("budgets") or {}).get("1.0") or {}).get("gbm") or {}
        for e in (G.get("examples") or [])[:1]:
            an = e.get("anchor") or []
            ex.append(f"- {h} GBM ({'true' if e['true'] else 'false'} alarm): anchor of {len(an)} literals `"
                      + " & ".join(an[:8]) + (" & ..." if len(an) > 8 else "") + "`; occlusion top 5 `"
                      + ", ".join(e.get("loo5") or []) + "`")
    if ex:
        md += ["## Examples (budget 1)", ""] + ex + [""]
    with open(a.out, "w") as fh:
        fh.write("\n".join(md))
    print(f"wrote {a.out} ({len(Bs)} budgets)")


if __name__ == "__main__":
    main()
