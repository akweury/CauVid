"""C1 faithfulness table (prim_rules --pr_faith, 2026-12-23; scripts/rpp_heads.sh FAITH=1) -> docs/paper/faith.md.

Per head and budget, each system's explanation of its own test alarms (first frame of an alarm episode):
  rules   the firing rules (list: the fewest whose score reaches tau; R + T: the R rules that armed the corrector)
  anchor  GBM, the fewest literals raising its alarm in >= 95 % of fit contexts (as Anchors; the strongest post-hoc)
  greedy  GBM, the fewest present atoms raising its alarm in the empty scene
  occl@k  GBM, the top k atoms of leave-one-out occlusion (the usual attribution), k = 3 and 5
  random  random atoms of the model's vocabulary, the rules' / greedy size (control)
Tests: suff 0 = the explanation alone (empty scene) raises the alarm; suff ctx = share of held-out non-alarm contexts in
which it raises the alarm; comp = falsifying it removes the alarm; del = the fewest atoms whose falsification removes it.
Only reads the synced run JSONs; standard library only."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="rph_d3hpssofcnlrgf-s211f0_")
    ap.add_argument("--old_prefix", default="rph_d3hpssofcnlrg-s211f0_", help="the same setting on the old GBM grid")
    ap.add_argument("--exp", default="full")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "paper",
                                                  "faith.md"))
    a = ap.parse_args()
    pat = os.path.join(ROOT, a.exp, "sync", "*", "prim_rules.json")
    runs, grid = {}, {}
    for h in HEADS:
        J = newest(pat, a.prefix + h.replace(":", "_"))
        runs[h] = ((J.get("timing") or {}).get("faith")) if J else None
        J0 = newest(pat, a.old_prefix + h.replace(":", "_"))
        grid[h] = (J0, J)
    md = ["# C1 faithfulness: is the explanation the decision? (ROAD++, perception only, s211f0)", "",
          "Each system explains its own test alarms (first frame of an alarm episode; up to 200 per system) at its val "
          "operating point of the budget. Size: median atoms. suff 0: the explanation alone (empty scene) raises the "
          "alarm; suff ctx: share of held-out contexts without an alarm in which inserting it raises the alarm; comp: "
          "falsifying it removes the alarm; del: median fewest atoms whose falsification removes it (greedy). Rules: "
          "the firing rules (list alarms are sufficient in every context by construction; R + T alarms depend on the "
          "corrector). GBM anchor: the fewest literals raising the alarm in >= 95 % of separate fit contexts (the "
          "strongest post-hoc explanation); occl@k: top k of leave-one-out occlusion.", ""]
    missing = [h for h, F in runs.items() if not F or "budgets" not in F]
    if missing:
        md += [f"Missing (no run or no --pr_faith report): {', '.join(missing)}", ""]
    Bs = sorted({b for F in runs.values() if F and "budgets" in F for b in F["budgets"]}, key=float, reverse=True)
    for B in Bs:
        md += [f"## Budget {float(B):g} FA/min", "",
               "| head | alarms R / G | rules: size | suff 0 | suff ctx | comp (all routes) | del | routes list / R+T "
               "| GBM anchor: size (fail) | suff 0 | suff ctx | comp | GBM greedy: size | suff ctx | comp | del "
               "| occl@3 suff ctx / comp | occl@5 suff ctx / comp | random suff ctx R / G |",
               "|" + "---|" * 19]
        acc = {}
        for h in HEADS:
            F = runs.get(h)
            res = ((F or {}).get("budgets") or {}).get(B)
            if not res:
                continue
            R, G = res.get("rules") or {}, res.get("gbm") or {}
            rt = R.get("route") or {}
            row = [h, f"{R.get('alarms', '-')} / {G.get('alarms', '-')}",
                   med(R.get("size")), p(R.get("suff_null")), p(R.get("suff_ctx")),
                   f"{p(R.get('comp'))} ({p(R.get('comp_all'))})", med(R.get("min_comp")),
                   f"{rt.get('list', 0)} / {rt.get('R+T', 0) + rt.get('R', 0)}",
                   f"{med(G.get('anchor_size'))} ({p(G.get('anchor_fail'))})", p(G.get("anchor_suff_null")),
                   p(G.get("anchor_suff_ctx")), p(G.get("anchor_comp")),
                   med(G.get("size")), p(G.get("suff_ctx")), p(G.get("comp")), med(G.get("min_comp")),
                   f"{p(G.get('loo3_suff_ctx'))} / {p(G.get('loo3_comp'))}",
                   f"{p(G.get('loo5_suff_ctx'))} / {p(G.get('loo5_comp'))}",
                   f"{p(R.get('rand_suff_ctx'))} / {p(G.get('rand_suff_ctx'))}"]
            md.append("| " + " | ".join(row) + " |")
            for k, v in (("r_suff_ctx", R.get("suff_ctx")), ("r_comp", R.get("comp")),
                         ("g_suff_ctx", G.get("anchor_suff_ctx")), ("g_comp", G.get("anchor_comp")),
                         ("r_size", (R.get("size") or {}).get("median")),
                         ("g_size", (G.get("anchor_size") or {}).get("median"))):
                if v is not None:
                    acc.setdefault(k, []).append(v)
        mean = lambda k: (sum(acc[k]) / len(acc[k])) if acc.get(k) else None
        md += ["", f"Mean over heads: rules size {p(mean('r_size'), 1)}, suff ctx {p(mean('r_suff_ctx'))}, comp "
                   f"{p(mean('r_comp'))}; GBM anchor size {p(mean('g_size'), 1)}, suff ctx {p(mean('g_suff_ctx'))}, "
                   f"comp {p(mean('g_comp'))}.", ""]
        md += ["By route (rules) and by alarm kind (true / false):", "",
               "| head | list: n, suff ctx, comp | R+T: n, suff ctx, comp | rules true / false: suff ctx | "
               "GBM anchor true / false: suff ctx |", "|---|---|---|---|---|"]
        for h in HEADS:
            res = (((runs.get(h) or {}).get("budgets") or {}).get(B)) or {}
            R, G = res.get("rules") or {}, res.get("gbm") or {}
            if not R and not G:
                continue
            br = R.get("by_route") or {}
            cell = lambda d: f"{d.get('alarms', 0)}, {p(d.get('suff_ctx'))}, {p(d.get('comp'))}" if d else "-"
            bt, gt = R.get("by_true") or {}, G.get("by_true") or {}
            md.append(f"| {h} | {cell(br.get('list'))} | {cell(br.get('R+T') or br.get('R'))} | "
                      f"{p((bt.get('True') or {}).get('suff_ctx'))} / {p((bt.get('False') or {}).get('suff_ctx'))} | "
                      f"{p((gt.get('True') or {}).get('anchor_suff_ctx'))} / "
                      f"{p((gt.get('False') or {}).get('anchor_suff_ctx'))} |")
        md.append("")
    ex = []
    for h in HEADS:
        res = (((runs.get(h) or {}).get("budgets") or {}).get("1.0")) or {}
        for e in ((res.get("rules") or {}).get("examples") or [])[:2]:
            ex.append(f"- {h} rules ({e['route']}, {'true' if e['true'] else 'false'} alarm): "
                      + " OR ".join(f"`{r}`" for r in e["rules"]))
        for e in ((res.get("gbm") or {}).get("examples") or [])[:2]:
            ex.append(f"- {h} GBM ({'true' if e['true'] else 'false'} alarm): anchor `{' & '.join(e.get('anchor') or [])}`"
                      f"; occlusion top 5 `{', '.join(e.get('loo5') or [])}`")
    if ex:
        md += ["## Examples (budget 1)", ""] + ex + [""]
    # the GBM threshold grid (2026-12-23): strict-budget rows on the old grid vs the new one, the rules' list rows
    def cell(J, B, key):
        for r in ((J or {}).get("timing") or {}).get("budgets_list" if key == "list" else "budgets") or []:
            if abs(float(r.get("budget", -1)) - B) < 1e-9:
                t = r.get("timed" if key == "list" else "gbm_val") or {}
                if "event_recall" in t:
                    return f"{t['event_recall']:.2f} / {t['fa_per_min']:.2f}"
        return "-"
    md += ["## GBM threshold grid check (recall / FA per min on test; thresholds on val)", "",
           "Old grid: 120 linear quantiles to .9995; new: + 80 log-spaced tail quantiles + the 50 largest scores. "
           "Ties: distinct values among the top 1 % of the GBM's val scores / frames (max tie).", "",
           "| head | GBM @.25 old | GBM @.25 new | rules list @.25 | GBM @1 old | GBM @1 new | rules list @1 | "
           "GBM top-1 % distinct / frames (max tie) |", "|---|---|---|---|---|---|---|---|"]
    for h in HEADS:
        J0, J1 = grid[h]
        if not J0 and not J1:
            continue
        gv = ((J1 or {}).get("timing") or {}).get("gbm_val_scores") or {}
        md.append(f"| {h} | {cell(J0, .25, 'gbm')} | {cell(J1, .25, 'gbm')} | {cell(J1 or J0, .25, 'list')} | "
                  f"{cell(J0, 1.0, 'gbm')} | {cell(J1, 1.0, 'gbm')} | {cell(J1 or J0, 1.0, 'list')} | "
                  f"{gv.get('top1pct_unique', '-')} / {gv.get('top1pct', '-')} ({gv.get('top1pct_max_tie', '-')}) |")
    md.append("")
    with open(a.out, "w") as fh:
        fh.write("\n".join(md))
    print(f"wrote {a.out} ({len(Bs)} budgets, {len(HEADS) - len(missing)} heads)")


if __name__ == "__main__":
    main()
