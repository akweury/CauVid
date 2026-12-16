"""(2026-12-16) ROAD++ alarm-window and detection tables (docs/paper/tab_roadpp_det.tex), rebuilt from the synced runs
whenever new ones arrive:
  Table "window"  (experiment 1, why not forecast): mean over the heads of recall at 0.25 / 1 FA/min and frame AP per
                  alarm window - forecast [o-4 s, o-2 s) (setting f3), anticipate [o-2 s, o) (3), detect [o, o+2 s) (d3)
                  - for rules (R + timing corrector), GBM and Transformer;
  Table "detect"  (experiment 2, detection of the current state, +3D): per head.
Runs are found by their --pr_tag rph_<setting>[_former]_<head> (scripts/rpp_heads.sh); the anticipation runs of
2026-12-15 have no tag (LEGACY). Per (head, setting, model) the latest run wins. Thresholds: chosen on val
(timing.budgets: timed = rules, gbm_val = the baseline model of the run), metrics on test.
  python scripts/roadpp_det_table.py [--sync <dir>] [--tex docs/paper/tab_roadpp_det.tex]
"""
import argparse
import glob
import json
import re
from pathlib import Path

HEADS = ["Car:Stop", "Car:Brake", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft", "Car:IncatRht",
         "Ped:Xing", "Ped:Mov", "Ped:MovTow", "Ped:Wait2X", "AV-Stop", "AV-Mov"]
WINDOWS = [("f3", r"forecast\\$[o{-}4, o{-}2)$\,s"), ("3", r"anticipate\\$[o{-}2, o)$\,s"),
           ("d3", r"detect\\$[o, o{+}2)$\,s")]
MODELS = [("rules", "rules"), ("hgb", "GBM"), ("former", "Transformer")]
BUDGETS = (0.25, 1.0)
OVER = 1.5                  # test FA above OVER x budget: the val threshold did not transfer (marked)
LEGACY = {                  # (head, setting) -> run dir: the 2026-12-15 rpp_heads runs (rules + GBM, no tag)
    ("AV-Mov", "3"): "20261215-164920_prim_rules_w20", ("AV-Mov", "b"): "20261215-165719_prim_rules_w20",
    ("AV-Stop", "3"): "20261215-151448_prim_rules_w20", ("AV-Stop", "b"): "20261215-113349_prim_rules_w20",
    ("Car:Brake", "3"): "20261215-165412_prim_rules_w20_ag", ("Car:Brake", "b"): "20261215-164542_prim_rules_w20_ag",
    ("Car:IncatRht", "3"): "20261215-173029_prim_rules_w20_ag",
    ("Car:IncatRht", "b"): "20261215-172754_prim_rules_w20_ag",
    ("Car:MovAway", "3"): "20261215-165140_prim_rules_w20_ag",
    ("Car:MovAway", "b"): "20261215-165157_prim_rules_w20_ag",
    ("Car:MovTow", "3"): "20261215-172322_prim_rules_w20_ag", ("Car:MovTow", "b"): "20261215-171934_prim_rules_w20_ag",
    ("Car:Stop", "3"): "20261215-152525_prim_rules_w20_ag", ("Car:Stop", "b"): "20261215-112703_prim_rules_w20_ag",
    ("Car:TurRht", "3"): "20261215-173411_prim_rules_w20_ag", ("Car:TurRht", "b"): "20261215-172627_prim_rules_w20_ag",
    ("Ped:MovTow", "3"): "20261215-174319_prim_rules_w20_ag", ("Ped:MovTow", "b"): "20261215-174323_prim_rules_w20_ag",
    ("Ped:Mov", "3"): "20261215-171402_prim_rules_w20_ag", ("Ped:Mov", "b"): "20261215-170852_prim_rules_w20_ag",
    ("Ped:Wait2X", "3"): "20261215-173332_prim_rules_w20_ag", ("Ped:Wait2X", "b"): "20261215-173109_prim_rules_w20_ag",
    ("Ped:Xing", "3"): "20261215-171359_prim_rules_w20_ag", ("Ped:Xing", "b"): "20261215-171036_prim_rules_w20_ag",
}


def read_run(d):
    """One run -> {head, test onsets, rules: {budget: (recall, fa)}, base: {...}, ap_rules, ap_base, n_rules}."""
    j = json.loads((d / "prim_rules.json").read_text())
    md = (d / "prim_rules.md").read_text()
    m = re.search(r"onsets with rows train (\d+), val (\d+), test (\d+)", md)
    tb = {r["budget"]: r for r in ((j.get("timing") or {}).get("budgets") or [])}
    out = {"dir": d.name, "test_onsets": int(m.group(3)) if m else None, "ap_rules": j.get("ap_rules"),
           "ap_base": j.get("ap_gbm"), "n_rules": len(((j.get("timing") or {}).get("rules") or {}).get("R_rules") or []),
           "rules": {}, "base": {}}
    for B in BUDGETS:
        r = tb.get(B) or {}
        t, g = r.get("timed"), r.get("gbm_val")
        out["rules"][B] = (t.get("event_recall") or 0.0, t.get("fa_per_min") or 0.0) if t else None
        out["base"][B] = (g.get("event_recall") or 0.0, g.get("fa_per_min") or 0.0) if g else None
    return out


def collect(sync, split=""):
    """{(head, setting, model): run} - model hgb (rules + GBM) or former (rules + Transformer); split: the runs of one
    SPLIT_TAG (rph_<setting>-<split>_...; "" = the default split 556 / 119 / 119)."""
    found = {}
    for d in sorted(Path(sync).glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if not f.exists():
            continue
        tag = (json.loads(f.read_text()).get("tag") or "")
        m = re.match(r"rph_([a-z0-9]+)(?:-([a-z0-9]+))?(_former)?_(.+)$", tag)
        if not m or (m.group(2) or "") != split:
            continue
        s, _sp, fo, h = m.groups()
        h = h.replace("_", ":", 1) if "_" in h else h
        found[(h, s, "former" if fo else "hgb")] = d          # (sorted by time: the latest wins)
    for (h, s), name in (LEGACY.items() if not split else ()):
        if (h, s, "hgb") not in found and (Path(sync) / name).exists():
            found[(h, s, "hgb")] = Path(sync) / name
    return {k: read_run(v) for k, v in found.items()}


def cell(runs, h, s, model, metric):
    """(value, fa) of one model on one head / setting; metric = budget (recall) or 'ap'. None: not run."""
    hg, fo = runs.get((h, s, "hgb")), runs.get((h, s, "former"))
    if model == "rules":
        r = hg or fo
        if r is None:
            return None
        if metric == "ap":
            return (r["ap_rules"], None)
        return r["rules"][metric] or (0.0, 0.0)             # no rule passed val: no alarm
    r = hg if model == "hgb" else fo
    if r is None:
        return None
    if metric == "ap":
        return (r["ap_base"], None)
    return r["base"][metric] or (0.0, 0.0)


def shade(v):
    return f"\\cellcolor{{blue!{round(max(0.0, min(v, 1.0)) * 60)}}}"


def window_table(runs):
    """Experiment 1: rows = metric blocks x models, columns = alarm windows; mean over the heads run so far."""
    n_all = len(HEADS)
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}",
         r"\begin{tabular}{l ccc}", r"\toprule",
         "model & " + " & ".join(r"\shortstack{" + t + "}" for _, t in WINDOWS) + r" \\", r"\midrule"]
    over = {}
    for metric, title in [(0.25, "recall at 0.25 FA/min"), (1.0, "recall at 1 FA/min"), ("ap", "frame AP")]:
        L.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{title}}}}} \\")
        for model, mname in MODELS:
            cells = []
            for s, _ in WINDOWS:
                vals = [cell(runs, h, s, model, metric) for h in HEADS]
                got = [v for v in vals if v is not None and v[0] is not None]
                if not got:
                    cells.append("pending")
                    continue
                if metric != "ap":
                    n_over = sum(v[1] > OVER * metric for v in got)
                    if n_over:
                        over[(mname, s, metric)] = n_over
                m = sum(v[0] for v in got) / len(got)
                sup = "" if len(got) == n_all else f"$^{{{len(got)}}}$"
                cells.append(shade(m) + f"{m:.2f}" + sup)
            L.append(f"{mname} & " + " & ".join(cells) + r" \\")
        if metric != "ap":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    wname = {s: t.split("\\\\")[0] for s, t in WINDOWS}
    ov = "; ".join(f"{m} {wname[s]} @{b:g}: {n}" for (m, s, b), n in sorted(over.items())) or "none"
    L.append(r"\caption{\textbf{ROAD++, why not forecast: what the models detect per alarm window} (+3D). An onset $o$ "
             r"is detected by an alarm in the window (+3D without the orientation states, in every window); mean over the " + str(n_all) + r" heads (" + ", ".join(HEADS) +
             r"; superscript: heads run so far). Thresholds on val, metrics on test; rules = R + timing corrector. "
             r"Same inputs in every window; detect: the target's own action labels are not inputs. Heads whose test "
             r"FA exceeds " + f"{OVER:g}" + r"$\times$ the budget: " + ov + r".}")
    L += [r"\label{tab:roadpp-window}", r"\end{table}"]
    return L


def detect_table(runs, s="d3h", s_boxes="db"):
    """Experiment 2: detection of the current state per head (+3D), a mean row, and the boxes-only mean."""
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l rr ccc ccc ccc}", r"\toprule",
         r" & & & \multicolumn{3}{c}{recall at 0.25 FA/min} & \multicolumn{3}{c}{recall at 1 FA/min} & "
         r"\multicolumn{3}{c}{frame AP} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
         r"head & onsets & rules & " + " & ".join(["rules & GBM & Transf."] * 3) + r" \\", r"\midrule"]
    sums = {}
    for h in HEADS:
        r0 = runs.get((h, s, "hgb")) or runs.get((h, s, "former"))
        if r0 is None:
            continue
        row = [h, str(r0["test_onsets"] or "?"), str(r0["n_rules"])]
        for metric in (0.25, 1.0, "ap"):
            vals = [cell(runs, h, s, m, metric) for m, _ in MODELS]
            ok = [v[0] for v in vals if v is not None and v[0] is not None   # (best within the budget only)
                  and (metric == "ap" or v[1] <= OVER * metric)]
            best = max(ok, default=None)
            for (m, _), v in zip(MODELS, vals):
                if v is None or v[0] is None:
                    row.append("pending")
                    continue
                sums.setdefault((m, metric), []).append(v[0])
                txt = f"{v[0]:.2f}"
                if m == "rules" and metric != "ap" and r0["n_rules"] == 0:
                    txt = "--"
                if best and v[0] == best and best > 0 and (metric == "ap" or v[1] <= OVER * metric):
                    txt = r"\textbf{" + txt + "}"
                if metric != "ap" and v[1] > OVER * metric:
                    txt += r"$^\dagger$"
                row.append(shade(v[0]) + txt)
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}", "", ""]
    for metric in (0.25, 1.0, "ap"):
        for m, _ in MODELS:
            v = sums.get((m, metric))
            row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}"
                       + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$"))
    L.append(" & ".join(row) + r" \\")
    row = [r"mean, 2D boxes only", "", ""]
    for metric in (0.25, 1.0, "ap"):
        for m, _ in MODELS:
            v = [cell(runs, h, s_boxes, m, metric) for h in HEADS]
            v = [x[0] for x in v if x is not None and x[0] is not None]
            row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}"
                       + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$"))
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}"]
    L.append(r"\caption{\textbf{ROAD++, detection of the current state} (+3D, with every agent's orientation, "
             r"Table~\ref{tab:roadpp-heading}): an onset $o$ is detected by an alarm in "
             r"$[o, o{+}2)$\,s; the target's own action labels are not inputs (its location labels, the other agents' "
             r"labels and the 3D motion are). 2D boxes only: no 3D, no orientation. Onsets: test; rules: the size of R. Thresholds on val, metrics on test; "
             r"rules = R + timing corrector (one operating point: the same alarms at every budget). Bold: best per "
             r"block within the budget; $^\dagger$: test FA above " + f"{OVER:g}" + r"$\times$ the budget; --: no rule passes val "
             r"(counted as 0); superscript: heads run so far.}")
    L += [r"\label{tab:roadpp-detect}", r"\end{table}"]
    return L


HEADING_DESC = (r"Every agent's yaw rate in the world frame (\texttt{yaw\_l>c} / \texttt{yaw\_r>c}: turning left / "
                r"right faster than $c$ = 0.05--0.4 rad/s) and its heading relative to the ego (same / oncoming / left / "
                r"right), from its lidar box")
TWO_SIDED_DESC = (r"The other side of the one-sided metric ladders (the quantities existed, the atoms did not): "
                  r"\texttt{opening>c} (the distance to the ego grows faster than $c$ m/s), \texttt{dist\_steady} "
                  r"($|$closing$|<0.5$ m/s), \texttt{v\_obj>=c} (the agent itself moves), \texttt{acc>c} (it speeds up); "
                  r"on top of the orientation")
NOLABEL_DESC = (r"Perception-only inputs (\texttt{--pr\_no\_labels}): every annotated label atom dropped (the "
                r"other agents' actions and locations, the target's location, traffic-light colours, the ego's labels); "
                r"boxes, tracks, classes, lidar quantities, orientation and the ego's odometry remain")
REFINE_DESC = (r"The rules' thresholds learned after the search (\texttt{--pr\_refine}): the search runs on the coarse "
               r"cut ladders, then each literal of a candidate moves to the cut of a fine ladder (steps $\le\sqrt2$) with "
               r"the best train Wilson bound; the val selection is unchanged. The models see the fine atoms too")


def ablation_table(runs, base="d3", new="d3h", what=r"agent orientation (\texttt{--pr\_heading})",
                   label="tab:roadpp-heading", desc=HEADING_DESC, cols=("without", "with"), head_col="orientation",
                   focus=("Car:TurRht", "Car:TurLft", "Car:IncatRht")):
    """(2026-12-16) A primitive ablation on detection: the focus heads one by one, then the mean over the other heads
    run with `new` and over all of them (means over the heads with both settings of that model)."""
    run_heads = [h for h in HEADS if (h, new, "hgb") in runs or (h, new, "former") in runs]
    if not run_heads:
        return []
    show = [h for h in HEADS if h in focus and h in run_heads]
    others = [h for h in run_heads if h not in show]
    groups = [(h, [h]) for h in show]
    if others:
        groups.append((f"mean, other {len(others)} heads", others))
    if len(run_heads) > 1 and others:
        groups.append((f"mean, all {len(run_heads)} heads", run_heads))
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l l ccc ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{recall at 0.25 FA/min} & \multicolumn{3}{c}{recall at 1 FA/min} & "
         r"\multicolumn{3}{c}{frame AP} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"head & " + head_col + " & " + " & ".join(["rules & GBM & Transf."] * 3) + r" \\", r"\midrule"]
    for gi, (name, hs) in enumerate(groups):
        for s, tag in ((base, cols[0]), (new, cols[1])):
            row = [name if s == base else "", tag]
            for metric in (0.25, 1.0, "ap"):
                for m, _ in MODELS:
                    if len(hs) == 1:
                        v = cell(runs, hs[0], s, m, metric)
                        vals = [] if v is None or v[0] is None else [v]
                    else:
                        vals = []
                        for h in hs:
                            a, b = cell(runs, h, base, m, metric), cell(runs, h, new, m, metric)
                            if a is not None and b is not None and a[0] is not None and b[0] is not None:
                                vals.append(a if s == base else b)
                    if not vals:
                        row.append("pending")
                        continue
                    mv = sum(v[0] for v in vals) / len(vals)
                    txt = f"{mv:.2f}"
                    if len(hs) == 1 and metric != "ap" and vals[0][1] > OVER * metric:
                        txt += r"$^\dagger$"
                    if len(hs) > 1 and len(vals) < len(hs):
                        txt += f"$^{{{len(vals)}}}$"
                    row.append(shade(mv) + txt)
            L.append(" & ".join(row) + r" \\")
        L.append(r"\midrule" if gi < len(groups) - 1 else r"\bottomrule")
    L += [r"\end{tabular}}"]
    L.append(r"\caption{\textbf{ROAD++ detection: the " + what + r" primitive.} " + desc + r"; the same atoms "
             r"for every model. Detection as in Table~\ref{tab:roadpp-detect}; means over the heads with both "
             r"settings (superscript: fewer heads so far); $^\dagger$: test FA above " + f"{OVER:g}"
             + r"$\times$ the budget.}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--tex", default="docs/paper/tab_roadpp_det.tex")
    ap.add_argument("--split", default="", help="the runs of one SPLIT_TAG (e.g. s111f0); default: the main split")
    a = ap.parse_args()
    runs = collect(a.sync, a.split)
    have = sorted({(s, m) for (_h, s, m) in runs})
    print("[det_table] runs:", ", ".join(f"{s}/{m}: {sum(1 for k in runs if k[1] == s and k[2] == m)}"
                                         for s, m in have))
    out = ["% (generated by scripts/roadpp_det_table.py; do not edit by hand)"] + window_table(runs) + [""] \
        + detect_table(runs) + [""] + ablation_table(runs) + [""] \
        + ablation_table(runs, base="d3h", new="d3hs", what=r"two-sided ladder (\texttt{--pr\_two\_sided})",
                         label="tab:roadpp-twosided", desc=TWO_SIDED_DESC, cols=("heading", "+ two-sided"),
                         head_col="atoms", focus=("Car:MovAway", "Car:MovTow", "Ped:MovTow", "Ped:Mov")) + [""] \
        + ablation_table(runs, base="d3h", new="d3hr", what=r"threshold refinement (\texttt{--pr\_refine})",
                         label="tab:roadpp-refine", desc=REFINE_DESC, cols=("fixed cuts", "refined"),
                         head_col="thresholds", focus=("Car:MovAway", "Car:MovTow")) + [""] \
        + ablation_table(runs, base="d3h", new="d3hp", what=r"perception-only input (\texttt{--pr\_no\_labels})",
                         label="tab:roadpp-nolabels", desc=NOLABEL_DESC, cols=("with labels", "perception only"),
                         head_col="input", focus=("Car:MovAway", "Car:MovTow", "Ped:Xing", "Ped:Wait2X"))
    Path(a.tex).write_text("\n".join(out) + "\n")
    print(f"[det_table] -> {a.tex}")


if __name__ == "__main__":
    main()
