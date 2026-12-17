"""(2026-12-16) ROAD++ alarm-window and detection tables (docs/paper/tab_roadpp_det.tex), rebuilt from the synced runs
whenever new ones arrive:
  Table "window"  (experiment 1, why not forecast): mean over the heads of recall at 0.25 / 1 FA/min per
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

HEADS = ["Car:Stop", "Car:Brake", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft",
         "Ped:Xing", "Ped:Mov", "Ped:MovTow", "Ped:Wait2X", "AV-Stop", "AV-Mov"]
# (2026-12-16, the user) Car:IncatRht removed: an indicator is a visual cue that boxes, tracks and lidar do not carry
# (scripts/roadpp_heads.py LIGHT_STATES); its runs stay in the sync folder
WINDOWS = [("f3", r"forecast\\$[o{-}4, o{-}2)$\,s"), ("3", r"anticipate\\$[o{-}2, o)$\,s"),
           ("d3", r"detect\\$[o, o{+}2)$\,s")]           # with annotated labels (+3D, no orientation)
PWINDOWS = [("f3hp", WINDOWS[0][1]), ("3hp", WINDOWS[1][1]), ("d3hp", WINDOWS[2][1])]   # (2026-12-16) perception
MODELS = [("rules", "rules"), ("hgb", "GBM"), ("former", "Transformer")]
BUDGETS = (0.25, 1.0)
OVER = 1.5                  # test FA above OVER x budget: the val threshold did not transfer (marked)
SPLIT_NOTE = {             # (2026-12-16) the video split of a table's runs (scripts/make_split.py)
    "s211f0": "Split 2:1:1, fold 0: 397 / 198 / 199 train / val / test videos.",
    "": "Split 556 / 119 / 119 train / val / test videos.",
}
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
           "rules": {}, "base": {}, "fap": ((j.get("timing") or {}).get("frame_ap") or {}), "list": {}}
    tl = {r["budget"]: r for r in ((j.get("timing") or {}).get("budgets_list") or [])}
    for B in BUDGETS:
        r = tb.get(B) or {}
        t, g = r.get("timed"), r.get("gbm_val")
        out["rules"][B] = (t.get("event_recall") or 0.0, t.get("fa_per_min") or 0.0) if t else None
        out["base"][B] = (g.get("event_recall") or 0.0, g.get("fa_per_min") or 0.0) if g else None
        t2 = (tl.get(B) or {}).get("timed")
        out["list"][B] = (t2.get("event_recall") or 0.0, t2.get("fa_per_min") or 0.0) if t2 else None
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
            return (r["fap"].get("rules"), None)
        return r["rules"][metric] or (0.0, 0.0)             # no rule passed val: no alarm
    r = hg if model == "hgb" else fo
    if r is None:
        return None
    if metric == "ap":
        return (r["fap"].get("base"), None)
    return r["base"][metric] or (0.0, 0.0)


def shade(v):
    return f"\\cellcolor{{blue!{round(max(0.0, min(v, 1.0)) * 60)}}}"


def window_table(runs, windows=PWINDOWS, label="tab:roadpp-window", inputs="perception", note=""):
    """Experiment 1: rows = metric blocks x models, columns = alarm windows; mean over the heads run so far."""
    n_all = len(HEADS)
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}",
         r"\begin{tabular}{l ccc}", r"\toprule",
         "model & " + " & ".join(r"\shortstack{" + t + "}" for _, t in windows) + r" \\", r"\midrule"]
    over = {}
    for metric, title in [(0.25, "recall at 0.25 FA/min"), (1.0, "recall at 1 FA/min")]:
        L.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{title}}}}} \\")
        for model, mname in MODELS:
            cells = []
            for s, _ in windows:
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
        if metric != 1.0:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    wname = {s: t.split("\\\\")[0] for s, t in windows}
    ov = "; ".join(f"{m} {wname[s]} @{b:g}: {n}" for (m, s, b), n in sorted(over.items())) or "none"
    if inputs == "perception":
        what = (r"\textbf{ROAD++, why not forecast: what the models detect per alarm window} (perception-only "
                r"inputs: boxes, tracks, classes, lidar 3D and orientation, ego odometry; no annotated label). ")
    else:
        what = (r"\textbf{ROAD++ with annotated labels as inputs, per alarm window} (+3D without the orientation "
                r"states; detect: the target's own action labels are not inputs). ")
    L.append(r"\caption{" + what + r"An onset $o$ is detected by an alarm in the window; mean over the " + str(n_all)
             + r" heads (" + ", ".join(HEADS) + r"; superscript: heads run so far). Thresholds on val, metrics on "
             r"test; rules = R + timing corrector. Same inputs in every window. Heads whose test FA exceeds " + f"{OVER:g}"
             + r"$\times$ the budget: " + ov + r". " + note + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def pick_setting(runs, h, settings):
    """The first setting of `settings` run on head h (rules + GBM or + Transformer); None: none."""
    for s in settings:
        if (h, s, "hgb") in runs or (h, s, "former") in runs:
            return s
    return None


def detect_table(runs, s=("d3hp",), s_boxes=("dbp",), label="tab:roadpp-detect", inputs="perception", note=""):
    """Experiment 2: detection of the current state per head, a mean row, and the boxes-only mean. s / s_boxes: the
    settings in order of preference per head (a head on a later one is marked)."""
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l rr ccc ccc}", r"\toprule",
         r" & & & \multicolumn{3}{c}{recall at 0.25 FA/min} & \multicolumn{3}{c}{recall at 1 FA/min} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"head & onsets & rules & " + " & ".join(["rules & GBM & Transf."] * 2) + r" \\", r"\midrule"]
    sums = {}
    n_fb = 0
    for h in HEADS:
        sh = pick_setting(runs, h, s)
        if sh is None:
            continue
        r0 = runs.get((h, sh, "hgb")) or runs.get((h, sh, "former"))
        n_r = r0["n_rules"]
        mark = "" if sh == s[0] else r"$^\ast$"
        n_fb += bool(mark)
        row = [h + mark, str(r0["test_onsets"] or "?"), str(n_r)]
        for metric in (0.25, 1.0):
            vals = [cell(runs, h, sh, m, metric) for m, _ in MODELS]
            ok = [v[0] for v in vals if v is not None and v[0] is not None   # (best within the budget only)
                  and (metric == "ap" or v[1] <= OVER * metric)]
            best = max(ok, default=None)
            for (m, _), v in zip(MODELS, vals):
                if v is None or v[0] is None:
                    row.append("pending")
                    continue
                sums.setdefault((m, metric), []).append(v[0])
                txt = f"{v[0]:.2f}"
                if m == "rules" and metric != "ap" and n_r == 0:
                    txt = "--"
                if best and v[0] == best and best > 0 and (metric == "ap" or v[1] <= OVER * metric):
                    txt = r"\textbf{" + txt + "}"
                if metric != "ap" and v[1] > OVER * metric:
                    txt += r"$^\dagger$"
                row.append(shade(v[0]) + txt)
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}", "", ""]
    for metric in (0.25, 1.0):
        for m, _ in MODELS:
            v = sums.get((m, metric))
            row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}"
                       + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$"))
    L.append(" & ".join(row) + r" \\")
    row = [r"mean, 2D boxes only", "", ""]
    for metric in (0.25, 1.0):
        for m, _ in MODELS:
            v = [cell(runs, h, pick_setting(runs, h, s_boxes), m, metric) for h in HEADS
                 if pick_setting(runs, h, s_boxes)]
            v = [x[0] for x in v if x is not None and x[0] is not None]
            row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}"
                       + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$"))
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}"]
    if inputs == "perception":
        what = (r"\textbf{ROAD++, detection of the current state from perception only}: boxes, tracks and classes, "
                r"lidar 3D quantities and every agent's orientation, the ego's odometry; no annotated label is an "
                r"input (Table~\ref{tab:roadpp-nolabels}); light states (indicators, hazard lights) are not detected, "
                r"a visual cue these inputs do not carry. ")
    else:
        what = (r"\textbf{ROAD++ with annotated labels as inputs, detection of the current state} (+3D, with every "
                r"agent's orientation): the target's own action labels are not inputs (its location labels, the other "
                r"agents' labels and the 3D motion are). ")
    L.append(r"\caption{" + what + r"An onset $o$ is detected by an alarm in $[o, o{+}2)$\,s. 2D boxes only: no 3D, no "
             r"orientation. Onsets: test; rules: the size of R. Thresholds on val, metrics on test; rules = R + timing "
             r"corrector" + (r"; $^\ast$: a fallback setting" if n_fb else "") + r". Bold: best "
             r"per block within the budget; $^\dagger$: test FA above " + f"{OVER:g}" + r"$\times$ the budget; --: "
             r"no rule passes val (counted as 0); superscript: heads run so far. " + note + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def ap_table(runs, s=("d3hps", "d3hp"), label="tab:roadpp-ap", note=""):
    """(2026-12-17, the user) Frame AP in a table of its own: a threshold-free ranking view, not the fixed-FA-budget
    event protocol of the main tables. Every test frame; rules = R + timing corrector (its score), also R alone."""
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{l r cccc}", r"\toprule",
         r"head & onsets & R + timing & R alone & GBM & Transf. \\", r"\midrule"]
    sums = {}
    for h in HEADS:
        sh = pick_setting(runs, h, s)
        if sh is None:
            continue
        hg, fo = runs.get((h, sh, "hgb")), runs.get((h, sh, "former"))
        r0 = hg or fo
        vals = [r0["fap"].get("rules"), r0["fap"].get("rules_R"), (hg or {}).get("fap", {}).get("base"),
                (fo or {}).get("fap", {}).get("base")]
        best = max([v for v in vals if v is not None], default=None)
        row = [h, str(r0["test_onsets"] or "?")]
        for k, v in enumerate(vals):
            if v is None:
                row.append("pending")
                continue
            sums.setdefault(k, []).append(v)
            row.append(shade(v) + (r"\textbf{" + f"{v:.2f}" + "}" if v == best else f"{v:.2f}"))
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}", ""]
    for k in range(4):
        v = sums.get(k)
        row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}"
                   + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$"))
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L.append(r"\caption{\textbf{ROAD++, frame AP: a threshold-free view} (perception-only inputs, detection as in "
             r"Table~\ref{tab:roadpp-detect}). Unlike the main tables (event recall at a fixed false-alarm budget) it "
             r"ranks frames: every test frame, positive if an alarm there detects an onset, active frames left out. "
             r"R + timing: the deployed rules (R and the timing corrector's score on the frames R armed); R alone: its "
             r"alarms (a binary score); GBM / Transformer: their probabilities. Counts neither episodes nor false "
             r"alarms per minute; a long event weighs more than a short one. Bold: best per head; superscript: heads "
             r"run so far. " + note + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def list_table(runs, s="d3hpsl", s_former=("d3hps",), label="tab:roadpp-list", note=""):
    """(2026-12-17) R + timing with the ranked rule list (--pr_rule_list): event recall (FA/min) at 0.25 / 1 FA/min
    and frame AP, next to R + timing alone, the GBM and the Transformer (the d3hps runs)."""
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{l r cccc cccc ccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{recall @ 0.25 FA/min} & \multicolumn{4}{c}{recall @ 1 FA/min} & "
         r"\multicolumn{3}{c}{frame AP} \\",
         r"head & onsets & R+T & +list & GBM & Tf. & R+T & +list & GBM & Tf. & R+T & +list & GBM \\", r"\midrule"]
    sums = {}

    def fmt(v, best, B=None):
        if v is None:
            return "pending"
        x = v[0] if isinstance(v, tuple) else v
        over = isinstance(v, tuple) and v[1] is not None and B is not None and v[1] > OVER * B
        t = f"{x:.2f}" + ("$^\\dagger$" if over else "")
        return shade(x) + (r"\textbf{" + t + "}" if best is not None and abs(x - best) < 1e-9 else t)
    for h in HEADS:
        r = runs.get((h, s, "hgb"))
        if r is None:
            continue
        fo = None
        for sf in s_former:
            fo = fo or runs.get((h, sf, "former"))
        row = [h, str(r["test_onsets"] or "?")]
        k = 0
        for B in BUDGETS:
            vals = [r["rules"][B] or (0.0, 0.0), r["list"].get(B), r["base"][B], (fo or {}).get("base", {}).get(B)]
            best = max([v[0] for v in vals if v is not None], default=None)
            for v in vals:
                row.append(fmt(v, best, B))
                if v is not None:
                    sums.setdefault(k, []).append(v[0])
                k += 1
        for v in (r["fap"].get("rules"), r["fap"].get("rules_list"), r["fap"].get("base")):
            row.append("pending" if v is None else shade(v) + f"{v:.2f}")
            if v is not None:
                sums.setdefault(k, []).append(v)
            k += 1
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}", ""]
    for k in range(11):
        v = sums.get(k)
        row.append("pending" if not v else shade(sum(v) / len(v)) + f"{sum(v) / len(v):.2f}$^{{{len(v)}}}$")
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L.append(r"\caption{\textbf{ROAD++, R + timing extended by a ranked rule list} (perception-only inputs, detection "
             r"as in Table~\ref{tab:roadpp-detect}). +list: the val-kept rules not in R, ranked by their pooled (train + "
             r"val) event precision, alarm below R + timing; per budget the R + timing threshold and the list's precision "
             r"cut with the most val detections at val FA/min $\le$ budget. R + timing alone is one of its choices. "
             r"Superscript in the mean: heads counted; $\dagger$: test FA/min above " + f"{OVER:g}" + r" $\times$ the "
             r"budget. " + note + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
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
LEN4_DESC = (r"Rules of up to 4 atoms instead of 3 (\texttt{--pr\_max\_len 4}; the beam search adds a fourth atom to "
             r"its best 3-atom parents, every candidate still needs $\ge$ 5 train onsets); perception-only inputs with "
             r"the two-sided ladder")
REFINE_DESC = (r"The rules' thresholds learned after the search (\texttt{--pr\_refine}): the search runs on the coarse "
               r"cut ladders, then each literal of a candidate moves to the cut of a fine ladder (steps $\le\sqrt2$) with "
               r"the best train Wilson bound; the val selection is unchanged. The models see the fine atoms too")


def ablation_table(runs, base="d3", new="d3h", what=r"agent orientation (\texttt{--pr\_heading})",
                   label="tab:roadpp-heading", desc=HEADING_DESC, cols=("without", "with"), head_col="orientation",
                   focus=("Car:TurRht", "Car:TurLft", "Car:IncatRht"), ref="tab:roadpp-detect-labels", note=""):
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
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l l ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{recall at 0.25 FA/min} & \multicolumn{3}{c}{recall at 1 FA/min} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"head & " + head_col + " & " + " & ".join(["rules & GBM & Transf."] * 2) + r" \\", r"\midrule"]
    for gi, (name, hs) in enumerate(groups):
        for s, tag in ((base, cols[0]), (new, cols[1])):
            row = [name if s == base else "", tag]
            for metric in (0.25, 1.0):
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
             r"for every model. Detection as in Table~\ref{" + ref + r"}; means over the heads with both "
             r"settings (superscript: fewer heads so far); $^\dagger$: test FA above " + f"{OVER:g}"
             + r"$\times$ the budget. " + note + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/full/sync")
    ap.add_argument("--tex", default="docs/paper/tab_roadpp_det.tex")
    ap.add_argument("--split", default="s211f0",
                    help="(2026-12-16: 2:1:1 fold 0 = the default split) the SPLIT_TAG of the main tables' runs; the "
                         "ablations and the label appendix stay on the 556 / 119 / 119 runs ('')")
    a = ap.parse_args()
    runs = collect(a.sync, a.split)
    runs0 = collect(a.sync, "")
    for nm, rr in ((a.split or "556/119/119", runs), ("556/119/119 (ablations, appendix)", runs0)):
        have = sorted({(s, m) for (_h, s, m) in rr})
        print(f"[det_table] runs {nm}:", ", ".join(f"{s}/{m}: {sum(1 for k in rr if k[1] == s and k[2] == m)}"
                                                   for s, m in have))
    n_main, n0 = SPLIT_NOTE.get(a.split, f"Split {a.split}."), SPLIT_NOTE[""]
    pfocus = ("Car:MovAway", "Car:MovTow", "Ped:Xing", "Ped:Wait2X")
    out = ["% (generated by scripts/roadpp_det_table.py; do not edit by hand)",
           "% perception-only inputs (the default since 2026-12-16); main tables on the 2:1:1 split, fold 0"] \
        + window_table(runs, note=n_main) + [""] + detect_table(runs, s=("d3hps", "d3hp"), s_boxes=("dbp",), note=n_main) \
        + [""] + ap_table(runs, note=n_main) + [""] + list_table(runs, note=n_main) \
        + ["", "% ---- ablations on the 556 / 119 / 119 split ----"] \
        + ablation_table(runs0, base="d3h", new="d3hp", what=r"perception-only input (\texttt{--pr\_no\_labels})",
                         label="tab:roadpp-nolabels", desc=NOLABEL_DESC, cols=("with labels", "perception only"),
                         head_col="input", focus=pfocus, ref="tab:roadpp-detect", note=n0) + [""] \
        + ablation_table(runs0, base="d3hp", new="d3hps", what=r"two-sided ladder (\texttt{--pr\_two\_sided}), "
                         r"perception only", label="tab:roadpp-twosided-p", desc=TWO_SIDED_DESC,
                         cols=("heading", "+ two-sided"), head_col="atoms", focus=pfocus, ref="tab:roadpp-detect",
                         note=n0) \
        + [""] + ablation_table(runs0, base="d3hps", new="d3hps4", what=r"rule length (\texttt{--pr\_max\_len 4})",
                                label="tab:roadpp-len4", desc=LEN4_DESC, cols=("3 atoms", "4 atoms"),
                                head_col="rule length", focus=("Car:MovAway", "Car:MovTow", "Ped:Mov", "Ped:MovTow"),
                                ref="tab:roadpp-detect", note=n0) \
        + ["", "% ---- appendix: annotated labels as inputs (the runs before 2026-12-16, 556 / 119 / 119) ----"] \
        + window_table(runs0, WINDOWS, label="tab:roadpp-window-labels", inputs="labels", note=n0) + [""] \
        + detect_table(runs0, s=("d3h",), s_boxes=("db",), label="tab:roadpp-detect-labels", inputs="labels",
                       note=n0) + [""] \
        + ablation_table(runs0, label="tab:roadpp-heading", note=n0) + [""] \
        + ablation_table(runs0, base="d3h", new="d3hs", what=r"two-sided ladder (\texttt{--pr\_two\_sided})",
                         label="tab:roadpp-twosided", desc=TWO_SIDED_DESC, cols=("heading", "+ two-sided"),
                         head_col="atoms", focus=("Car:MovAway", "Car:MovTow", "Ped:MovTow", "Ped:Mov"), note=n0) + [""] \
        + ablation_table(runs0, base="d3h", new="d3hr", what=r"threshold refinement (\texttt{--pr\_refine})",
                         label="tab:roadpp-refine", desc=REFINE_DESC, cols=("fixed cuts", "refined"),
                         head_col="thresholds", focus=("Car:MovAway", "Car:MovTow"), note=n0)
    Path(a.tex).write_text("\n".join(out) + "\n")
    print(f"[det_table] -> {a.tex}")


if __name__ == "__main__":
    main()
