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

HEADS = ["Car:Stop", "Car:Brake", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft", "AV-Stop", "AV-Mov"]
# (2026-12-18, the user) the pedestrian heads left the main tables: ROAD++ pedestrian action labels are noisy (moving
# pedestrians labelled only on a slot, often only once close; scripts/ped_diag.py, ped_viz.py) - appendix only
PED_HEADS = ["Ped:Xing", "Ped:Mov", "Ped:MovTow", "Ped:Wait2X"]
GATE_HEADS = PED_HEADS + ["Car:MovAway", "Car:Brake"]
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
        out.setdefault("list_n", {})[B] = (tl.get(B) or {}).get("n_list")
        v2 = (tl.get(B) or {}).get("val")
        out.setdefault("val_list", {})[B] = (v2.get("event_recall") or 0.0, v2.get("fa_per_min") or 0.0) if v2 else None
        out.setdefault("test_list", {})[B] = out["list"][B]
    # (2026-12-17, the user: compare at the same FA) every val-chosen operating point (all budgets of the run):
    # [(test FA/min, test recall)] per system, for the budget-matched recall (matched())
    def pt(x):
        return (x.get("fa_per_min") or 0.0, x.get("event_recall") or 0.0) if x else None
    out["pts"] = {"rules": [p for p in (pt(r.get("timed")) for r in tb.values()) if p],
                  "base": [p for p in (pt(r.get("gbm_val")) for r in tb.values()) if p],
                  "list": [p for p in (pt(r.get("timed")) for r in tl.values()) if p]}
    return out


def chosen_list_pts(ra, rb):
    """(2026-12-18, the user) the rule list with its size chosen on val per budget: at every budget the run (capped
    list ra or uncapped rb) with the higher val recall (val FA <= budget by construction; ties: the capped one); its
    test operating point. [(test FA, test recall)] and the choices."""
    pts, pick = [], {}
    for B in BUDGETS:
        va, vb = (ra or {}).get("val_list", {}).get(B), (rb or {}).get("val_list", {}).get(B)
        if va is None and vb is None:
            continue
        use_b = vb is not None and (va is None or vb[0] > va[0])
        te = (rb if use_b else ra)["test_list"].get(B)
        pick[B] = "uncapped" if use_b else "capped"
        if te:
            pts.append((te[1], te[0]))
    return pts, pick


def matched(pts, B):
    """(2026-12-17) Budget-matched recall: the best test recall at test FA/min <= B on the upper envelope of a model's
    operating points and (0, 0). Between two points the line is reachable by alternating their two thresholds, so
    every model is read at the SAME test false-alarm rate (the val-threshold numbers are read at their own FA).
    None: no point."""
    if not pts:
        return None
    P = sorted([(0.0, 0.0)] + list(pts))
    best = 0.0
    for i, (fa, rc) in enumerate(P):
        if fa <= B:
            best = max(best, rc)
            for fb, rb in P[i + 1:]:
                if fb > B:          # the segment to a point past B: its value at B
                    best = max(best, rc + (rb - rc) * (B - fa) / max(fb - fa, 1e-12))
    return best


def matched_auc(pts, B=1.0, n=40):
    """Mean budget-matched recall over FA/min in (0, B]: one number for the recall-FA trade-off (an FROC area)."""
    if not pts:
        return None
    return sum(matched(pts, B * (k + 1) / n) for k in range(n)) / n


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


def fair_detect_table(runs, s=("d3hpssofcn", "d3hpssofc", "d3hpsso", "d3hps", "d3hp"), s_fill=("d3hpssofcnq", "d3hpssofcn", "d3hpssofc", "d3hpssofq", "d3hpssof", "d3hpsfq"), label="tab:roadpp-detect", note=""):
    """(2026-12-17, the user: a fair comparison compares recall at the SAME false-alarm rate) Table 9: per head the
    budget-matched recall (matched(): every model read at test FA/min <= B on its operating points' envelope) at 0.25
    and 1 FA/min, and its mean over (0, 1] FA/min (area) - R + timing, R + timing + the uncapped rule list (fill),
    GBM, Transformer."""
    sysm = [("R+T", "rules"), ("+list", "list"), ("GBM", "base"), ("Tf.", "former")]
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l r cccc cccc cccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{recall at test FA $\le$ 0.25/min} & \multicolumn{4}{c}{recall at test FA $\le$ "
         r"1/min} & \multicolumn{4}{c}{mean recall over FA $\in$ (0, 1]/min} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
         r"head & onsets & " + " & ".join([" & ".join(n for n, _ in sysm)] * 3) + r" \\", r"\midrule"]
    sums = {}
    for h in HEADS:
        sh = pick_setting(runs, h, s)
        if sh is None:
            continue
        hg, fo = runs.get((h, sh, "hgb")), runs.get((h, sh, "former"))
        for s2 in s[s.index(sh) + 1:]:      # (2026-12-18) the Transformer does not depend on the list score:
            fo = fo or runs.get((h, s2, "former"))      # d3hpssofcn falls back to d3hpssofc's Transformer run
        fl = None
        for sf in s_fill:
            fl = fl or runs.get((h, sf, "hgb"))
        r0 = hg or fo
        P = {"rules": r0["pts"]["rules"], "list": (fl or {}).get("pts", {}).get("list"),
             "base": (hg or {}).get("pts", {}).get("base"), "former": (fo or {}).get("pts", {}).get("base")}
        row = [h, str(r0["test_onsets"] or "?")]
        for k, f in enumerate((lambda q: matched(q, 0.25), lambda q: matched(q, 1.0), matched_auc)):
            vals = [f(P[key]) if P[key] else None for _, key in sysm]
            best = max([v for v in vals if v is not None], default=None)
            for (_, key), v in zip(sysm, vals):
                if v is None:
                    row.append("pending")
                    continue
                sums.setdefault((k, key), []).append(v)
                t = f"{v:.2f}"
                row.append(shade(v) + (r"\textbf{" + t + "}" if best and abs(v - best) < 1e-9 else t))
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}", ""]
    for k in range(3):
        ms = {key: sum(v) / len(v) for (kk, key), v in sums.items() if kk == k and v}
        best = max(ms.values(), default=None)
        for _, key in sysm:
            v = sums.get((k, key))
            if not v:
                row.append("pending")
                continue
            t = f"{ms[key]:.2f}" + ("" if len(v) == len(HEADS) else f"$^{{{len(v)}}}$")
            row.append(shade(ms[key]) + (r"\textbf{" + t + "}" if abs(ms[key] - best) < 1e-9 else t))
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}"]
    L.append(r"\caption{\textbf{ROAD++, detection of the current state from perception only, compared at the same "
             r"false-alarm rate} (boxes, tracks and classes, lidar 3D quantities and every agent's orientation, the "
             r"ego's odometry; no annotated label). An onset $o$ is detected by an alarm in $[o, o{+}2)$\,s. Each model "
             r"has its operating points with thresholds chosen on a calibration split held out of val (half of val, used for "
             r"no rule choice; earlier runs: on val) (one per budget 0.25, 0.5, 1, 1.5 FA/min); recall "
             r"at test FA $\le B$: the best test recall on the upper envelope of these points and (0, 0) at test FA/min "
             r"$\le B$ (between two points by alternating their thresholds), so all models are read at the same false-"
             r"alarm rate; mean over (0, 1]: the area under that recall-FA curve up to 1 FA/min, divided by 1. R+T: R + "
             r"timing corrector ($\le$ 20 rules); +list: R + T and the uncapped ranked rule list "
             r"(Table~\ref{tab:roadpp-fill}; 100s--2000 rules); GBM, Transformer (Tf.): the same atoms. Bold: best per "
             r"head and block. Val-threshold numbers at their own test FA: Table~\ref{tab:roadpp-detect-val}. " + note
             + "}")
    L += [r"\label{" + label + "}", r"\end{table}"]
    return L


def ap_table(runs, s=("d3hpsso", "d3hps", "d3hp"), label="tab:roadpp-ap", note=""):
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


def fill_table(runs, ss=("d3hpsl", "d3hpsfq", "d3hpsf5q"), base="d3hpsl", label="tab:roadpp-fill", note=""):
    """(2026-12-17, the user: spend the FA budget) the ranked list capped (d3hpsl: <= 100 rules, pooled precision
    >= 0.2, >= 3 videos) vs uncapped (d3hpsf: precision >= 0.05, 1 video; d3hpsf5: + keep test val precision 0.5)
    and the GBM (of the base runs): recall (test FA/min) per budget, list rules at 1 FA/min."""
    cols = ["capped", "fill", "fill 0.5", "GBM"]
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{l " + " ".join(["cccc"] * len(BUDGETS)) + r" rrr}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{4}{c}{recall (FA/min) @ " + f"{B:g}" + r" FA/min}" for B in BUDGETS)
         + r" & \multicolumn{3}{c}{list rules @ 1} \\",
         "head & " + " & ".join(" & ".join(cols) for _ in BUDGETS) + r" & capped & fill & fill 0.5 \\", r"\midrule"]
    sums = {}
    for h in HEADS:
        rs = [runs.get((h, s_, "hgb")) for s_ in ss]
        b = runs.get((h, base, "hgb"))
        if b is None or all(r is None for r in rs):
            continue
        row, k = [h], 0
        for B in BUDGETS:
            vals = [(r or {}).get("list", {}).get(B) for r in rs] + [b["base"][B]]
            best = max([v[0] for v in vals if v is not None], default=None)
            for v in vals:
                if v is None:
                    row.append("pending")
                else:
                    t = f"{v[0]:.2f}" + ("$^\\dagger$" if v[1] > OVER * B else "") + f" ({v[1]:.2f})"
                    row.append(shade(v[0]) + (r"\textbf{" + t + "}" if abs(v[0] - best) < 1e-9 else t))
                    sums.setdefault(k, []).append(v)
                k += 1
        for r in rs:
            n = (r or {}).get("list_n", {}).get(1.0)
            row.append("--" if n is None else str(n))
            if n is not None:
                sums.setdefault(k, []).append((n, 0.0))
            k += 1
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    row = [r"\textbf{mean}"]
    for k in range(4 * len(BUDGETS) + 3):
        v = sums.get(k)
        if not v:
            row.append("pending")
        elif k < 4 * len(BUDGETS):
            m, f = sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)
            row.append(shade(m) + f"{m:.2f} ({f:.2f})$^{{{len(v)}}}$")
        else:
            row.append(f"{sum(x[0] for x in v) / len(v):.0f}")
    L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L.append(r"\caption{\textbf{ROAD++, spending the false-alarm budget: the ranked rule list capped vs uncapped} "
             r"(perception-only inputs, detection as in Table~\ref{tab:roadpp-detect}; R + timing + list as in "
             r"Table~\ref{tab:roadpp-list}). Capped: $\le$ 100 list rules of pooled event precision $\ge$ 0.2 on "
             r"$\ge$ 3 videos; fill: no cap, precision $\ge$ 0.05, 1 video; fill 0.5: + kept rules need val precision "
             r"$\ge$ 0.5 instead of 0.7 (more candidates). GBM: the capped runs' GBM (same atoms and split). Recall "
             r"with the test FA/min in brackets; thresholds on val. List rules: the rules above the chosen precision "
             r"cut at 1 FA/min. $\dagger$: test FA/min above " + f"{OVER:g}" + r" $\times$ the budget. " + note + "}")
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


def ped_tables(runs, note):
    """The fair (budget-matched) table over the pedestrian heads (appendix)."""
    global HEADS
    keep = HEADS
    HEADS = PED_HEADS
    try:
        return fair_detect_table(runs, label="tab:roadpp-detect-ped",
                                 note=note + r" \textbf{Pedestrian heads} (appendix): ROAD++ pedestrian action labels "
                                 r"are noisy - moving pedestrians are labelled only on a slot, often only once close.")
    finally:
        HEADS = keep


def gate_table(runs, full=("d3hpsso", "d3hps"), gate="d3hpsg", label="tab:roadpp-gate", note=""):
    """(2026-12-18) annotation-gating control: the GBM / rules with only the target's box height, distance and track
    age (d3hpsg) next to the full GBM / rules; budget-matched recall at 0.25 / 1 FA/min and the area."""
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l cccc cccc}", r"\toprule",
         r" & \multicolumn{4}{c}{recall @0.25 / @1 FA/min} & \multicolumn{4}{c}{area (FA $\le$ 1)} \\",
         r"head & GBM & GBM gate & rules & rules gate & GBM & GBM gate & rules & rules gate \\", r"\midrule"]
    any_ = False
    for h in GATE_HEADS:
        sf = pick_setting(runs, h, full)
        rf, rg = runs.get((h, sf, "hgb")) if sf else None, runs.get((h, gate, "hgb"))
        if rg is None:
            continue
        any_ = True
        P = [(rf or {}).get("pts", {}).get("base"), rg["pts"].get("base"), (rf or {}).get("pts", {}).get("rules"),
             rg["pts"].get("rules")]
        c1 = [f"{matched(p, .25):.2f}/{matched(p, 1):.2f}" if p else "--" for p in P]
        c2 = [f"{matched_auc(p):.2f}" if p else "--" for p in P]
        L.append(f"{h} & " + " & ".join(c1 + c2) + r" \\")
        if h == PED_HEADS[-1]:
            L.append(r"\midrule")
    if not any_:
        return ["% gate_table: no d3hpsg runs yet"]
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Annotation-gating control.} ``gate'': rules and GBM see only the target's box height, "
          r"distance and track age (when it appears, gets close or large), nothing about what it does. If the gate "
          r"GBM matches the full GBM, the head's labels follow when annotators start labelling rather than the "
          r"behaviour. Pedestrian heads above the line, two vehicle heads as contrast. " + note + "}",
          r"\label{" + label + "}", r"\end{table}"]
    return L


def fold_table(sync, folds=(0, 1, 2, 3), s=("d3hpssofcn", "d3hpssofcnd", "d3hpssofc"),
               s_fill=("d3hpssofcnl", "d3hpssofcnlq", "d3hpssofcn", "d3hpssofcnd", "d3hpssofcnq"),
               label="tab:roadpp-folds"):
    """(2026-12-19) The main comparison over the 4 folds of the 2:1:1 split (every video a test video once): per head
    the budget-matched recall at 0.25 / 1 FA/min and the area over (0, 1], mean over folds, for R + T + list, GBM,
    Transformer; the last rows: mean over heads (mean +- sd over folds) and the paired difference list - baseline
    per fold. Settings per fold: the first of s with the GBM / Transformer, the first of s_fill with the list."""
    sysm = [("list", "list"), ("GBM", "base"), ("Tf.", "former")]
    fs = {}
    for f in folds:
        rr = collect(sync, f"s211f{f}")
        for h in HEADS:
            hg = next((rr[(h, x, "hgb")] for x in s if (h, x, "hgb") in rr and rr[(h, x, "hgb")]["pts"]["base"]), None)
            fo = next((rr[(h, x, "former")] for x in s if (h, x, "former") in rr), None)
            fl = next((rr[(h, x, "hgb")] for x in s_fill if (h, x, "hgb") in rr), None)
            fs[(f, h)] = {"list": (fl or {}).get("pts", {}).get("list"), "base": (hg or {}).get("pts", {}).get("base"),
                          "former": (fo or {}).get("pts", {}).get("base")}
    fns = (lambda q: matched(q, 0.25), lambda q: matched(q, 1.0), matched_auc)
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{l ccc ccc ccc}", r"\toprule",
         r" & \multicolumn{3}{c}{recall at test FA $\le$ 0.25/min} & \multicolumn{3}{c}{recall at test FA $\le$ 1/min}"
         r" & \multicolumn{3}{c}{mean recall over FA $\in$ (0, 1]/min} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"head & " + " & ".join([" & ".join(n for n, _ in sysm)] * 3) + r" \\", r"\midrule"]
    per_fold = {}
    for h in HEADS:
        row = [h]
        for k, fn_ in enumerate(fns):
            vals = []
            for _n, key in sysm:
                v = [fn_(fs[(f, h)][key]) for f in folds if fs[(f, h)][key]]
                vals.append(sum(v) / len(v) if v else None)
                for f in folds:
                    if fs[(f, h)][key]:
                        per_fold.setdefault((k, key, f), []).append(fn_(fs[(f, h)][key]))
            best = max([v for v in vals if v is not None], default=None)
            for v in vals:
                row.append("--" if v is None else shade(v) + (r"\textbf{%.2f}" % v if abs(v - best) < 1e-9 else "%.2f" % v))
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule")
    def msd(x):
        m = sum(x) / len(x)
        sd = (sum((y - m) ** 2 for y in x) / max(len(x) - 1, 1)) ** 0.5
        return m, sd
    row = [r"\textbf{mean} $\pm$ sd (folds)"]
    for k in range(3):
        for _n, key in sysm:
            x = [sum(per_fold[(k, key, f)]) / len(per_fold[(k, key, f)]) for f in folds if (k, key, f) in per_fold]
            row.append("%.3f $\pm$ %.3f" % msd(x) if x else "--")
    L.append(" & ".join(row) + r" \\")
    for _n, key in sysm[1:]:
        row = [r"list $-$ " + _n + " (per fold)"]
        for k in range(3):
            d = [sum(per_fold[(k, "list", f)]) / len(per_fold[(k, "list", f)])
                 - sum(per_fold[(k, key, f)]) / len(per_fold[(k, key, f)])
                 for f in folds if (k, "list", f) in per_fold and (k, key, f) in per_fold]
            row += [r"\multicolumn{3}{c}{" + " ".join("%+.3f" % x for x in d) + "}"]
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{ROAD++, all four folds of the 2:1:1 split} (every video is a test video in exactly one "
          r"fold; perception-only inputs). Budget-matched recall as in Table~\ref{tab:roadpp-detect} (thresholds on the "
          r"calibration half of val), per head the mean over the four folds; list: R + timing + the uncapped ranked "
          r"rule list with the noisy-OR score; GBM, Transformer (Tf.): the same atoms. Bottom: mean over heads, "
          r"mean $\pm$ sd over folds, and the paired difference per fold (folds 0--3).}",
          r"\label{" + label + "}", r"\end{table}"]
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
        + window_table(runs, note=n_main) + [""] + fold_table(a.sync) + [""] + fair_detect_table(runs, note=n_main) + [""] \
        + detect_table(runs, s=("d3hpsso", "d3hps", "d3hp"), s_boxes=("dbp",), label="tab:roadpp-detect-val", note=n_main) \
        + [""] + ap_table(runs, note=n_main) + [""] + list_table(runs, note=n_main) + [""] + fill_table(runs, note=n_main) \
        + ["", "% ---- appendix: pedestrian heads (noisy labels) ----"] + ped_tables(runs, n_main) + [""] \
        + gate_table(runs, note=n_main) \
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
