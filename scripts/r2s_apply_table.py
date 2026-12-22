#!/usr/bin/env python3
"""(2026-12-22) Real to sim, G5: do the rules learned on ROAD++ work on SUMO without relearning? Per head:
  ROAD++    the source run on its own test (rph_d3hpssofcnlrq-s211f0_<head>: R + timing + list, val thresholds)
  transfer  its R and list on the SUMO test (scripts/r2s_apply.sh, r2s_apply.json): rules transferable, R alone,
            R + list with theta / tau on SUMO val, the source's tau zero-shot, frame AP
  native    the rules learned on SUMO in the same language (scripts/r2s_align.sh, r2s_<exp>_<head>)
Event recall / FA per min at the budgets --budgets. Standard library only.
  python3 scripts/r2s_apply_table.py [--exp sumo_ped_l2] [--out docs/paper/r2s_apply.md]
"""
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


def at(rows, B, key="timed"):
    """recall / FA per min of the budget row B ("-" if none)."""
    for r in rows or []:
        if abs(float(r.get("budget", -1)) - B) < 1e-9:
            t = r.get(key) or {}
            if "event_recall" in t:
                return f"{t['event_recall']:.2f} / {t['fa_per_min']:.2f}"
    return "-"


def f2(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="sumo_ped_l2")
    ap.add_argument("--src_prefix", default="rph_d3hpssofcnlrq-s211f0_")
    ap.add_argument("--budgets", default="0.25,1.0")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "paper",
                                                  "r2s_apply.md"))
    a = ap.parse_args()
    Bs = [float(x) for x in a.budgets.split(",")]
    sumo = os.path.join(ROOT, a.exp, "sync", "*", "*.json")
    full = os.path.join(ROOT, "full", "sync", "*", "prim_rules.json")
    md = [f"# Real to sim G5: ROAD++ rules on {a.exp} without relearning", "",
          "Cells: event recall / FA per min on test at the budget (thresholds on that dataset's val). ROAD++ and "
          "native: R + timing + list; transfer: R + list (no timing corrector), zero-shot: the source's own tau. "
          "Frame AP: R (+ timing) + list.", ""]
    hdr = ["head", "rules R / list transferable", "R alone P / R / FA (transfer)", "R chance P (q95) / R", "list score"]
    for B in Bs:
        hdr += [f"ROAD++ @{B:g}", f"transfer @{B:g}", f"zero-shot @{B:g}", f"native @{B:g}"]
    hdr += ["AP ROAD++", "AP transfer", "AP native", "AP chance"]
    md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    miss = {}
    for H in HEADS:
        T = H.replace(":", "_")
        tr = newest(sumo, f"r2sa_{a.exp}_{T}")
        src = newest(full, a.src_prefix + T)
        nat = newest(sumo, f"r2s_{a.exp}_{T}")
        if tr is None and src is None and nat is None:
            continue
        row = [H]
        if tr:
            cv, Rt = tr["coverage"], tr["R"]["test"]
            ch = (tr.get("chance") or {}).get("R_test")
            row += [f"{cv['R'][0]}/{cv['R'][1]} / {cv['list'][0]}/{cv['list'][1]}",
                    f"{Rt['event_precision']:.2f} / {Rt['event_recall']:.2f} / {Rt['fa_per_min']:.2f}",
                    f"{ch['event_precision']:.2f} ({ch['q95_precision']:.2f}) / {ch['event_recall']:.2f}" if ch else "-",
                    cv["list_score"]]
            miss[H] = list(cv.get("missing", {}).items())[:6]
        else:
            row += ["-", "-", "-", "-"]
        stm = (src or {}).get("timing") or {}
        ntm = (nat or {}).get("timing") or {}
        for B in Bs:
            row += [at(stm.get("budgets_list"), B), at((tr or {}).get("budgets_list"), B),
                    at((tr or {}).get("zero_shot"), B, "test"), at(ntm.get("budgets_list"), B)]
        row += [f2((stm.get("frame_ap") or {}).get("rules_list")), f2(((tr or {}).get("frame_ap") or {}).get("rules_list")),
                f2((ntm.get("frame_ap") or {}).get("rules_list")),
                f2(((tr or {}).get("chance") or {}).get("frame_ap_prevalence"))]
        md.append("| " + " | ".join(row) + " |")
    # (CROSS=1 runs) wrong-head control: rows = target head, columns = the head whose ROAD++ rules are applied
    cross = {}
    for H in HEADS:
        for S in HEADS:
            T, TS = H.replace(":", "_"), S.replace(":", "_")
            r = newest(sumo, f"r2sa_{a.exp}_{T}") if S == H else newest(sumo, f"r2sx_{a.exp}_{T}_from_{TS}")
            if r is not None:
                cross[(H, S)] = r
    if any(h != s_ for h, s_ in cross):
        cols = [S for S in HEADS if any(k[1] == S for k in cross)]
        md += ["", "Wrong-head control (rows: target head on SUMO; columns: the ROAD++ head whose rules are applied; "
               "diagonal = the head's own rules). Cell: frame AP (R + list) / R event precision / R recall; chance: "
               "frame AP = positive share, P = shifted alarms of the own rules.", "",
               "| target \\ rules of | " + " | ".join(cols) + " | chance AP / P |", "|---|" + "---|" * (len(cols) + 1)]
        for H in HEADS:
            if not any(k[0] == H for k in cross):
                continue
            cells = []
            for S in cols:
                r = cross.get((H, S))
                if r is None:
                    cells.append("")
                    continue
                Rt = r["R"]["test"]
                c = f"{f2(r['frame_ap']['rules_list'])} / {Rt['event_precision']:.2f} / {Rt['event_recall']:.2f}"
                cells.append(f"**{c}**" if S == H else c)
            d = cross.get((H, H)) or {}
            ch = d.get("chance") or {}
            chs = (f"{f2(ch.get('frame_ap_prevalence'))} / {ch['R_test']['event_precision']:.2f}"
                   if ch.get("R_test") else "-")
            md.append(f"| {H} | " + " | ".join(cells) + f" | {chs} |")
    if miss:
        md += ["", "Atoms missing on SUMO (rules left out), most frequent:", ""]
        md += [f"- {H}: " + (", ".join(f"`{k}` {v}" for k, v in m) or "none") for H, m in miss.items()]
    with open(a.out, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
