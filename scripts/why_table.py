"""C2 grounding table (prim_rules --pr_why, 2026-12-23; scripts/why_c2.sh) -> docs/paper/why.md.

Per SUMO why dataset (the ego's AV-Brake onsets of the test videos with the candidate objects and their causes): does the
system name the object that caused the brake? Each candidate taken out of the input (atoms recomputed), the alarms in
the 2 s before the onset compared. Rules only = the main system (R alone or the ranked list, budgets_list_pure); GBM =
the reasoner swapped for a GBM on the same atoms, the rest of the system unchanged (a component swap, not a race).
  top-1 @B   the events the system detects at budget B: blamed = the candidate whose removal removes the most alarm
             frames (ties fractional); none removes any: a miss
  both       the events both detect: paired difference rules - GBM [95 % bootstrap]
  score      every event: the largest drop of the window's mean score (the old why_eval protocol)
  expl       the rules' own explanations (per alarm frame its rules): share whose rules include one stopped by
             removing a cause
Truths: injected (the agents of the generator's injected rules that fired toward the brake; exact) and but-for (the
brake is gone in the re-simulation without the object; noisier). Standard library only."""
import argparse
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "exp_roadpp", "output", "roadpp")
EXPS = ["sumo_maps_v8", "sumo_ped_l1", "sumo_ped_l0s", "sumo_ped_l0"]


def newest(pattern, tag):
    best = None
    for f in sorted(glob.glob(pattern)):        # (folders start with the time: the last match is the newest)
        with open(f) as fh:
            if f'"tag": "{tag}"' in fh.read(4000):
                best = f
    return json.load(open(best)) if best else None


def p(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def ci(c):
    return "-" if not c else f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"


def det_acc(d):
    return "-" if not d else f"{d.get('det')} / {p(d.get('acc'))}"


def acc_row(J, key, B, sub):
    for r in ((J or {}).get("timing") or {}).get(key) or []:
        if abs(float(r.get("budget", -1)) - B) < 1e-9:
            t = r.get(sub) or {}
            if "event_recall" in t:
                return f"{t['event_recall']:.2f} / {t['fa_per_min']:.2f}"
    return "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default=",".join(EXPS))
    ap.add_argument("--prefix", default="why_", help="run tag = prefix + exp + suffix")
    ap.add_argument("--suffix", default="", help="e.g. _d20 (DELAY=20 runs)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "paper",
                                                  "why.md"))
    a = ap.parse_args()
    runs = {}
    for e in [x for x in a.exps.split(",") if x]:
        J = newest(os.path.join(a.root, e, "sync", "*", "prim_rules.json"), a.prefix + e + a.suffix)
        W = ((J or {}).get("timing") or {}).get("why")
        if W:
            runs[e] = (J, W)
        else:
            print(f"[why_table] {e}: no run with tag {a.prefix + e + a.suffix} (or no C2 result)")
    md = ["# C2 grounded: does the system name the object that caused the brake? (SUMO why datasets)", "",
          __doc__.split("\n\n", 1)[1].rsplit("Standard library", 1)[0].strip(), "",
          f"Runs: `{a.prefix}<exp>{a.suffix}` (scripts/why_c2.sh).", ""]
    if not runs:
        md += ["(no results yet)"]
    for tk, tname in (("injected", "injected causes"), ("butfor", "but-for causes")):
        rows = [(e, J, W, (W.get("truth") or {}).get(tk) or {}) for e, (J, W) in runs.items()]
        rows = [x for x in rows if x[3].get("n")]
        if not rows:
            continue
        Bs = sorted({b for *_r, R in rows for b in (R.get("budgets") or {})}, key=float, reverse=True)
        B1 = Bs[0] if Bs else None
        B2 = Bs[1] if len(Bs) > 1 else None
        md += [f"## Truth: {tname}", "",
               f"| dataset | events (single) | causes in input | rules only @{B1}: det / top-1 | GBM @{B1}: det / top-1 "
               f"| both @{B1}: n, rules - GBM | @{B2}: rules / GBM top-1 | score: rules / GBM | lead first / nearest "
               f"/ random | rules expl names a cause @{B1} |", "|" + "---|" * 10]
        tot = {}
        for e, J, W, R in rows:
            d1 = (R.get("budgets") or {}).get(B1) or {}
            d2 = (R.get("budgets") or {}).get(B2) or {}
            sc, bs = R.get("score") or {}, R.get("base") or {}
            both = d1.get("both") or {}
            md.append(f"| {e} | {R['n']} ({R.get('n_single')}) | {p(R.get('in_input'))} | {det_acc(d1.get('rules'))} "
                      f"| {det_acc(d1.get('gbm'))} | {both.get('n', '-')}, {ci(both.get('rules_minus_gbm'))} "
                      f"| {p((d2.get('rules') or {}).get('acc'))} / {p((d2.get('gbm') or {}).get('acc'))} "
                      f"| {p((sc.get('rules') or {}).get('acc'))} / {p((sc.get('gbm') or {}).get('acc'))} "
                      f"| {p(bs.get('lead_first'))} / {p(bs.get('nearest'))} / {p(bs.get('random'))} "
                      f"| {p((d1.get('rules') or {}).get('expl_true'))} |")
            n = R["n"]                  # pooled: event-weighted means
            for k, v in (("rules_sc", (sc.get("rules") or {}).get("acc")), ("gbm_sc", (sc.get("gbm") or {}).get("acc")),
                         ("lf", bs.get("lead_first")), ("nr", bs.get("nearest")), ("rnd", bs.get("random"))):
                if v is not None:
                    tot.setdefault(k, [0.0, 0])
                    tot[k][0] += v * n
                    tot[k][1] += n
            for sy in ("rules", "gbm"):
                dd = d1.get(sy) or {}
                if dd.get("acc") is not None:
                    tot.setdefault(f"{sy}_1", [0.0, 0])
                    tot[f"{sy}_1"][0] += dd["acc"] * dd["det"]
                    tot[f"{sy}_1"][1] += dd["det"]
        if len(rows) > 1:
            g = lambda k: p(tot[k][0] / tot[k][1]) if tot.get(k, [0, 0])[1] else "-"
            md.append(f"| pooled | {sum(R['n'] for *_r, R in rows)} | | {tot.get('rules_1', [0, 0])[1]} / "
                      f"{g('rules_1')} | {tot.get('gbm_1', [0, 0])[1]} / {g('gbm_1')} | | | {g('rules_sc')} / "
                      f"{g('gbm_sc')} | {g('lf')} / {g('nr')} / {g('rnd')} | |")
        md.append("")
        e0, J0, W0, R0 = max(rows, key=lambda x: x[3]["n"])
        bk = R0.get("by_kind") or {}
        if bk:
            md += [f"By cause kind ({e0}, {tname}):", "",
                   f"| kind | events | in input | rules only @{B1}: det / top-1 | GBM @{B1}: det / top-1 | score: rules / "
                   f"GBM | lead first |", "|" + "---|" * 7]
            for kd, v in sorted(bk.items(), key=lambda x: -x[1].get("n", 0)):
                r1, g1 = v.get(f"rules@{B1}") or [None, None], v.get(f"gbm@{B1}") or [None, None]
                md.append(f"| {kd} | {v.get('n')} | {p(v.get('in_input'))} | {r1[0]} / {p(r1[1])} | {g1[0]} / "
                          f"{p(g1[1])} | {p(v.get('score_rules'))} / {p(v.get('score_gbm'))} | {p(v.get('lead_first'))} |")
            md.append("")
    if runs:
        md += ["## AV-Brake detection of the same runs (test recall / FA per min)", "",
               "| dataset | rules only @1 | GBM @1 | rules only @0.25 | GBM @0.25 | system @1 / @0.25 |", "|" + "---|" * 6]
        for e, (J, W) in runs.items():
            ops = W.get("ops") or {}
            md.append(f"| {e} | {acc_row(J, 'budgets_list_pure', 1.0, 'timed')} | {acc_row(J, 'budgets', 1.0, 'gbm_val')} "
                      f"| {acc_row(J, 'budgets_list_pure', 0.25, 'timed')} | {acc_row(J, 'budgets', 0.25, 'gbm_val')} "
                      f"| {(ops.get('1.0') or {}).get('system')} / {(ops.get('0.25') or {}).get('system')} |")
        md.append("")
        e0, (J0, W0) = max(runs.items(), key=lambda x: (x[1][1].get("truth") or {}).get("injected", {}).get("n", 0))
        ex = (W0.get("examples") or [])[:4]
        if ex:
            md += [f"## Examples ({e0}, first budget; the rules of one alarm frame, each with the objects whose removal "
                   f"stops it)", ""]
            for x in ex:
                md.append(f"- {x['vid']} @ {x['o']}: injected {', '.join(x['truth'].get('injected') or []) or '-'}; "
                          f"but-for {', '.join(x['truth'].get('butfor') or []) or '-'}; rules blame "
                          f"{', '.join(x.get('rules_blame') or []) or 'none'}; GBM blames "
                          f"{', '.join(x.get('gbm_blame') or []) or 'none'} ({x.get('alarm_frames')} alarm frames)")
                for t, g in x.get("expl") or []:
                    md.append(f"  - `{t}` -> {', '.join(g) or 'no candidate'}")
            md.append("")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"[why_table] {len(runs)} datasets -> {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
