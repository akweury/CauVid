"""C2 grounding table (prim_rules --pr_why, 2026-12-23; scripts/why_c2.sh) -> docs/paper/why.md.

Per SUMO why dataset (the ego's AV-Brake onsets of the test videos with the candidate objects and their causes): does the
system name the object that caused the brake? Each candidate taken out of the input (its boxes deleted, every atom
recomputed), the alarms in the 2 s before the onset compared. Rules only = the main system (R alone or the ranked list,
budgets_list_pure); GBM = the reasoner swapped for a GBM on the same atoms, the rest of the system unchanged (a
component swap, not a race).
Main measure, the system-level but-for (strict), on the single-cause events the system detects at budget 1:
  nec    removing the cause leaves no alarm in the window (the alarm depends on the cause)
  spec   removing another candidate keeps the alarm (it does not depend on non-causes)
  top-1  the candidates whose removal leaves no alarm = G: |G & cause| / |G| (0 if G is empty)
  random 1 / candidates on the same events; both: the events both detect, rules - GBM [95 % bootstrap]
Graded (secondary, the old why_eval style): blamed = the candidate whose removal removes the most alarm frames, ties by
the score drop - rewards any small dependence (a GBM's P moves with every object: with 1-2 candidates per event a free
hit); score level = every event, the largest drop of the window's mean score (a rule system without firing rules has no
score: 'none').
Truths: injected (the agents of the generator's injected rules R1 / R3 that fired toward the brake; exact) and but-for
(the brake is gone in the re-simulation without the object; noisier). Standard library only."""
import argparse
import glob
import json
import os
import random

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


def mean(v):
    return sum(v) / len(v) if v else None


def paired_ci(a, b, boot=2000, seed=0):
    n = len(a)
    if not n:
        return None
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return [sum(d) / n, ms[int(0.025 * boot)], ms[int(0.975 * boot) - 1]]


def ci(c):
    return "-" if not c else f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"


def strict(W, tk, B, sy, kind=None):
    """The system-level but-for from the records: single-cause events sy detects at B (cause kind = kind)."""
    hits, nec, spec, rnd = {}, [], [], []
    for i, r in enumerate(W.get("records") or []):
        tr = set((r.get("truth") or {}).get(tk) or [])
        d = ((r.get("dec") or {}).get(B) or {}).get(sy)
        if len(tr) != 1 or not d:
            continue
        kill, c = d.get("kill") or {}, next(iter(tr))
        if c not in kill or (kind is not None and r["cands"].get(c) != kind):
            continue
        gone = [k for k, v in kill.items() if v >= 1.0]
        hits[i] = len(set(gone) & tr) / len(gone) if gone else 0.0
        nec.append(kill[c] >= 1.0)
        spec += [v < 1.0 for k, v in kill.items() if k != c]
        rnd.append(1.0 / max(len(r["cands"]), 1))
    return {"n": len(hits), "nec": mean(nec), "spec": mean(spec), "n_spec": len(spec),
            "top1": mean(list(hits.values())), "random": mean(rnd), "hits": hits}


def s_cell(S):
    return "-" if not S or not S["n"] else f"{S['n']} / {p(S['nec'])} / {p(S['spec'])} / {p(S['top1'])}"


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
        if W and W.get("records"):
            runs[e] = (J, W)
        else:
            print(f"[why_table] {e}: no run with tag {a.prefix + e + a.suffix} (or no C2 result)")
    md = ["# C2 grounded: does the system name the object that caused the brake? (SUMO why datasets)", "",
          __doc__.split("\n\n", 1)[1].rsplit("Standard library", 1)[0].strip(), "",
          f"Runs: `{a.prefix}<exp>{a.suffix}` (scripts/why_c2.sh). Red light: runs before the fix of 2026-12-23 evening "
          f"(no 'tl_edit' in the JSON) turned it green only (invisible without colour labels), later ones delete the "
          f"signal head's boxes; 'causes in input' counted dropped atoms before the fix.", ""]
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
               f"Strict (system-level but-for), budget {B1}; cells: n / nec / spec / top-1.", "",
               "| dataset | events (single) | causes in input | rules only | GBM | both: n, rules - GBM top-1 | random "
               f"(rules / GBM events) | @{B2} top-1: rules / GBM (n) | tl edit |", "|" + "---|" * 9]
        pool = {sy: {"n": 0, "nec": 0.0, "spec": 0.0, "n_spec": 0, "top1": 0.0} for sy in ("rules", "gbm")}
        pairs = [[], []]
        for e, J, W, R in rows:
            S = {sy: strict(W, tk, B1, sy) for sy in ("rules", "gbm")}
            S2 = {sy: strict(W, tk, B2, sy) for sy in ("rules", "gbm")} if B2 else {}
            both = sorted(set(S["rules"]["hits"]) & set(S["gbm"]["hits"]))
            a_ = [S["rules"]["hits"][i] for i in both]
            b_ = [S["gbm"]["hits"][i] for i in both]
            pairs[0] += a_
            pairs[1] += b_
            for sy in ("rules", "gbm"):
                q = S[sy]
                if q["n"]:
                    pool[sy]["n"] += q["n"]
                    pool[sy]["nec"] += q["nec"] * q["n"]
                    pool[sy]["top1"] += q["top1"] * q["n"]
                if q["n_spec"]:
                    pool[sy]["n_spec"] += q["n_spec"]
                    pool[sy]["spec"] += q["spec"] * q["n_spec"]
            md.append(f"| {e} | {R['n']} ({R.get('n_single')}) | {p(R.get('in_input'))} | {s_cell(S['rules'])} "
                      f"| {s_cell(S['gbm'])} | {len(both)}, {ci(paired_ci(a_, b_))} | {p(S['rules']['random'])} / "
                      f"{p(S['gbm']['random'])} | "
                      + (f"{p(S2['rules']['top1'])} / {p(S2['gbm']['top1'])} ({S2['rules']['n']} / {S2['gbm']['n']})"
                         if S2 else "-") + f" | {W.get('tl_edit', 'green')} |")
        if len(rows) > 1:
            cell = lambda q: (f"{q['n']} / {p(q['nec'] / q['n'])} / {p(q['spec'] / q['n_spec'] if q['n_spec'] else None)}"
                              f" / {p(q['top1'] / q['n'])}") if q["n"] else "-"
            md.append(f"| pooled | {sum(R['n'] for *_r, R in rows)} | | {cell(pool['rules'])} | {cell(pool['gbm'])} | "
                      f"{len(pairs[0])}, {ci(paired_ci(*pairs))} | | | |")
        md += ["", f"Graded and score level (secondary), budget {B1}:", "",
               "| dataset | rules: det / top-1 (none) | GBM: det / top-1 (none) | score level rules / GBM (rules none) | "
               "lead first / nearest / random (all events) | rules expl names a cause |", "|" + "---|" * 6]
        for e, J, W, R in rows:
            d1 = (R.get("budgets") or {}).get(B1) or {}
            sc, bs = R.get("score") or {}, R.get("base") or {}
            g = lambda d: "-" if not d else f"{d.get('det')} / {p(d.get('acc'))} ({p(d.get('none'))})"
            md.append(f"| {e} | {g(d1.get('rules'))} | {g(d1.get('gbm'))} | {p((sc.get('rules') or {}).get('acc'))} / "
                      f"{p((sc.get('gbm') or {}).get('acc'))} ({p((sc.get('rules') or {}).get('none'))}) | "
                      f"{p(bs.get('lead_first'))} / {p(bs.get('nearest'))} / {p(bs.get('random'))} | "
                      f"{p((d1.get('rules') or {}).get('expl_true'))} |")
        md.append("")
        e0, J0, W0, R0 = max(rows, key=lambda x: x[3]["n"])
        kinds = sorted((R0.get("by_kind") or {}).items(), key=lambda x: -x[1].get("n", 0))
        if kinds:
            md += [f"By cause kind ({e0}, {tname}, strict, budget {B1}):", "",
                   "| kind | events | in input | rules only: n / nec / spec / top-1 | GBM: n / nec / spec / top-1 |",
                   "|" + "---|" * 5]
            for kd, v in kinds:
                md.append(f"| {kd} | {v.get('n')} | {p(v.get('in_input'))} | {s_cell(strict(W0, tk, B1, 'rules', kd))} | "
                          f"{s_cell(strict(W0, tk, B1, 'gbm', kd))} |")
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
