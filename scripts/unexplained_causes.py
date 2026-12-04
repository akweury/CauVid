#!/usr/bin/env python3
"""Which brake causes do the sparse rules leave unexplained? (2026-12-04, the user). Per dataset (L0s, L1) and rule
set (base, onset atoms, unified), every test AV-Brake onset of the ego gets its scene category from brake_causes
(SUMO truth, tier C, for the analysis only) and counts as explained unless the sparse run lists it as unexplained
(sparse_rules.json "unexplained": video / agent / onset frame; matched within TOL frames). Table: per category, the
test onsets and the share the rules explain -> which missing predicate costs the most (distance to the stop line,
to the junction, a pedestrian in the path, the lead gap) and which part should stay unexplained (open road: SUMO's
random dawdling). Standard library only, no GPU, no docker; reads the shared disk.

    python3 scripts/unexplained_causes.py
Writes sumo_ped_l1/sync/<time>_unexplained_causes/summary.md (sync_results.sh -e sumo_ped_l1).
"""
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/storage-01/ml-jsha/CauVid_output/roadpp"
TOL = 5                 # frames between the sparse run's onset frame and brake_causes' onset
HEAD = "av:AV-Brake"
DATASETS = [("L0s", "sumo_ped_l0s", [("base", "*_pedl0s"), ("onset", "*_l0sdur"), ("unified", "*_l0su"),
                                    ("onset+geosize", "*_l0sdz"), ("unified+bp onsets", "*_l0suo"),
                                    ("+junction reach", "*_l0sur")]),
            ("L1", "sumo_ped_l1", [("base", "*_pedl1"), ("onset", "*_l1dur"), ("unified", "*_l1u"),
                                  ("onset+geosize", "*_l1dz"), ("unified+bp onsets", "*_l1uo"),
                                  ("+junction reach", "*_l1ur")])]
SHORT = {"R1 pedestrian (injected)": "R1", "R3 lead brakes (injected)": "R3", "other injected rule": "other inj.",
         "red / amber light": "red", "slower lead": "lead", "pedestrian ahead (no R1)": "ped (no R1)",
         "in junction, turning": "in jun. turn", "in junction, straight": "in jun. str.", "approach, turning":
         "appr. turn", "approach, straight": "appr. str.", "after junction": "after jun.", "car following": "follow",
         "open road": "open road"}
ORDER = ("R1 pedestrian (injected)", "R3 lead brakes (injected)", "other injected rule", "red / amber light",
         "slower lead", "pedestrian ahead (no R1)", "in junction, turning", "in junction, straight",
         "approach, turning", "approach, straight", "after junction", "car following", "open road")
NEEDS = {"R1 pedestrian (injected)": "injected rule", "R3 lead brakes (injected)": "injected rule",
         "red / amber light": "distance to the stop line + light", "slower lead": "lead gap / closing speed",
         "pedestrian ahead (no R1)": "pedestrian in the path, distance", "approach, straight": "distance to the junction + speed",
         "approach, turning": "distance to the junction + turn", "in junction, straight": "junction geometry",
         "in junction, turning": "junction geometry", "after junction": "-",
         "car following": "lead gap / closing (decelerating lead)", "open road": "none (random dawdling)"}


def newest(pattern, keep=lambda f: True):
    fs = sorted(f for f in glob.glob(pattern) if keep(f))
    return fs[-1] if fs else None


def sparse_of(exp, rules):
    def keep(f):
        try:
            a = json.load(open(f))["args"]
        except (OSError, ValueError, KeyError):
            return False
        return a.get("sp_rules") == rules and a.get("sp_definitional", "exclude") == "exclude"
    f = newest(os.path.join(ROOT, exp, "sync", "*_sparse_rules_*", "sparse_rules.json"), keep)
    return (f, json.load(open(f))["heads"].get(HEAD)) if f else (None, None)


def test_videos(exp):
    f = os.path.join(ROOT, exp, "step_dataset_output", "atoms", "split.json")
    try:
        return set(json.load(open(f))["splits"]["test"])
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"[unexplained] {exp}: cannot read the test split {f} ({e}); run on a machine with the atoms")


def main():
    md = ["# Unexplained AV-Brake onsets by cause (test)", "",
          "Cause = brake_causes' scene category (SUMO truth, analysis only). Explained = flagged by >= 1 selected "
          f"sparse rule (val selects, test reports); matched within {TOL} frames. Cells: explained share (onsets).", ""]
    for label, exp, sets in DATASETS:
        bc = newest(os.path.join(ROOT, exp, "sync", "*_brake_causes", "brake_causes.json"))
        if not bc:
            md += [f"## {label} ({exp})", "", "no brake_causes.json", ""]
            continue
        test = test_videos(exp)
        rows = [r for r in json.load(open(bc))["rows"] if r["vid"] in test]
        cats = Counter(r["category"] for r in rows)
        cols, notes, mats = [], [], []
        for name, rules in sets:
            f, h = sparse_of(exp, rules)
            if h is None:
                notes.append(f"{name} (`{rules}`): no sparse run")
                continue
            un = defaultdict(list)
            for u in h["unexplained"]:
                if int(u["agent"]) == 0:
                    un[u["video"]].append(int(u["onset"]))
            missed = [any(abs(o - int(r["onset"])) <= TOL for o in un.get(r["vid"], ())) for r in rows]
            matched = sum(any(abs(o - int(r["onset"])) <= TOL for r in rows if r["vid"] == v) for v, os_ in un.items()
                          for o in os_)
            n_un = sum(len(v) for v in un.values())
            cols.append((name, missed))
            if "explained" in h:
                mats.append((name, h))
            notes.append(f"{name} (`{rules}`, {len(h['rules'])} rules, test P {h['precision']:.3f}, R {h['recall']:.3f}): "
                         f"{h['test_onsets']} sparse test onsets, {len(rows)} brake_causes test onsets; "
                         f"{matched}/{n_un} unexplained onsets matched a brake_causes onset "
                         f"[{os.path.basename(os.path.dirname(f))}]")
        md += [f"## {label} ({exp})", "", "| cause | test onsets | share | " + " | ".join(c for c, _ in cols) +
               " | missing predicate |", "|---|---|---|" + "---|" * len(cols) + "---|"]
        for cat in [c for c in ORDER if c in cats] + sorted(set(cats) - set(ORDER)):
            idx = [i for i, r in enumerate(rows) if r["category"] == cat]
            cells = []
            for _name, missed in cols:
                ex = sum(not missed[i] for i in idx)
                cells.append(f"{ex / len(idx):.2f} ({ex})")
            md.append(f"| {cat} | {len(idx)} | {len(idx) / len(rows):.3f} | " + " | ".join(cells) +
                      f" | {NEEDS.get(cat, '-')} |")
        tot = [f"{sum(not m for m in missed) / max(len(rows), 1):.2f} ({sum(not m for m in missed)})" for _n, missed in cols]
        md += [f"| **all** | {len(rows)} | 1 | " + " | ".join(tot) + " | |", ""]
        # Of the unexplained onsets: the share per cause (where the remaining recall is).
        for name, missed in cols:
            c = Counter(rows[i]["category"] for i, m in enumerate(missed) if m)
            n = max(sum(c.values()), 1)
            md.append(f"- {name}, unexplained by cause: " + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common()))
        md += [""] + [f"- {n}" for n in notes] + [f"- brake_causes: `{bc}`", ""]
        # Rule x cause: per selected rule, the causes of the test onsets it flags (does the rule mean what it says?).
        for name, h in mats:
            cat_of = {}
            for r in rows:
                cat_of.setdefault(r["vid"], []).append((int(r["onset"]), r["category"]))
            per_rule = defaultdict(Counter)
            for e in h["explained"]:
                if int(e["agent"]) != 0:
                    continue
                near = [c for o, c in cat_of.get(e["video"], ()) if abs(o - int(e["onset"])) <= TOL]
                for k in e["rules"]:
                    per_rule[k][near[0] if near else "no category"] += 1
            used = [c for c in ORDER if any(per_rule[k][c] for k in per_rule)]
            md += [f"### {label}, {name}: rule x cause (test onsets each selected rule flags)", "",
                   "| # | rule | " + " | ".join(SHORT.get(c, c) for c in used) + " | main cause |",
                   "|---|---|" + "---|" * len(used) + "---|"]
            for k, rule in enumerate(h["rules"], 1):
                c = per_rule[k]
                n = max(sum(c.values()), 1)
                top = c.most_common(1)[0] if c else ("-", 0)
                md.append(f"| {k} | {rule['text']} | " + " | ".join(str(c[x]) if c[x] else "" for x in used) +
                          f" | {SHORT.get(top[0], top[0])} {top[1] / n:.0%} |")
            md.append("")
    out = os.path.join(ROOT, "sumo_ped_l1", "sync", time.strftime("%Y%m%d-%H%M%S") + "_unexplained_causes")
    os.makedirs(out, exist_ok=True)
    text = "\n".join(md) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(text)
    print(text)
    print(f"[unexplained] {out}/summary.md")


if __name__ == "__main__":
    main()
