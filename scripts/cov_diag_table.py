"""(2026-12-18) Summary of the list coverage diagnosis (prim_rules --pr_cov_diag, rpp_heads COV=1): per head the test
onsets by the first stage that covers them (R / list, no frame, kept not listed, mined but dropped on val, no mined
rule) and how many of each the GBM detects at its budget-1 val threshold. Reads the synced runs rph_<setting>d-<split>.
Usage: python3 scripts/cov_diag_table.py [--setting d3hpssofcnd] [--split s211f0] [--rules 5]"""
import argparse
import json
import re
from pathlib import Path

SYNC = Path(__file__).resolve().parents[1] / "src/exp_roadpp/output/roadpp/full/sync"
STAGES = ("R / list", "no frame", "kept", "mined", "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="d3hpssofcnd")
    ap.add_argument("--split", default="s211f0")
    ap.add_argument("--rules", type=int, default=5, help="top firing rules listed per head for the kept / mined stages")
    a = ap.parse_args()
    runs = {}
    for d in sorted(SYNC.glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        m = re.match(r"rph_([a-z0-9]+)-([a-z0-9]+)_(.+)$", j.get("tag") or "")
        if m and m.group(1) == a.setting and m.group(2) == a.split:
            cd = ((j.get("timing") or {}).get("cov_diag"))
            if cd:
                runs[m.group(3).replace("_", ":", 1)] = cd
    if not runs:
        print(f"no run with cov_diag for {a.setting} / {a.split}")
        return
    print("cells: test onsets (GBM detects at its budget-1 val threshold)\n")
    print("| head | onsets | " + " | ".join(STAGES) + " |")
    print("|" + "---|" * (len(STAGES) + 2))
    tot = {s: [0, 0] for s in STAGES}
    for h, cd in sorted(runs.items()):
        if "error" in cd:
            print(f"| {h} | error: {cd['error']} |")
            continue
        row = [h, str(cd["onsets"])]
        for s in STAGES:
            v = cd["stages"][s]
            g = v["gbm_detects"]
            tot[s][0] += v["onsets"]
            tot[s][1] += g or 0
            row.append(f"{v['onsets']} ({g if g is not None else '-'})")
        print("| " + " | ".join(row) + " |")
    n = sum(v[0] for v in tot.values())
    print("| **all** | " + str(n) + " | " + " | ".join(f"{tot[s][0]} ({tot[s][1]})" for s in STAGES) + " |")
    for h, cd in sorted(runs.items()):
        if "error" in cd:
            continue
        print(f"\n## {h}: list {cd['list_rules']}, kept not listed {cd['kept_not_list']}, mined not kept "
              f"{cd['mined_not_kept']}")
        for k in ("kept", "mined"):
            for r in cd["top_rules"].get(k, [])[:a.rules]:
                print(f"  {k:5s} {r['onsets']:3d} onsets | {r['rule']}")
        for k in ("none", "mined"):
            ex = [e for e in cd["examples"].get(k, []) if e.get("gbm")][:5]
            if ex:
                print(f"  examples {k}, GBM detects: " + ", ".join(f"{e['vid']}@{e['onset']}" for e in ex))


if __name__ == "__main__":
    main()
