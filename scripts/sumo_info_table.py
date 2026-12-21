"""(2026-12-22) SUMO information ablation table (scripts/sumo_info.sh): per horizon, head and information configuration
the test frame AP (threshold-free: unaffected by the GBM score saturation) of R + T + ranked list and of the GBM on the
same atoms, and the budget-matched recall area over FA/min (0, 1] of both.

Reading: the gain of a configuration over P = the value of that information for the head at that horizon; when P and
the GBM are both low but AM is high, the head is information-limited under ROAD++-like inputs, not model-limited.
Usage: python scripts/sumo_info_table.py [--exp sumo_ped_l2] [--out docs/paper/sumo_info.md]"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadpp_det_table as T  # noqa: E402

CFG_ORDER = ["P", "PI", "PT", "PL", "PA", "PM", "A", "AMa", "AMl", "AMi", "AMt", "AM", "O"]
CFG_NAME = {"P": "P", "PI": "P+ind", "PT": "P+light", "PL": "P+loc", "PA": "P+act", "PM": "P+map", "A": "A",
            "AMa": "AM-act", "AMl": "AM-loc", "AMi": "AM-ind", "AMt": "AM-light", "AM": "AM", "O": "O (oracle)"}
HZ = [("d", "detect [o, o+2 s)"), ("a", "anticipate [o-2 s, o)"), ("f1", "forecast [o-3 s, o-1 s)"),
      ("f", "forecast [o-4 s, o-2 s)"),
      ("f6", "far [o-6 s, o-4 s)")]
NATIVE = {"AV-Stop", "AV-Mov", "Car:Stop", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft"}


def collect(sync):
    """{(cfg, hz, head): run} of the si_ runs (the latest per key wins); QUICK runs (suffix q) only without a full one."""
    found = {}
    for d in sorted(Path(sync).glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if not f.exists():
            continue
        tag = json.loads(f.read_text()).get("tag") or ""
        m = re.match(r"si_([A-Za-z]+)_(d|a|f1|f|f6)(q?)_(.+)$", tag)
        if not m:
            continue
        c, z, q, h = m.groups()
        h = h.replace("_", ":", 1) if "_" in h else h
        if q and (c, z, h, "") in found:
            continue
        found[(c, z, h, q)] = d
    out = {}
    for (c, z, h, q), d in found.items():
        if q and (c, z, h, "") in found:
            continue
        try:
            out[(c, z, h)] = T.read_run(d)
        except Exception as e:      # (an unfinished run)
            print(f"[si_table] skip {d.name}: {e}")
    return out


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="sumo_ped_l2")
    ap.add_argument("--sync", default=None)
    ap.add_argument("--out", default="docs/paper/sumo_info.md")
    a = ap.parse_args()
    sync = a.sync or f"src/exp_roadpp/output/roadpp/{a.exp}/sync"
    R = collect(sync)
    cfgs = [c for c in CFG_ORDER if any(k[0] == c for k in R)]
    heads = sorted({k[2] for k in R}, key=lambda h: (h not in NATIVE, h))
    md = [f"# SUMO information ablation ({a.exp}; {len(R)} runs)", "",
          "Cells: test frame AP of R + T + list / of the GBM (same atoms); area: budget-matched recall over FA/min "
          "(0, 1], list / GBM. P = ROAD++-like perception (boxes, tracks, depth, ego odometry); A = + every annotation "
          "family; AM = + map / right of way / navigation. Brake heads (*) contain injected label-defined rules.", ""]
    for z, zname in HZ:
        if not any(k[1] == z for k in R):
            continue
        md += [f"## {zname}", "", "| head | onsets | " + " | ".join(CFG_NAME[c] for c in cfgs) + " |",
               "|---|---|" + "---|" * len(cfgs)]
        means = {c: [] for c in cfgs}
        for h in heads:
            cells, n_on = [], None
            for c in cfgs:
                r = R.get((c, z, h))
                if r is None:
                    cells.append("")
                    continue
                n_on = n_on or r["test_onsets"]
                fl, fb = r["fap"].get("rules_list"), r["fap"].get("base")
                al, ab = T.matched_auc(r["pts"]["list"]), T.matched_auc(r["pts"]["base"])
                cells.append(f"{fmt(fl)} / {fmt(fb)} <sub>{fmt(al)} / {fmt(ab)}</sub>")
                if h in NATIVE and fl is not None and fb is not None:
                    means[c].append((fl, fb, al or 0.0, ab or 0.0))
            md.append(f"| {h}{'' if h in NATIVE else '*'} | {n_on if n_on is not None else '-'} | "
                      + " | ".join(cells) + " |")
        row = []
        for c in cfgs:
            v = means[c]
            row.append("" if not v else " / ".join(fmt(sum(x[i] for x in v) / len(v)) for i in (0, 1))
                       + f" <sub>{fmt(sum(x[2] for x in v) / len(v))} / {fmt(sum(x[3] for x in v) / len(v))}"
                       + (f" ({len(v)})" if len(v) != len(NATIVE) else "") + "</sub>")
        md += ["| mean, native heads | | " + " | ".join(row) + " |", ""]
    Path(a.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[si_table] -> {a.out}")


if __name__ == "__main__":
    main()
