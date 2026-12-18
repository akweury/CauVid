"""Summary of scripts/label_gate.sh (2026-12-18): per head, gate and test labels the budget-matched recall of the
rules (R + timing), the rules + list and the GBM, and whether R names the annotator's cue (a self: box height /
distance literal: the bias made visible). Local (reads the synced runs):
  python scripts/label_gate_table.py [--sync src/exp_roadpp/output/roadpp/sumo_ped_l2/sync]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadpp_det_table as t  # noqa: E402

CUE = re.compile(r"self:(?:z[<>]|h[<>]|bottom[<>]|hw[<>]|grows|loom|closing)")   # distance / size cues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default="src/exp_roadpp/output/roadpp/sumo_ped_l2/sync")
    ap.add_argument("--out", default="docs/paper/label_gate.md")
    a = ap.parse_args()
    runs = {}
    for d in sorted(Path(a.sync).glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        m = re.match(r"lg_(g\d)_(gated|true)_(.+)$", j.get("tag") or "")
        if m:
            runs[m.groups()] = (d, j)                     # the latest run wins
    if not runs:
        raise SystemExit(f"[lgate] no lg_ runs in {a.sync}")
    f = lambda p, B=None: (f"{t.matched(p, B):.2f}" if B else f"{t.matched_auc(p):.2f}") if p else "--"
    md = ["# Simulated annotator bias (SUMO pedestrians, scripts/label_gate.sh)", "",
          "g0 clean, g1 deterministic distance gate, g2 soft gate. test = gated: the benchmark score; true: the "
          "behaviour. Budget-matched recall @0.25 / @1 FA/min and the area (FA <= 1). cue: R rules with a self: "
          "distance / size literal.", "",
          "| head | gate | test | onsets | R+T @.25 / @1 / area | +list @.25 / @1 / area | GBM @.25 / @1 / area | "
          "R rules | with cue |", "|---|---|---|---|---|---|---|---|---|"]
    texts = []
    for (g, te, h) in sorted(runs, key=lambda k: (k[2], k[0], k[1])):
        d, j = runs[(g, te, h)]
        r = t.read_run(d)
        R = [x["rule"] for x in ((j.get("rule_diag") or {}).get("rules") or [])]
        P = r["pts"]
        cells = [" / ".join([f(P.get(k), .25), f(P.get(k), 1.0), f(P.get(k))]) for k in ("rules", "list", "base")]
        md.append(f"| {h.replace('_', ':', 1)} | {g} | {te} | {r['test_onsets']} | " + " | ".join(cells)
                  + f" | {len(R)} | {sum(bool(CUE.search(x)) for x in R)} |")
        if te == "gated" or g == "g0":
            texts += ["", f"## {h.replace('_', ':', 1)} {g}: R", ""] + [f"- `{x}`" for x in R[:10]]
    Path(a.out).write_text("\n".join(md + texts) + "\n")
    print("\n".join(md))
    print(f"[lgate] -> {a.out}")


if __name__ == "__main__":
    main()
