#!/usr/bin/env python3
"""Per-video false alarms of two prim_rules reports, split by the confounding cell (role, cause, distractor) of each
test video (2026-12-11: which videos get the extra false alarms when R adds a rule?). Standard library only:

    python3 scripts/fp_by_cell.py <dataset dir> <report A .json> <report B .json> [system R|gbm|T]

The reports' `video_events` hold per test video [tp, fp, detected onsets, onsets, frames]; the dataset's
meta/results/<vid>.json the cell. Prints, per cell: videos, onsets, false alarms of A and of B.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    ds, fa, fb = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    sysk = sys.argv[4] if len(sys.argv) > 4 else "R"
    A = json.loads(Path(fa).read_text())["video_events"]
    B = json.loads(Path(fb).read_text())["video_events"]
    st = defaultdict(lambda: [0, 0, 0, 0, 0])
    for vid in sorted(set(A) | set(B)):
        rf = ds / "meta" / "results" / f"{vid}.json"
        c = json.loads(rf.read_text()).get("confound") if rf.exists() else None
        key = (c["role"], c["cause"], c["distractor"]) if c else ("?", None, None)
        a, b = (A.get(vid) or {}).get(sysk), (B.get(vid) or {}).get(sysk)
        s = st[key]
        s[0] += 1
        s[1] += (a or b or [0, 0, 0, 0])[3]
        s[2] += a[1] if a else 0
        s[3] += b[1] if b else 0
        s[4] += bool(b and a and b[1] > a[1])
    print(f"system {sysk}; A = {fa}\n            B = {fb}")
    print("role  cause distr | videos onsets | FA A | FA B | videos with more FA in B")
    for k in sorted(st, key=str):
        s = st[k]
        print(f"{k[0]:5s} {str(k[1]):5s} {str(k[2]):5s} | {s[0]:6d} {s[1]:6d} | {s[2]:4d} | {s[3]:4d} | {s[4]}")


if __name__ == "__main__":
    main()
