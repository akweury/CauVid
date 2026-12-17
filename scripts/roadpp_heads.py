"""(2026-12-15) Every ROAD++ head with enough events: onsets per split as prim_rules counts them (ego: head_onsets of
each AV label; agents: <class>:<action label> per target track, agent_onsets, tracks >= MIN_TRACK frames, boxes >= --min_box_h).
Writes <out>/roadpp_heads.json (all counts) and prints the selected heads (train >= --min_train and test >=
--min_test onsets) on the last line, for scripts/rpp_heads.sh.
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline python scripts/roadpp_heads.py
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_A = {}
LIGHT_STATES = ("IncatLft", "IncatRht", "HazLit")      # not observable from boxes / tracks / lidar (L in the list)


def _winit(labels, with_loc):
    from src.exp_roadpp import prim_rules as pr
    acts = {n for n in pr.label_names(labels, "action") if n}
    if with_loc:
        acts |= {n for n in pr.label_names(labels, "loc") if n}
    _A.update(pr=pr, labels=labels, acts=acts)


def count(path):
    pr = _A["pr"]
    vid = Path(path).name[:-len("_gt.json")]
    T, agents, ego = pr.parse_video(json.loads(Path(path).read_text())["data"], _A["labels"])
    c = Counter()
    for a in {x for e in ego for x in e}:
        c[a] += len(pr.head_onsets(ego, a, T))
    for r in agents.values():
        if r["group"] == "tl":
            continue
        present = ~np.isnan(r["box"][:, 3])
        if present.sum() < pr.MIN_TRACK:
            continue
        for lab, v in r["lab"].items():
            if lab not in _A["acts"]:       # locations (VehLane, Jun, ...) are where an agent is, not what it does
                continue
            c[f"{r['cls']}:{lab}"] += len(pr.agent_onsets(v & present, present))
    return vid, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--split_dir", default="/storage-01/ml-jsha/CauVid_output/roadpp/full",
                    help="the output_dir of the runs (load_split: the same split as prim_rules --exp full)")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync")
    ap.add_argument("--split_file", default="",
                    help="(2026-12-17) a split json ({'splits': {train, val, test}}, e.g. meta/split_211_f0.json) "
                         "instead of the runs' default split; the counts go to roadpp_heads_<file stem>.json")
    ap.add_argument("--min_train", type=int, default=50)
    ap.add_argument("--min_test", type=int, default=20)
    ap.add_argument("--min_box_h", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--with_loc", action="store_true", help="also the location labels as heads")
    a = ap.parse_args()
    os.environ["PR_MIN_BOX_H"] = str(a.min_box_h)
    from src.exp_roadpp import prim_rules as pr
    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    split = (json.loads(Path(a.split_file).read_text())["splits"] if a.split_file
             else pr.load_split(Path(a.split_dir), ds))
    of = {v: s for s, vs in split.items() for v in vs}
    paths = [str(ds / "gt" / f"{v}_gt.json") for v in sorted(of) if (ds / "gt" / f"{v}_gt.json").exists()]
    tot = {s: Counter() for s in ("train", "val", "test")}
    with ProcessPoolExecutor(a.workers, initializer=_winit, initargs=(labels, a.with_loc)) as ex:
        for vid, c in ex.map(count, paths, chunksize=4):
            tot[of[vid]].update(c)
    heads = sorted(set().union(*tot.values()), key=lambda h: -tot["train"][h])
    rows = {h: {s: tot[s][h] for s in tot} for h in heads}
    # (2026-12-16, the user) light states (indicators, hazard lights) are not detected: a visual cue that boxes,
    # tracks and lidar do not carry, so no model on our inputs can see it
    light = [h for h in heads if h.split(":")[-1] in LIGHT_STATES]
    sel = [h for h in heads if rows[h]["train"] >= a.min_train and rows[h]["test"] >= a.min_test and h not in light]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = f"roadpp_heads_{Path(a.split_file).stem}.json" if a.split_file else "roadpp_heads.json"
    (out / fn).write_text(json.dumps({"min_train": a.min_train, "min_test": a.min_test,
                                                       "selected": sel, "onsets": rows}, indent=1))
    print("head | train / val / test onsets")
    for h in heads:
        print(f"{'*' if h in sel else 'L' if h in light else ' '} {h:28s} {rows[h]['train']:5d} {rows[h]['val']:5d} "
              f"{rows[h]['test']:5d}")
    print(f"[heads] {len(sel)} of {len(heads)} heads with train >= {a.min_train} and test >= {a.min_test} onsets "
          f"-> {out / fn}")
    print(" ".join(sel))


if __name__ == "__main__":
    main()
