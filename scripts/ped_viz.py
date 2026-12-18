"""Pedestrian onsets for a human look (2026-12-18, after ped_diag: most pedestrian onsets show no speed / heading
change in our inputs - what do the annotators mark?).

Per pedestrian head, a stratified random sample of annotated onsets (ped_diag.video_cases), rendered with rule_viz:
  seen_static   tracked >= 0.5 s before with 3D, no visible change (|dv| <= 0.3 m/s, heading <= 15 deg) - the puzzle
  seen_moving   tracked >= 0.5 s before with 3D, a visible change (the expected case)
  track_start   the pedestrian appears < 0.5 s before the onset
Clip [o - 3 s, o + 3 s]; left: the frame, the target (green: the head's label on), others (grey: vehicles, magenta:
pedestrians / cyclists); right: every annotated label of the target at this frame (incl. location labels the
perception-only models never see) with how long it has held, its 3D speed / position / box height; bottom: the
label's timeline. Writes <sync>/<time>_ped_viz/: <head>_<category>_<video>_<track>_f<frame>.mp4 / .png, index.md
(one row per clip with an empty "note" column for the observer), cases.json.

Server only:
  docker run ... python scripts/ped_viz.py --split /storage-01/ml-jsha/CauVid_output/roadpp/full/meta/split_211_f0.json
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ped_diag  # noqa: E402

FPS = 10
PRE, POST = 30, 30
HEADS = ("Xing", "Wait2X", "Mov", "MovTow")


def category(c):
    seen = c["since"] >= FPS // 2 and c["z3d"] >= 0.5
    if not seen:
        return "track_start" if c["since"] < FPS // 2 else "no3d"
    moving = (np.isfinite(c["dv"]) and c["dv"] > 0.3) or (np.isfinite(c["dhd"]) and c["dhd"] > 15)
    return "seen_moving" if moving else "seen_static"


def _f(x, fmt):
    return format(x, fmt) if x is not None and np.isfinite(x) else "-"


def build_case(job):
    """The rule_viz case of one onset (frames with boxes, labels, the panel's lines)."""
    path, labels, c, label = job
    from src.exp_roadpp import prim_rules as pr
    data = json.loads(Path(path).read_text())["data"]
    T, agents, _ego = pr.parse_video(data, labels)
    pr._G.pop("w3_ego", None)
    pr.add_headway(c["vid"], T, agents)
    r = agents[c["uid"]]
    t0, t1 = max(0, c["t"] - PRE), min(T, c["t"] + POST)
    dq = r.get("dq", {})
    nan = np.full(T, np.nan)
    V, Z, X = (np.asarray(dq.get(k, nan), float) for k in ("v_obj", "Z", "X"))
    held = {n: 0 for n in r["lab"]}
    for t in range(0, t0):
        for n, y in r["lab"].items():
            held[n] = held[n] + 1 if y[t] else 0
    frames = []
    for t in range(t0, t1):
        for n, y in r["lab"].items():
            held[n] = held[n] + 1 if y[t] else 0
        b = r["box"][t]
        on = [(n, held[n]) for n in sorted(r["lab"], key=lambda n: (n != label, n)) if r["lab"][n][t]]
        h = b[3] - b[1] if np.isfinite(b[0]) else np.nan
        info = [(f"speed {_f(V[t], '.2f')} m/s", None), (f"Z {_f(Z[t], '.1f')} m   X {_f(X[t], '.1f')} m", None),
                (f"box height {_f(h, '.3f')}", None), ("--- annotated labels ---", None)]
        others = [[("v" if o["group"] == "veh" else "p")] + list(o["box"][t]) for u, o in agents.items()
                  if u != c["uid"] and np.isfinite(o["box"][t][0])]
        frames.append({"t": t, "box": list(b) if np.isfinite(b[0]) else None, "label": bool(r["lab"][label][t]),
                       "others": others, "fired": [], "alarm": False, "masked": False, "closest": None,
                       "states": info + on})
    return {**c, "kind": "ON", "onset": c["t"], "episode": None, "label_name": label, "frames": frames,
            "states_title": "target: 3D / box, then its annotated labels (held for)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sync", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync")
    ap.add_argument("--wod3d", default="/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c")
    ap.add_argument("--heads", default=",".join(HEADS), help="pedestrian labels")
    ap.add_argument("--per_cat", default="seen_static:5,seen_moving:3,track_start:2",
                    help="clips per head and category")
    ap.add_argument("--splits", default="test", help="onsets of these splits (comma)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--fps_out", type=int, default=5, help="playback fps (data 10 fps)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.environ["PR_WOD3D"] = a.wod3d
    os.environ["PR_HEADING"] = "True"
    from src.exp_roadpp import rule_viz
    t0 = time.time()
    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    split = json.loads(Path(a.split).read_text())["splits"]
    vids = [v for s in a.splits.split(",") for v in sorted(split[s]) if (ds / "gt" / f"{v}_gt.json").exists()]
    gt = lambda v: str(ds / "gt" / f"{v}_gt.json")
    cases = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(ped_diag.video_cases, [(gt(v), labels) for v in vids], chunksize=4):
            for g, l, c in res:
                if g == "ped" and l in a.heads.split(","):
                    cases.setdefault(l, []).append({**c, "category": category(c)})
    rng = random.Random(a.seed)
    want = {k: int(n) for k, n in (x.split(":") for x in a.per_cat.split(","))}
    pick = []
    for l in a.heads.split(","):
        for cat, n in want.items():
            pool = [c for c in cases.get(l, []) if c["category"] == cat]
            pick += [(l, c) for c in rng.sample(pool, min(n, len(pool)))]
    out = Path(a.sync) / f"{time.strftime('%Y%m%d-%H%M%S')}_ped_viz"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(a.workers, max(len(pick), 1))) as ex:
        built = list(ex.map(build_case, [(gt(c["vid"]), labels, c, l) for l, c in pick]))
    names = [f"Ped_{l}_{c['category']}_{c['vid']}_{str(c['uid'])[:8]}_f{c['t']}.mp4" for l, c in pick]
    jobs = [(b, str(ds / "videos" / f"{b['vid']}.mp4"), str(out / nm), a.fps_out,
             f"Ped:{l} [{b['category']}]", [], FPS, 20) for (l, _c), b, nm in zip(pick, built, names)]
    with ProcessPoolExecutor(min(a.workers, max(len(jobs), 1))) as ex:
        done = list(ex.map(rule_viz.render_case, jobs))
    counts = {l: {cat: sum(c["category"] == cat for c in cases.get(l, []))
                  for cat in ("seen_static", "seen_moving", "track_start", "no3d")} for l in a.heads.split(",")}
    md = ["# Pedestrian onsets for a human look", "",
          f"Split `{a.split}` ({a.splits}), {len(vids)} videos. Onsets per head and category: "
          + "; ".join(f"{l}: " + ", ".join(f"{k} {v}" for k, v in d.items()) for l, d in counts.items()), "",
          "Categories: seen_static = tracked >= 0.5 s before with 3D but no speed change > 0.3 m/s / heading change "
          "> 15 deg (the puzzle); seen_moving = with such a change; track_start = appears < 0.5 s before. Clip: "
          "onset -3 s .. +3 s; the panel lists every annotated label of the target (also those the models never "
          "see). Fill the note column: what happens at the onset?", "",
          "| clip | head | category | since (s) | dv (m/s) | heading (deg) | labels at the onset | note |",
          "|---|---|---|---|---|---|---|---|"]
    summ = []
    for (l, c), b, d in zip(pick, built, done):
        fr = b["frames"][min(range(len(b["frames"])), key=lambda i: abs(b["frames"][i]["t"] - c["t"]))]
        labs = ", ".join(n for n, k in fr["states"] if k is not None)
        md.append(f"| {Path(d).name if d else '(no video)'} | {l} | {c['category']} | {c['since'] / FPS:.1f} | "
                  f"{_f(c['dv'], '.2f')} | {_f(c['dhd'], '.0f')} | {labs} | |")
        summ.append({**c, "head": l, "clip": Path(d).name if d else "", "labels_at_onset": labs})
    (out / "index.md").write_text("\n".join(md) + "\n")
    (out / "cases.json").write_text(json.dumps({"counts": counts, "clips": summ}, indent=1, default=float))
    print(f"[ped_viz] {sum(bool(d) for d in done)} of {len(pick)} clips -> {out} ({time.time() - t0:.0f} s)",
          flush=True)


if __name__ == "__main__":
    main()
