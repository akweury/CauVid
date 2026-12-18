"""Why are the pedestrian heads weak for every model (rules, GBM, Transformer)? (2026-12-18)

Per head (pedestrian heads + two vehicle heads as reference), over the onsets of the label on its agents
(rising edges after >= 1 s without the label) in train + val + test of a split, it measures what the perception
inputs show around the onset:

  track_start  the agent appears < 0.5 s before the onset (nothing to see before it)
  small        box height < 5 % of the image at the onset
  no3d         Waymo 3D (forward Z) missing on > half the frames of [o - 1 s, o + 1 s]
  dv           |own speed after - before| (means over [o, o + 1 s) vs [o - 1 s, o)), m/s; visible: > 0.3
  dhd          heading change over the same windows, degrees
  dur          label run length, s; short: < 1 s
  per_track    onsets per agent track (label flicker)

If most onsets have no visible change in speed / heading, the labels are semantic (intent, location) rather than
kinematic and new generic primitives (scene layout: kerb, crossing, lane; the pedestrian's relation to vehicles)
are needed; if most start at track start or have small boxes / no 3D, it is a perception limit.

Server only:
  docker run ... python scripts/ped_diag.py --split /storage-01/ml-jsha/CauVid_output/roadpp/full/meta/split_211_f0.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FPS = 10
HEADS = (("ped", "Xing"), ("ped", "Mov"), ("ped", "MovTow"), ("ped", "Wait2X"), ("ped", "Stop"),
         ("veh", "MovTow"), ("veh", "MovAway"), ("veh", "Brake"))


def onsets(y, gap=FPS):
    """Rising edges of y after >= gap frames off (or at the first frame)."""
    y = np.asarray(y, bool)
    out, off = [], gap
    for t in range(len(y)):
        if y[t] and off >= gap:
            out.append(t)
        off = 0 if y[t] else off + 1
    return out


def run_len(y, t):
    e = t
    while e < len(y) and y[e]:
        e += 1
    return e - t


def _mean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def video_cases(args_):
    """[(group, label, case dict)] of one video."""
    path, labels = args_
    from src.exp_roadpp import prim_rules as pr
    data = json.loads(Path(path).read_text())["data"]
    T, agents, _ego = pr.parse_video(data, labels)
    vid = Path(path).name[:-len("_gt.json")]
    pr._G.pop("w3_ego", None)
    pr.add_headway(vid, T, agents)
    out = []
    want = {}
    for g, l in HEADS:
        want.setdefault(g, set()).add(l)
    for u, r in agents.items():
        g = r["group"]
        if g not in want:
            continue
        box = r["box"]
        present = np.isfinite(box[:, 0])
        if not present.any():
            continue
        first = int(np.argmax(present))
        h = box[:, 3] - box[:, 1]
        dq = r.get("dq", {})
        nan = np.full(T, np.nan)
        Z = np.asarray(dq.get("Z", nan), float)
        V = np.asarray(dq.get("v_obj", nan), float)
        hd = np.asarray(dq.get("rel_hd", nan), float)
        for l in want[g]:
            y = r["lab"].get(l)
            if y is None:
                continue
            os_ = onsets(y)
            for t in os_:
                a, b = max(0, t - FPS), min(T, t + FPS)
                vb, va = _mean(V[a:t]), _mean(V[t:b])
                hb, ha = hd[a:t], hd[t:b]
                hb, ha = hb[np.isfinite(hb)], ha[np.isfinite(ha)]
                dhd = (abs(np.degrees(np.angle(np.mean(np.exp(1j * ha)) / np.mean(np.exp(1j * hb)))))
                       if len(hb) and len(ha) else np.nan)
                out.append((g, l, {"vid": vid, "uid": u, "t": t, "since": t - first, "h": float(h[t]) if np.isfinite(h[t]) else np.nan,
                                   "z3d": float(np.isfinite(Z[a:b]).mean()) if b > a else 0.0,
                                   "dv": abs(va - vb) if np.isfinite(va) and np.isfinite(vb) else np.nan,
                                   "dhd": dhd, "dur": run_len(y, t) / FPS, "per_track": len(os_)}))
    return out


def summary(C):
    f = lambda k: np.array([c[k] for c in C], float)
    since, h, z, dv, dhd, dur, pt = (f(k) for k in ("since", "h", "z3d", "dv", "dhd", "dur", "per_track"))
    share = lambda m: round(float(np.mean(m)), 2)
    vis = (dv > 0.3) | (dhd > 15)
    return {"onsets": len(C), "track_start": share(since < FPS // 2), "small": share(h < 0.05),
            "no3d": share(z < 0.5), "dv_med": round(float(np.nanmedian(dv)), 2) if np.isfinite(dv).any() else None,
            "dv_visible": share(dv > 0.3), "dhd_med": round(float(np.nanmedian(dhd)), 1) if np.isfinite(dhd).any() else None,
            "turn_visible": share(dhd > 15), "any_visible": share(vis),
            "visible_among_seen": share(vis[(since >= FPS // 2) & (z >= 0.5)]) if ((since >= FPS // 2) & (z >= 0.5)).any() else None,
            "dur_med_s": round(float(np.median(dur)), 1), "short": share(dur < 1.0),
            "per_track_med": float(np.median(pt))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sync", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync")
    ap.add_argument("--wod3d", default="/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--videos", type=int, default=0)
    a = ap.parse_args()
    os.environ["PR_WOD3D"] = a.wod3d
    os.environ["PR_HEADING"] = "True"
    t0 = time.time()
    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    split = json.loads(Path(a.split).read_text())["splits"]
    vids = [v for s in ("train", "val", "test") for v in sorted(split[s]) if (ds / "gt" / f"{v}_gt.json").exists()]
    vids = vids[:a.videos or None]
    cases = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(video_cases, [(str(ds / "gt" / f"{v}_gt.json"), labels) for v in vids], chunksize=4):
            for g, l, c in res:
                cases.setdefault(f"{g}:{l}", []).append(c)
    rep = {k: summary(v) for k, v in sorted(cases.items()) if v}
    cols = ["onsets", "track_start", "small", "no3d", "dv_med", "dv_visible", "dhd_med", "turn_visible",
            "any_visible", "visible_among_seen", "dur_med_s", "short", "per_track_med"]
    md = ["# Pedestrian head diagnosis (onsets of train + val + test)", "",
          "| head | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, r in rep.items():
        md.append(f"| {k} | " + " | ".join(str(r[c]) for c in cols) + " |")
        print(f"[ped_diag] {k}: " + ", ".join(f"{c} {r[c]}" for c in cols), flush=True)
    out = Path(a.sync) / f"{time.strftime('%Y%m%d-%H%M%S')}_ped_diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "report.json").write_text(json.dumps({"summary": rep, "split": a.split, "videos": len(vids),
                                                 "cases": cases}, default=float))
    print(f"[ped_diag] {len(vids)} videos, {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
