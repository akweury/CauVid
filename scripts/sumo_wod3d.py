#!/usr/bin/env python3
"""(2026-12-22, real to sim G1) The SUMO counterpart of scripts/wod3d.py: the same per-video npz (the format prim_rules
--pr_wod3d reads) from the simulator's world states, so that ROAD++ rules over the Waymo 3D quantities are evaluated
on SUMO videos by the SAME code path (prim_rules.add_wod3d).

Per video of a SUMO dataset (<data>/gt/<vid>_gt.json, <data>/meta/world/<vid>.json.gz; gt frame k = world frame k):
- ego [speed, acc, yaw_rate] (T, 3): speed = the world velocity projected on the heading, acc = its derivative,
  yaw rate = the derivative of the unwrapped heading (rad/s, left +); as wod3d.ego_kin (causal backward differences,
  causal 5-frame moving average);
- every tube of the gt (tube_uid "<vid>-<agent id>"; the traffic light is skipped), per frame where the gt has its box
  (the camera sees it) and its centre is within --max_range m (the Waymo lidar labels end at ~75 m):
  [x, y, z, dist, closing, speed, acc, rel_heading] in the ego frame (x forward, y left, z up; origin = the ego's box
  centre on the ground, as Waymo's vehicle frame up to ~1 m), dist = hypot(x, y), closing = -d dist / dt, speed / acc =
  the agent's own world-frame speed and its derivative, rel_heading = its heading minus the ego's (rad, left +);
  kinematics over the agent's whole world track (as wod3d over the lidar track), then kept on the gt frames only.
SUMO angles: degrees, 0 = north, clockwise -> math heading psi = radians(90 - angle).
Output: <out>/<vid>.npz (ego, tube_uids, obj, obj_cols) + <out>/summary.json.

  ./run_roadpp_docker.sh --gpu none --script scripts/sumo_wod3d.py -- --data <...>/synthetic/sumo_ped_l2 --out <...>
  (or: docker run ... python scripts/sumo_wod3d.py --data ... --out ...)
"""
import argparse
import gzip
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OBJ_COLS = ["x", "y", "z", "dist", "closing", "speed", "acc", "rel_heading"]
FPS = 10
SMOOTH_K = 5


def deriv(t, v):
    """dv/dt by backward differences (causal; the first frame nan), as wod3d with --causal True."""
    out = np.full(len(v), np.nan)
    if len(v) >= 2:
        out[1:] = (v[1:] - v[:-1]) / np.maximum(t[1:] - t[:-1], 1e-6)
    return out


def smooth(v, k=SMOOTH_K):
    """Causal nan-aware moving average over the last k frames (wod3d.smooth, causal)."""
    if len(v) < k:
        return v
    m = np.isfinite(v)
    num = np.convolve(np.where(m, v, 0.0), np.ones(k), "full")[:len(v)]
    den = np.convolve(m.astype(float), np.ones(k), "full")[:len(v)]
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def psi(angle_deg):
    return np.radians(90.0 - np.asarray(angle_deg, float))


def track(frames, key, aid, T):
    """(T, 3) world x, y, math heading of agent aid (nan where absent)."""
    a = np.full((T, 3), np.nan)
    for k in range(T):
        r = frames[k][key].get(aid)
        if r is not None:
            a[k] = (r["x"], r["y"], psi(r["angle"]))
    return a


def one(args_):
    vid, data, out, max_range = args_
    gt = json.loads((Path(data) / "gt" / f"{vid}_gt.json").read_text())["data"]
    with gzip.open(Path(data) / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
        frames = json.load(fh)
    T = len(gt["frames"])
    if len(frames) < T:
        return vid, {"error": f"world {len(frames)} < gt {T} frames"}
    t = np.arange(T) / FPS
    e = track(frames, "veh", "ego", T)
    hd_e = np.unwrap(e[:, 2])
    fwd = np.stack([np.cos(hd_e), np.sin(hd_e)], 1)
    left = np.stack([-fwd[:, 1], fwd[:, 0]], 1)
    ve = np.stack([deriv(t, e[:, i]) for i in range(2)], 1)
    sp_e = smooth((ve * fwd).sum(1))
    ego = np.stack([sp_e, smooth(deriv(t, sp_e)), smooth(deriv(t, hd_e))], 1)
    shown = {}                                  # tube_uid -> frames with a gt box
    for k_, fr in gt["frames"].items():
        for a in (fr.get("annos") or {}).values():
            u = str(a.get("tube_uid", ""))
            if u and not u.endswith("-__tl__"):
                shown.setdefault(u, set()).add(int(k_) - 1)
    uids, obj, n_box, n_hit = [], [], 0, 0
    for u in sorted(shown):
        aid = u[len(vid) + 1:] if u.startswith(vid + "-") else u.rsplit("-", 1)[-1]
        key = "veh" if any(aid in frames[k]["veh"] for k in sorted(shown[u])[:1]) else "ped"
        p = track(frames, key, aid, T)
        if not np.isfinite(p[:, 0]).any():
            continue
        d = p[:, :2] - e[:, :2]
        x, y = (d * fwd).sum(1), (d * left).sum(1)
        dist = np.hypot(x, y)
        vw = np.stack([deriv(t, p[:, i]) for i in range(2)], 1)
        sp = smooth(np.hypot(vw[:, 0], vw[:, 1]))
        a = np.full((T, len(OBJ_COLS)), np.nan)
        a[:, 0], a[:, 1], a[:, 2], a[:, 3] = x, y, 0.0, dist
        a[:, 4] = -smooth(deriv(t, dist))
        a[:, 5], a[:, 6] = sp, smooth(deriv(t, sp))
        a[:, 7] = np.angle(np.exp(1j * (p[:, 2] - e[:, 2])))
        keep = np.zeros(T, bool)
        keep[sorted(shown[u])] = True
        keep &= np.isfinite(dist) & (dist <= max_range)
        n_box += len(shown[u])
        n_hit += int(keep.sum())
        a[~keep] = np.nan
        uids.append(u)
        obj.append(a)
    np.savez_compressed(Path(out) / f"{vid}.npz", ego=ego.astype(np.float32), tube_uids=np.array(uids),
                        obj=(np.stack(obj) if obj else np.zeros((0, T, len(OBJ_COLS)))).astype(np.float32),
                        obj_cols=np.array(OBJ_COLS))
    ok = np.isfinite(ego[:, 0])
    return vid, {"frames": T, "boxes": n_box, "with_3d": n_hit, "share": round(n_hit / max(n_box, 1), 3),
                 "tubes": len(uids), "ego_speed_med": float(np.median(ego[ok, 0])) if ok.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="a SUMO dataset (gt/, meta/world/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_range", type=float, default=75.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(f.name[:-len("_gt.json")] for f in (Path(a.data) / "gt").glob("*_gt.json"))
    vids = [v for v in vids if (Path(a.data) / "meta" / "world" / f"{v}.json.gz").exists()]
    if a.limit:
        vids = vids[:a.limit]
    t0, summ = time.time(), {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (v, s) in enumerate(ex.map(one, [(v, a.data, str(out), a.max_range) for v in vids], chunksize=4)):
            summ[v] = s
            if i % 200 == 0 or i == len(vids) - 1:
                print(f"[sumo_wod3d] {i + 1}/{len(vids)} {v}: {s}; {time.time() - t0:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    sh = np.array([s["share"] for s in summ.values() if "share" in s])
    print(f"[sumo_wod3d] {len(summ)} videos -> {out}; boxes with 3D: median share {np.median(sh) if len(sh) else 0:.2f}; "
          f"errors {sum('error' in s for s in summ.values())}", flush=True)


if __name__ == "__main__":
    main()
