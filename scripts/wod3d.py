"""(2026-12-15) Waymo v2 3D quantities for the ROAD++ (ROAD-Waymo) tubes: tier A sensor data (vehicle pose, lidar
boxes) instead of the box-looming estimates.

Per matched ROAD++ video (scripts/waymo_match.py: by "index", rate >= --min_rate; its frame offset):
- the ego, per ROAD++ frame: speed (m/s, along its heading), longitudinal acceleration (m/s^2), yaw rate (rad/s),
  from vehicle_pose (world_from_vehicle) differentiated over the frame timestamps (central differences);
- every ROAD++ tube, per frame: its Waymo camera box (IoU with the ROAD++ box >= 0.5, same frame) -> laser object
  (camera_to_lidar_box_association) -> lidar box: position in the ego frame (x forward, y left, z up; m), distance,
  closing speed (-d dist / dt), its own speed and longitudinal acceleration (world frame, differentiated along its
  track), heading relative to the ego; nan where no lidar box.
Output: <out>/<video>.npz  (ego: (T, 3) [speed, acc, yaw_rate]; tube_uids; obj: (n_tubes, T, 8)
[x, y, z, dist, closing, speed, acc, rel_heading]) and <out>/summary.json (coverage per video).

  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    bash -c "pip install -q 'pyarrow==17.0.0' && python scripts/wod3d.py --schema"        # the column names first
  ... python scripts/wod3d.py --limit 10                                                   # a quick check
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

FRONT = 1
W, H = 1920.0, 1280.0
COMP = ("camera_box", "vehicle_pose", "lidar_box", "camera_to_lidar_box_association", "camera_calibration")
OBJ_COLS = ["x", "y", "z", "dist", "closing", "speed", "acc", "rel_heading"]


def col(df, *suffixes, required=True):
    for s in suffixes:
        c = [c for c in df.columns if c.endswith(s)]
        if c:
            return c[0]
    if required:
        raise KeyError(f"none of {suffixes} in {list(df.columns)}")
    return None


def deriv(t, v):
    """dv/dt by central differences (one-sided at the ends); t in s; nan-safe per run."""
    out = np.full_like(v, np.nan, dtype=float)
    if len(v) < 2:
        return out
    out[1:-1] = (v[2:] - v[:-2]) / np.maximum(t[2:] - t[:-2], 1e-6)
    out[0] = (v[1] - v[0]) / max(t[1] - t[0], 1e-6)
    out[-1] = (v[-1] - v[-2]) / max(t[-1] - t[-2], 1e-6)
    return out


def smooth(v, k=5):
    """Centred moving average, nan-aware (k odd)."""
    if len(v) < k:
        return v
    m = np.isfinite(v)
    vv = np.where(m, v, 0.0)
    ker = np.ones(k)
    num = np.convolve(vv, ker, "same")
    den = np.convolve(m.astype(float), ker, "same")
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def segment(root, seg):
    """The components of one segment as DataFrames (FRONT camera rows only where a camera is named)."""
    d = {}
    for c in ("camera_box", "vehicle_pose", "lidar_box", "camera_to_lidar_box_association"):
        df = pd.read_parquet(Path(root) / c / f"{seg}.parquet")
        cn = col(df, "key.camera_name", required=False)
        if cn is not None:
            df = df[df[cn] == FRONT]
        d[c] = df
    return d


def ego_kin(pose):
    """timestamps (sorted, us), (T, 4, 4) world_from_vehicle, ego [speed, acc, yaw_rate] (T, 3)."""
    ts_c = col(pose, "key.frame_timestamp_micros")
    tf_c = col(pose, "world_from_vehicle.transform")
    pose = pose.sort_values(ts_c)
    ts = pose[ts_c].to_numpy()
    M = np.stack([np.asarray(m, dtype=float).reshape(4, 4) for m in pose[tf_c]])
    t = (ts - ts[0]) * 1e-6
    p = M[:, :3, 3]
    fwd = M[:, :3, 0]
    v = np.stack([deriv(t, p[:, i]) for i in range(3)], 1)
    speed = smooth((v * fwd).sum(1))
    acc = smooth(deriv(t, speed))
    yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    return ts, M, np.stack([speed, acc, smooth(deriv(t, yaw))], 1)


def obj_kin(lb, ts, M):
    """{laser_object_id: (T, 8)} of the lidar boxes (ego-frame position; world-frame own speed / acceleration)."""
    ts_c = col(lb, "key.frame_timestamp_micros"); id_c = col(lb, "key.laser_object_id")
    cx, cy, cz = (col(lb, f"box.center.{a}") for a in "xyz")
    hd = col(lb, "box.heading")
    tix = {int(x): i for i, x in enumerate(ts)}
    T = len(ts)
    t = (ts - ts[0]) * 1e-6
    out = {}
    for oid, g in lb.groupby(id_c):
        a = np.full((T, len(OBJ_COLS)), np.nan)
        fi = np.array([tix.get(int(x), -1) for x in g[ts_c]])
        ok = fi >= 0
        if ok.sum() < 2:
            continue
        fi = fi[ok]
        pv = np.stack([g[cx].to_numpy()[ok], g[cy].to_numpy()[ok], g[cz].to_numpy()[ok]], 1)
        a[fi, 0:3] = pv
        a[fi, 3] = np.hypot(pv[:, 0], pv[:, 1])
        a[fi, 7] = g[hd].to_numpy()[ok]
        pw = np.einsum("tij,tj->ti", M[fi, :3, :3], pv) + M[fi, :3, 3]          # world position
        seg_t = t[fi]
        vw = np.stack([deriv(seg_t, pw[:, i]) for i in range(2)], 1)
        sp = smooth(np.hypot(vw[:, 0], vw[:, 1]))
        a[fi, 5] = sp
        a[fi, 6] = smooth(deriv(seg_t, sp))
        a[fi, 4] = -smooth(deriv(seg_t, a[fi, 3]))
        out[oid] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="/storage-01/ml-jsha/CauVid_Data/roadpp/road_waymo_trainval_v1.0.json")
    ap.add_argument("--wod", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/training")
    ap.add_argument("--match", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/waymo_match.json")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d")
    ap.add_argument("--min_rate", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--schema", action="store_true", help="print the columns of each component and exit")
    a = ap.parse_args()
    if a.schema:
        seg = sorted((Path(a.wod) / "camera_box").glob("*.parquet"))[0].stem
        for c in COMP:
            df = pd.read_parquet(Path(a.wod) / c / f"{seg}.parquet")
            print(f"== {c} ({len(df)} rows)"); [print("  ", x) for x in df.columns]
            print("  first row:", {k: (str(v)[:60]) for k, v in df.iloc[0].items()})
        return
    t0 = time.time()
    m = json.loads(Path(a.match).read_text())
    keep = {v: r for v, r in m.items() if r.get("by") == "index" and r.get("rate", 0) >= a.min_rate}
    vids = sorted(keep)[:a.limit or None]
    print(f"[wod3d] {len(keep)} of {len(m)} videos matched by index (rate >= {a.min_rate}); doing {len(vids)}", flush=True)
    db = json.loads(Path(a.road).read_text())["db"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for i, v in enumerate(vids):
        r = keep[v]; seg = r["segment"]; off = int(r.get("offset", 0))
        d = segment(a.wod, seg)
        ts, M, ego_w = ego_kin(d["vehicle_pose"])
        objs = obj_kin(d["lidar_box"], ts, M)
        # camera object -> laser object (FRONT), camera boxes per frame
        cb = d["camera_box"]
        cb_ts, cb_id = col(cb, "key.frame_timestamp_micros"), col(cb, "key.camera_object_id")
        cx, cy = col(cb, "box.center.x"), col(cb, "box.center.y"); sx, sy = col(cb, "box.size.x"), col(cb, "box.size.y")
        asc = d["camera_to_lidar_box_association"]
        a_cam, a_las = col(asc, "key.camera_object_id"), col(asc, "key.laser_object_id")
        cam2las = dict(zip(asc[a_cam], asc[a_las]))
        tix = {int(x): k for k, x in enumerate(ts)}
        cam_fr = {}
        for tt, g in cb.groupby(cb_ts):
            k = tix.get(int(tt))
            if k is None:
                continue
            gx, gy, gw, gh = (g[c_].to_numpy(dtype=float) for c_ in (cx, cy, sx, sy))
            bx = np.stack([(gx - gw / 2) / W, (gy - gh / 2) / H, (gx + gw / 2) / W, (gy + gh / 2) / H], 1)
            cam_fr[k] = (bx, g[cb_id].to_numpy())
        data = db[v]
        T = int(data.get("numf") or 0)
        ego = np.full((T, 3), np.nan)
        for f in range(T):
            j = f + off
            if 0 <= j < len(ts):
                ego[f] = ego_w[j]
        tubes, obj = {}, []
        n_box = n_hit = 0
        for f_s, fr in (data.get("frames") or {}).items():
            f = int(f_s) - 1
            j = f + off
            if not (0 <= f < T) or j not in cam_fr:
                continue
            an = [x for x in (fr.get("annos") or {}).values() if "box" in x and "tube_uid" in x]
            if not an:
                continue
            rb = np.asarray([x["box"] for x in an], dtype=float)
            bx, ids = cam_fr[j]
            M_ = iou(rb, bx) if len(bx) else np.zeros((len(rb), 0))
            for q, x in enumerate(an):
                n_box += 1
                if not M_.shape[1] or M_[q].max() < 0.5:
                    continue
                las = cam2las.get(ids[int(M_[q].argmax())])
                if las is None or las not in objs:
                    continue
                u = x["tube_uid"]
                if u not in tubes:
                    tubes[u] = len(obj); obj.append(np.full((T, len(OBJ_COLS)), np.nan))
                obj[tubes[u]][f] = objs[las][j]
                n_hit += 1
        uids = sorted(tubes, key=tubes.get)
        np.savez_compressed(out / f"{v}.npz", ego=ego.astype(np.float32), tube_uids=np.array(uids),
                            obj=(np.stack(obj) if obj else np.zeros((0, T, len(OBJ_COLS)))).astype(np.float32),
                            obj_cols=np.array(OBJ_COLS))
        e = ego[np.isfinite(ego[:, 0])]
        summ[v] = {"segment": seg, "offset": off, "frames": T, "boxes": n_box, "with_lidar": n_hit,
                   "share": round(n_hit / max(n_box, 1), 3), "tubes": len(uids),
                   "ego_speed_med": float(np.median(e[:, 0])) if len(e) else None,
                   "ego_acc_p5_p95": [float(np.percentile(e[:, 1], 5)), float(np.percentile(e[:, 1], 95))] if len(e) else None}
        if i % 25 == 0 or i == len(vids) - 1:
            print(f"[wod3d] {i + 1}/{len(vids)} {v}: {summ[v]}; {time.time() - t0:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    sh = np.array([s["share"] for s in summ.values()])
    print(f"\n[wod3d] {len(summ)} videos; ROAD++ boxes with a lidar box: median {np.median(sh):.2f}, "
          f"p10 {np.percentile(sh, 10):.2f}, total {sum(s['with_lidar'] for s in summ.values())} of "
          f"{sum(s['boxes'] for s in summ.values())}; -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
