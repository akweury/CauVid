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
GROUPS = {"veh": ("Car", "Bus", "MedVeh", "LarVeh", "EmVeh"), "ped": ("Ped",), "cyc": ("Cyc", "Mobike"), "tl": ("TL",)}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}      # as prim_rules.py


def col(df, *suffixes, required=True):
    for s in suffixes:
        c = [c for c in df.columns if c.endswith(s)]
        if c:
            return c[0]
    if required:
        raise KeyError(f"none of {suffixes} in {list(df.columns)}")
    return None


CAUSAL = True                    # (2026-12-15) --causal: frame t uses frames <= t only (backward differences,
                                 # trailing average; lag ~0.25 s); False: centred (frames up to t + 3: a future peek)


def deriv(t, v):
    """dv/dt: backward differences (causal; the first frame nan) or central differences (one-sided at the ends); t in
    s; nan-safe per run."""
    out = np.full_like(v, np.nan, dtype=float)
    if len(v) < 2:
        return out
    if CAUSAL:
        out[1:] = (v[1:] - v[:-1]) / np.maximum(t[1:] - t[:-1], 1e-6)
        return out
    out[1:-1] = (v[2:] - v[:-2]) / np.maximum(t[2:] - t[:-2], 1e-6)
    out[0] = (v[1] - v[0]) / max(t[1] - t[0], 1e-6)
    out[-1] = (v[-1] - v[-2]) / max(t[-1] - t[-2], 1e-6)
    return out


def smooth(v, k=5):
    """Moving average over the last k frames (causal) or centred (k odd), nan-aware."""
    if len(v) < k:
        return v
    m = np.isfinite(v)
    vv = np.where(m, v, 0.0)
    ker = np.ones(k)
    mode = "full" if CAUSAL else "same"
    num = np.convolve(vv, ker, mode)[:len(v)]
    den = np.convolve(m.astype(float), ker, mode)[:len(v)]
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
    for c in ("camera_box", "vehicle_pose", "lidar_box", "camera_to_lidar_box_association", "camera_calibration"):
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


def calib(cal):
    """(fu, fv, cu, cv, camera_from_vehicle 4x4, (k1, k2, p1, p2, k3)) of the FRONT camera."""
    r = cal.iloc[0]
    g = lambda *s_: float(r[col(cal, *s_)])
    E = np.asarray(r[col(cal, "extrinsic.transform")], dtype=float).reshape(4, 4)      # vehicle_from_camera
    dist = tuple(float(r[c_]) if (c_ := col(cal, f"intrinsic.{k}", required=False)) else 0.0
                 for k in ("k1", "k2", "p1", "p2", "k3"))
    return g("intrinsic.f_u"), g("intrinsic.f_v"), g("intrinsic.c_u"), g("intrinsic.c_v"), np.linalg.inv(E), dist


def project(lb_rows, K):
    """(n, 4) normalised image boxes of lidar boxes (ego frame) in the FRONT camera; nan if behind / off-image.
    Waymo camera frame: x forward, y left, z up; u = c_u - f_u y / x, v = c_v - f_v z / x."""
    fu, fv, cu, cv, C = K[:5]
    k1, k2, p1, p2, k3 = K[5] if len(K) > 5 else (0.0,) * 5
    out = np.full((len(lb_rows), 4), np.nan)
    sg = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
    for i, (cx, cy, cz, lx, ly, lz, hd) in enumerate(lb_rows):
        c, s_ = np.cos(hd), np.sin(hd)
        loc = sg * np.array([lx, ly, lz])
        pts = np.stack([cx + c * loc[:, 0] - s_ * loc[:, 1], cy + s_ * loc[:, 0] + c * loc[:, 1], cz + loc[:, 2],
                        np.ones(8)], 1) @ C.T
        if (pts[:, 0] < 0.5).any():
            continue
        xn, yn = -pts[:, 1] / pts[:, 0], -pts[:, 2] / pts[:, 0]               # normalised image coordinates
        r2 = xn ** 2 + yn ** 2
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3                          # (2026-12-15) lens distortion
        xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn ** 2)
        yd = yn * rad + p1 * (r2 + 2 * yn ** 2) + 2 * p2 * xn * yn
        u = cu + fu * xd; v = cv + fv * yd
        b = np.array([u.min(), v.min(), u.max(), v.max()])
        if b[2] < 0 or b[0] > W or b[3] < 0 or b[1] > H:
            continue
        out[i] = np.clip(b, 0, [W, H, W, H]) / np.array([W, H, W, H])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="/storage-01/ml-jsha/CauVid_Data/roadpp/road_waymo_trainval_v1.0.json")
    ap.add_argument("--wod", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/training")
    ap.add_argument("--match", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/waymo_match.json")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c")
    ap.add_argument("--causal", default="True", choices=["True", "False"],
                    help="frame t from frames <= t only (default; wod3d_c); False: centred filters (the first "
                         "version, /roadpp/wod3d: up to 0.3 s of the future)")
    ap.add_argument("--min_rate", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--proj_iou", type=float, default=0.15, help="IoU of a camera box with a projected lidar box")
    ap.add_argument("--schema", action="store_true", help="print the columns of each component and exit")
    a = ap.parse_args()
    global CAUSAL
    CAUSAL = a.causal == "True"
    if a.schema:
        seg = sorted((Path(a.wod) / "camera_box").glob("*.parquet"))[0].stem
        for c in COMP:
            df = pd.read_parquet(Path(a.wod) / c / f"{seg}.parquet")
            print(f"== {c} ({len(df)} rows)"); [print("  ", x) for x in df.columns]
            if len(df):
                print("  first row:", {k: (str(v)[:60]) for k, v in df.iloc[0].items()})
        return
    t0 = time.time()
    m = json.loads(Path(a.match).read_text())
    keep = {v: r for v, r in m.items() if r.get("by") == "index" and r.get("rate", 0) >= a.min_rate}
    vids = sorted(keep)[:a.limit or None]
    print(f"[wod3d] {len(keep)} of {len(m)} videos matched by index (rate >= {a.min_rate}); doing {len(vids)}", flush=True)
    db_all = json.loads(Path(a.road).read_text())
    db, db_labels = db_all["db"], db_all
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for i, v in enumerate(vids):
        r = keep[v]; seg = r["segment"]; off = int(r.get("offset", 0))
        d = segment(a.wod, seg)
        p_iou = []                                   # projection: IoU of the matched camera / projected boxes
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
        # (2026-12-15) no association rows in many segments: the lidar boxes projected into the FRONT camera, matched
        # to the camera boxes per frame by IoU (greedy, >= --proj_iou)
        # (2026-12-15) the association table covers pedestrians / cyclists only (6 of 10 test videos: vehicles 0.19
        # vs pedestrians 0.72): always project; the table where it has the camera object, the projection otherwise
        proj_fr = {}
        if True:
            K = calib(d["camera_calibration"])
            lb = d["lidar_box"]
            l_ts, l_id = col(lb, "key.frame_timestamp_micros"), col(lb, "key.laser_object_id")
            lc = [col(lb, f"box.center.{x}") for x in "xyz"] + [col(lb, f"box.size.{x}") for x in "xyz"] + [col(lb, "box.heading")]
            for tt, g in lb.groupby(l_ts):
                k = tix.get(int(tt))
                if k is not None:
                    proj_fr[k] = (project(g[lc].to_numpy(dtype=float), K), g[l_id].to_numpy())
        cam_fr = {}
        for tt, g in cb.groupby(cb_ts):
            k = tix.get(int(tt))
            if k is None:
                continue
            gx, gy, gw, gh = (g[c_].to_numpy(dtype=float) for c_ in (cx, cy, sx, sy))
            bx = np.stack([(gx - gw / 2) / W, (gy - gh / 2) / H, (gx + gw / 2) / W, (gy + gh / 2) / H], 1)
            ids_ = g[cb_id].to_numpy()
            if k in proj_fr:                     # camera object -> laser object of this frame (projection)
                pb, lids = proj_fr[k]
                okp = np.isfinite(pb[:, 0])
                m_ = {}
                if okp.any() and len(bx):
                    I = iou(bx, pb[okp]); lids_ = lids[okp]
                    while I.size and I.max() >= a.proj_iou:
                        q, r_ = np.unravel_index(I.argmax(), I.shape)
                        p_iou.append(float(I[q, r_]))
                        m_[ids_[q]] = lids_[r_]; I[q, :] = -1; I[:, r_] = -1
                cam_fr[k] = (bx, ids_, m_)
            else:
                cam_fr[k] = (bx, ids_, None)
        data = db[v]
        T = int(data.get("numf") or 0)
        ego = np.full((T, 3), np.nan)
        for f in range(T):
            j = f + off
            if 0 <= j < len(ts):
                ego[f] = ego_w[j]
        tubes, obj = {}, []
        n_box = n_hit = 0
        AG = db_labels.get("all_agent_labels") or db_labels.get("agent_labels") or []
        by_g = {}                                    # group -> [boxes, with lidar]
        for f_s, fr in (data.get("frames") or {}).items():
            f = int(f_s) - 1
            j = f + off
            if not (0 <= f < T) or j not in cam_fr:
                continue
            an = [x for x in (fr.get("annos") or {}).values() if "box" in x and "tube_uid" in x]
            if not an:
                continue
            rb = np.asarray([x["box"] for x in an], dtype=float)
            bx, ids, m_fr = cam_fr[j]
            M_ = iou(rb, bx) if len(bx) else np.zeros((len(rb), 0))
            for q, x in enumerate(an):
                n_box += 1
                ai = (x.get("agent_ids") or [None])[0]
                grp = GROUP_OF.get(AG[ai] if ai is not None and ai < len(AG) else None, "other")
                bg = by_g.setdefault(grp, [0, 0]); bg[0] += 1
                if not M_.shape[1] or M_[q].max() < 0.5:
                    continue
                cid = ids[int(M_[q].argmax())]
                las = cam2las.get(cid)
                if las is None or las not in objs:
                    las = m_fr.get(cid) if m_fr is not None else None
                if las is None or las not in objs:
                    continue
                u = x["tube_uid"]
                if u not in tubes:
                    tubes[u] = len(obj); obj.append(np.full((T, len(OBJ_COLS)), np.nan))
                obj[tubes[u]][f] = objs[las][j]
                n_hit += 1; bg[1] += 1
        uids = sorted(tubes, key=tubes.get)
        np.savez_compressed(out / f"{v}.npz", ego=ego.astype(np.float32), tube_uids=np.array(uids),
                            obj=(np.stack(obj) if obj else np.zeros((0, T, len(OBJ_COLS)))).astype(np.float32),
                            obj_cols=np.array(OBJ_COLS))
        e = ego[np.isfinite(ego[:, 0])]
        summ[v] = {"segment": seg, "offset": off, "assoc": "table+projection" if cam2las else "projection", "frames": T, "boxes": n_box, "with_lidar": n_hit,
                   "share": round(n_hit / max(n_box, 1), 3), "tubes": len(uids),
                   "share_by_group": {g_: round(h_ / max(n_, 1), 2) for g_, (n_, h_) in sorted(by_g.items())},
                   "boxes_by_group": {g_: n_ for g_, (n_, h_) in sorted(by_g.items())},
                   "proj_iou_p10_p50": [round(float(np.percentile(p_iou, 10)), 2), round(float(np.median(p_iou)), 2)] if p_iou else None,
                   "ego_speed_med": float(np.median(e[:, 0])) if len(e) else None,
                   "ego_acc_p5_p95": [float(np.nanpercentile(e[:, 1], 5)), float(np.nanpercentile(e[:, 1], 95))] if len(e) else None}
        if i % 25 == 0 or i == len(vids) - 1:
            print(f"[wod3d] {i + 1}/{len(vids)} {v}: {summ[v]}; {time.time() - t0:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    sh = np.array([s["share"] for s in summ.values()])
    tot = {}
    for s_ in summ.values():
        for g_, n_ in s_["boxes_by_group"].items():
            t_ = tot.setdefault(g_, [0, 0.0]); t_[0] += n_; t_[1] += n_ * s_["share_by_group"][g_]
    print("[wod3d] share with a lidar box by group: " + ", ".join(f"{g_} {h_ / max(n_, 1):.2f} ({n_} boxes)" for g_, (n_, h_) in sorted(tot.items())))
    print(f"[wod3d] association: {sum(s_['assoc'] == 'table+projection' for s_ in summ.values())} by table + projection, "
          f"{sum(s_['assoc'] == 'projection' for s_ in summ.values())} by projection")
    print(f"\n[wod3d] {len(summ)} videos; ROAD++ boxes with a lidar box: median {np.median(sh):.2f}, "
          f"p10 {np.percentile(sh, 10):.2f}, total {sum(s['with_lidar'] for s in summ.values())} of "
          f"{sum(s['boxes'] for s in summ.values())}; -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
