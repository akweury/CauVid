"""(2026-12-15) Match the ROAD-Waymo videos (train_NNNNN) to Waymo Open Dataset v2 perception segments.

Hypothesis (external_roadpp_repo/convert_waymo_to_coco.py: sorted(tfrecord_paths), index = position): train_NNNNN is
the NNNNN-th segment of the sorted v2 training camera_box files. Checked per video by the ROAD++ boxes vs the Waymo
FRONT camera 2D boxes (camera_box, camera_name 1): the share of ROAD++ boxes with IoU >= 0.5 to a Waymo box, per frame
(ROAD++ frame f = the f-th Waymo frame by timestamp). A video below --min_rate is searched among all segments with
about the same frame count (a sample of frames first, the full check on the best candidates).

Run on the server (needs pandas + pyarrow; the image lacks pyarrow):
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    bash -c "pip install -q pyarrow && python scripts/waymo_match.py"
Output: <out>/waymo_match.json ({video: {segment, rate, frames_road, frames_wod, by}}) and a summary on stdout.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

FRONT = 1
W, H = 1920.0, 1280.0           # FRONT camera image size


def col(df, suffix):
    c = [c for c in df.columns if c.endswith(suffix)]
    if not c:
        raise KeyError(f"no column *{suffix} in {list(df.columns)}")
    return c[0]


def load_wod(path):
    """[(T_i, 4) boxes x1 y1 x2 y2 in [0, 1]] per frame (timestamp order) of one segment's FRONT camera."""
    df = pd.read_parquet(path)
    df = df[df[col(df, "key.camera_name")] == FRONT]
    ts = df[col(df, "key.frame_timestamp_micros")].to_numpy()
    cx, cy = df[col(df, "box.center.x")].to_numpy(), df[col(df, "box.center.y")].to_numpy()
    sx, sy = df[col(df, "box.size.x")].to_numpy(), df[col(df, "box.size.y")].to_numpy()
    b = np.stack([(cx - sx / 2) / W, (cy - sy / 2) / H, (cx + sx / 2) / W, (cy + sy / 2) / H], 1)
    out = []
    for t in np.unique(ts):          # sorted
        out.append(b[ts == t])
    return out


def load_road(v):
    """numf, {frame index 0-based: (n, 4) boxes in [0, 1]} of one ROAD++ video (frames with annotations only)."""
    numf = int(v.get("numf") or 0)
    fr = {}
    for f, d in (v.get("frames") or {}).items():
        an = d.get("annos") or {}
        bs = [a["box"] for a in an.values() if "box" in a]
        if bs:
            fr[int(f) - 1] = np.asarray(bs, dtype=float)
    if fr:
        mx = max(float(x.max()) for x in fr.values())
        if mx > 1.5:                 # pixels, not normalised
            fr = {k: x / np.array([W, H, W, H]) for k, x in fr.items()}
    return numf, fr


def iou(a, b):
    """(n, m) IoU of boxes x1 y1 x2 y2."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def rate(road_fr, wod, frames=None, thr=0.5, off=0):
    """Share of ROAD++ boxes (in `frames`, default all) with IoU >= thr to a Waymo box of frame k + off."""
    hit = tot = 0
    for k in (frames if frames is not None else road_fr):
        rb = road_fr.get(k)
        if rb is None:
            continue
        tot += len(rb)
        j = k + off
        if 0 <= j < len(wod) and len(wod[j]):
            hit += int((iou(rb, wod[j]).max(1) >= thr).sum())
    return hit / tot if tot else float("nan")


def fit_affine(road_fr, wod, off=0, n_frames=40, seed=0):
    """[ax, bx, ay, by]: Waymo = a * ROAD++ + b per axis, or None (2026-12-15: some ROAD++ videos are scaled and
    shifted, e.g. train_00009: x' = 1.067 x + 0.09, y unchanged). Every (ROAD++ box, Waymo box) pair of a frame gives
    one candidate from its two corners per axis; the candidate with the most agreeing pairs wins (a Hough vote),
    refined by the median of its supporters."""
    rng = np.random.default_rng(seed)
    ks = [k for k in road_fr if 0 <= k + off < len(wod) and len(wod[k + off])]
    if not ks:
        return None
    ks = [ks[i] for i in sorted(rng.choice(len(ks), min(n_frames, len(ks)), replace=False))]
    P = []
    for k in ks:
        rb, wb = road_fr[k], wod[k + off]
        rb = rb[((rb[:, 2] - rb[:, 0]) > 0.02) & ((rb[:, 3] - rb[:, 1]) > 0.02) & (rb[:, 0] > 0.001) & (rb[:, 2] < 0.999)]
        wb = wb[((wb[:, 2] - wb[:, 0]) > 0.02) & ((wb[:, 3] - wb[:, 1]) > 0.02) & (wb[:, 0] > 0.001) & (wb[:, 2] < 0.999)]
        if not len(rb) or not len(wb):
            continue
        ax = (wb[None, :, 2] - wb[None, :, 0]) / (rb[:, None, 2] - rb[:, None, 0])
        ay = (wb[None, :, 3] - wb[None, :, 1]) / (rb[:, None, 3] - rb[:, None, 1])
        bx = wb[None, :, 0] - ax * rb[:, None, 0]
        by = wb[None, :, 1] - ay * rb[:, None, 1]
        P.append(np.stack([ax.ravel(), bx.ravel(), ay.ravel(), by.ravel()], 1))
    if not P:
        return None
    P = np.concatenate(P)
    P = P[(P[:, 0] > 0.5) & (P[:, 0] < 2) & (P[:, 2] > 0.5) & (P[:, 2] < 2)]
    if len(P) < 10:
        return None
    tol = np.array([0.03, 0.01, 0.03, 0.01])
    C = P[rng.choice(len(P), min(600, len(P)), replace=False)]
    votes = np.array([(np.abs(P - c) < tol).all(1).sum() for c in C])
    best = C[votes.argmax()]
    sup = P[(np.abs(P - best) < tol).all(1)]
    if len(sup) < 10:
        return None
    return [float(x) for x in np.median(sup, 0)]


def transformed(road_fr, t):
    ax, bx, ay, by = t
    return {k: x * np.array([ax, ay, ax, ay]) + np.array([bx, by, bx, by]) for k, x in road_fr.items()}


def best_off(road_fr, wod, offs, frames=None):
    """(rate, offset) of the best frame offset (2026-12-15: some videos start a few frames later than the segment)."""
    return max(((rate(road_fr, wod, frames, off=o), o) for o in offs), key=lambda x: (np.nan_to_num(x[0], nan=-1), -abs(x[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--road", default="/storage-01/ml-jsha/CauVid_Data/roadpp/road_waymo_trainval_v1.0.json")
    ap.add_argument("--wod", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2/training/camera_box")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_Data/waymo_v2")
    ap.add_argument("--min_rate", type=float, default=0.5)
    ap.add_argument("--sample", type=int, default=12, help="frames per candidate in the search")
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (a quick check)")
    ap.add_argument("--max_off", type=int, default=5, help="frame offsets -max_off..max_off tried")
    a = ap.parse_args()
    t0 = time.time()
    segs = sorted(p for p in Path(a.wod).glob("*.parquet"))
    print(f"[match] {len(segs)} Waymo segments", flush=True)
    db = json.loads(Path(a.road).read_text())["db"]
    vids = sorted(k for k in db if k.lower().startswith("train_"))[:a.limit or None]
    print(f"[match] {len(vids)} ROAD++ videos; loading the Waymo FRONT boxes ...", flush=True)
    wod = {p.stem: load_wod(p) for p in segs}
    names = [p.stem for p in segs]
    nfr = {s: len(wod[s]) for s in names}
    print(f"[match] loaded in {time.time() - t0:.0f} s; frames per segment {min(nfr.values())}..{max(nfr.values())}",
          flush=True)
    res, used = {}, {}
    for i, v in enumerate(vids):
        numf, fr = load_road(db[v])
        idx = int(v.split("_")[1])
        hyp = names[idx] if idx < len(names) else None
        offs = range(-a.max_off, a.max_off + 1)
        r0 = rate(fr, wod[hyp]) if hyp else float("nan")
        r_h, o_h = best_off(fr, wod[hyp], offs) if hyp else (float("nan"), 0)
        rec = {"segment": hyp, "rate": r_h, "offset": o_h, "frames_road": numf, "frames_wod": nfr.get(hyp), "by": "index",
               "index_rate": r_h, "index_rate_off0": r0, "affine": [1.0, 0.0, 1.0, 0.0]}
        if hyp and not (r_h >= a.min_rate):     # a scale + shift of the ROAD++ boxes (same segment)
            best_s = None
            for o in sorted(offs, key=abs):          # per frame offset (the offset of a wrong match is noise)
                t_ = fit_affine(fr, wod[hyp], o)
                if t_ is None:
                    continue
                r_s = rate(transformed(fr, t_), wod[hyp], off=o)
                if best_s is None or r_s > best_s[0]:
                    best_s = (r_s, o, t_)
                if r_s >= 0.9:
                    break
            if best_s is not None and best_s[0] >= a.min_rate:
                r_h = best_s[0]
                rec.update(rate=best_s[0], offset=best_s[1], by="index+affine", affine=[round(x, 4) for x in best_s[2]])
        if not (r_h >= a.min_rate):          # search by content
            ks = sorted(fr)[:: max(1, len(fr) // a.sample)][:a.sample]
            cand = [s for s in names if abs(nfr[s] - numf) <= 2] or names
            sc = sorted(((best_off(fr, wod[s], offs, ks)[0], s) for s in cand), reverse=True)[:3]
            best = max(((*best_off(fr, wod[s], offs), s) for _r, s in sc), default=(float("nan"), 0, None))
            if best[2] is not None and (np.isnan(r_h) or best[0] > r_h):
                rec.update(segment=best[2], rate=best[0], offset=best[1], frames_wod=nfr[best[2]], by="content")
        res[v] = rec
        used.setdefault(rec["segment"], []).append(v)
        if i % 50 == 0 or i == len(vids) - 1:
            print(f"[match] {i + 1}/{len(vids)} {v}: {rec['by']} {rec['segment']} rate {rec['rate']:.2f} offset "
                  f"{rec['offset']} (index {r_h:.2f}, offset 0: {r0:.2f}); {time.time() - t0:.0f} s", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "waymo_match.json").write_text(json.dumps(res, indent=1))
    rs = np.array([r["rate"] for r in res.values()], dtype=float)
    ix = np.array([r["index_rate"] for r in res.values()], dtype=float)
    dup = {s: vs for s, vs in used.items() if s and len(vs) > 1}
    print(f"\n[match] summary: {len(res)} videos")
    print(f"  index hypothesis: rate >= {a.min_rate} for {int(np.nansum(ix >= a.min_rate))} videos; "
          f"median index rate {np.nanmedian(ix):.2f}")
    print(f"  final: median rate {np.nanmedian(rs):.2f}, p10 {np.nanpercentile(rs, 10):.2f}; "
          f"by content {sum(r['by'] == 'content' for r in res.values())}; below {a.min_rate}: "
          f"{int(np.nansum(rs < a.min_rate))}; frame counts equal {sum(r['frames_road'] == r['frames_wod'] for r in res.values())}")
    print(f"  segments used twice: {len(dup)} {list(dup.items())[:5]}")
    from collections import Counter
    print(f"  frame offsets of the matched videos: {sorted(Counter(r['offset'] for r in res.values() if r['rate'] >= a.min_rate).items())}")
    bad = [(v, round(r['rate'], 2), r['offset']) for v, r in res.items() if not r['rate'] >= a.min_rate]
    sh = [(v, r["affine"]) for v, r in res.items() if r.get("by") == "index+affine"]
    print(f"  transformed videos (Waymo = a * ROAD++ + b: ax, bx, ay, by): {len(sh)} {sh[:10]}")
    print(f"  still below {a.min_rate}: {bad[:20]}")
    print(f"  -> {out / 'waymo_match.json'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
