"""(2026-12-15) R1 step 1: which real ROAD++ scene elements could serve as a distractor D for a selection-based
shortcut experiment? A distractor must be (i) common, (ii) without an effect on the head once the context is fixed,
(iii) frequent enough together with the events to build a train set where D <=> event and a reversed test set.

Units: 2 s windows [t - W, t) (W = --win frames) at the label-only level (no geometry):
  positive  t = an onset of the head (ego: AV-Stop ...; agent heads, e.g. Car:Stop: one per target track);
  negative  t every --stride frames with no onset in [t - W, t + W], the head not active at t - 1
            (agent heads: the target visible over the whole window).
Candidate D: "<group>:<label>" = some agent of the group (the target excluded) holds the label in at least --d_frac
of the window frames, for every label of the vocabulary, plus "<group>:present".
Context strata at t - 1 (the plausible causes, fixed by design):
  ego heads    jun = some vehicle at Jun, red = some TL Red/Amber, lead = some vehicle in VehLane
  agent heads  jun = the target at Jun, red = some TL Red/Amber, inc = the target in IncomLane
Per candidate: the 2x2 counts, P(D | pos), P(D | neg), the raw and the Mantel-Haenszel odds ratio over the strata,
the CMH test and a video bootstrap 95% CI of log OR_MH (windows of one video are not independent); and the selection
budget per split: train aligned (pos & D, neg & !D), reversed test (pos & !D, neg & D).
"No effect" candidates: CI of log OR_MH contains 0 and |log OR_MH| < log 1.5; the intervention of R1 (delete D's
tubes, keep the label) rests on this test.

  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    python scripts/shortcut_stats.py --heads AV-Stop,Car:Stop
"""
import argparse
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GROUPS_D = ("veh", "ped", "cyc", "tl")
RED = ("Red", "Amber")
_A = {}


def _winit(labels, head, win, stride, d_frac):
    from src.exp_roadpp import prim_rules as pr
    _A.update(pr=pr, labels=labels, head=head, win=win, stride=stride, d_frac=d_frac, ah=pr.agent_head(head))


def _counts(agents, T, excl=None):
    """{"<g>:<label>" / "<g>:present": (T,) int number of agents (the target excluded)}."""
    out = defaultdict(lambda: np.zeros(T, int))
    for uid, r in agents.items():
        if uid == excl or r["group"] not in GROUPS_D:
            continue
        g = r["group"]
        out[f"{g}:present"] += ~np.isnan(r["box"][:, 3])
        for n, v in r["lab"].items():
            out[f"{g}:{n}"] += v
    return out


def _windows(T, onsets, active, valid, cnt, ctx_fn, key):
    """[(key, t, y, stratum, [candidates])] of one unit."""
    W, S, f = _A["win"], _A["stride"], _A["d_frac"]
    cs = {c: np.convolve((v > 0).astype(float), np.ones(W), "full")[:T] for c, v in cnt.items()}   # frames in [t-W+1, t]
    on = np.zeros(T + 2 * W + 1, bool)
    for o in list(onsets) + list(np.nonzero(active[1:] & ~active[:-1])[0] + 1):   # also starts without an onset
        on[o] = True
    out = []
    ts = [(o, 1) for o in onsets if o >= W and valid[o - W:o].all()]
    for t in range(W, T - W, S):
        if on[t - W:t + W + 1].any() or active[t - 1] or not valid[t - W:t].all():
            continue
        ts.append((t, 0))
    for t, y in ts:
        ds = [c for c, s in cs.items() if s[t - 1] >= f * W]
        out.append((key, int(t), y, ctx_fn(t - 1), ds))
    return out


def video_windows(path):
    pr = _A["pr"]
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, _A["labels"])
    ah = _A["ah"]
    red_ = np.zeros(T, bool)
    for r in agents.values():
        if r["group"] == "tl":
            for n in RED:
                red_ |= r["lab"].get(n, np.zeros(T, bool))
    if ah is None:
        cnt = _counts(agents, T)
        onsets = pr.head_onsets(ego, _A["head"], T)
        active = np.array([_A["head"] in ego[t] for t in range(T)])
        jun, lead = cnt.get("veh:Jun", np.zeros(T)) > 0, cnt.get("veh:VehLane", np.zeros(T)) > 0
        ctx = lambda k: f"jun{int(jun[k])}red{int(red_[k])}lead{int(lead[k])}"
        return vid, _windows(T, onsets, active, np.ones(T, bool), cnt, ctx, vid)
    out = []
    base = _counts(agents, T)
    for uid, r in sorted(agents.items()):
        if not pr.is_target(r, ah):
            continue
        present = ~np.isnan(r["box"][:, 3])
        if present.sum() < pr.MIN_TRACK:
            continue
        lab = r["lab"].get(ah[1], np.zeros(T, bool)) & present
        onsets = pr.agent_onsets(lab, present)
        own = _counts({uid: r}, T)
        cnt = {c: v - own[c] if c in own else v for c, v in base.items()}
        jun, inc = r["lab"].get("Jun", np.zeros(T, bool)), r["lab"].get("IncomLane", np.zeros(T, bool))
        ctx = lambda k, jun=jun, inc=inc: f"jun{int(jun[k])}red{int(red_[k])}inc{int(inc[k])}"
        out += _windows(T, onsets, lab, present, cnt, ctx, uid)
    return vid, out


def mh(tab):
    """tab (S, 4) = per stratum [a = pos&D, b = pos&!D, c = neg&D, d = neg&!D] -> (log OR_MH, CMH chi2)."""
    a, b, c, d = tab.T.astype(float)
    n = a + b + c + d
    m = (a + b > 0) & (c + d > 0) & (a + c > 0) & (b + d > 0)    # strata with both classes and both D values
    a, b, c, d, n = a[m], b[m], c[m], d[m], n[m]
    z = ((a == 0) | (b == 0) | (c == 0) | (d == 0)).astype(float) * 0.5     # +0.5 in strata with a zero cell
    num, den = ((a + z) * (d + z) / (n + 4 * z)).sum(), ((b + z) * (c + z) / (n + 4 * z)).sum()
    lor = math.log(num / den) if num > 0 and den > 0 else float("nan")
    ea = (a + b) * (a + c) / n
    va = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    chi2 = (a - ea).sum() ** 2 / va.sum() if va.sum() > 0 else float("nan")
    return lor, chi2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--heads", default="AV-Stop,Car:Stop")
    ap.add_argument("--split_file", default="", help="a split json ({'splits': {train, val, test}}); "
                    "default: prim_rules' own split from the gt split_ids (load_split)")
    ap.add_argument("--out", default="/storage-01/ml-jsha/CauVid_output/roadpp/rpp_shortcut")
    ap.add_argument("--win", type=int, default=20)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--d_frac", type=float, default=0.5)
    ap.add_argument("--min_box_h", type=float, default=0.03)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--videos", type=int, default=0, help="first N videos only (debug)")
    a = ap.parse_args()
    os.environ["PR_MIN_BOX_H"] = str(a.min_box_h)          # before the import (prim_rules reads it at import)
    from src.exp_roadpp import prim_rules as pr

    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    split = (json.loads(Path(a.split_file).read_text())["splits"] if a.split_file
             else pr.load_split(out_root, ds))
    of = {v: s for s, vs in split.items() for v in vs}
    paths = [str(ds / "gt" / f"{v}_gt.json") for v in sorted(of) if (ds / "gt" / f"{v}_gt.json").exists()]
    paths = paths[:a.videos or None]
    sync = out_root / "sync" / f"{time.strftime('%Y%m%d-%H%M%S')}_shortcut_stats"
    sync.mkdir(parents=True, exist_ok=True)
    print(f"[stats] {len(paths)} videos, split " + ", ".join(f"{k} {len(v)}" for k, v in split.items())
          + f" -> {sync}", flush=True)

    md = [f"# Shortcut candidates (R1 step 1), {time.strftime('%Y-%m-%d %H:%M')}", "",
          f"videos {len(paths)}, window {a.win} frames, negative stride {a.stride}, D in >= {a.d_frac} of the "
          f"window, min_box_h {a.min_box_h}, video bootstrap {a.boot}", ""]
    res = {}
    for head in a.heads.split(","):
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_winit,
                                 initargs=(labels, head, a.win, a.stride, a.d_frac)) as ex:
            rows = [(vid, w) for vid, ws in ex.map(video_windows, paths, chunksize=4) for w in ws]
        cands = sorted({c for _v, w in rows for c in w[4]})
        strata = sorted({w[3] for _v, w in rows})
        vids = sorted({v for v, _w in rows})
        vi, si, ci = ({x: i for i, x in enumerate(z)} for z in (vids, strata, cands))
        y = np.array([w[2] for _v, w in rows], bool)
        V = np.array([vi[v] for v, _w in rows])
        Sx = np.array([si[w[3]] for _v, w in rows])
        Sp = np.array([of[v] for v, _w in rows])
        Dm = np.zeros((len(rows), len(cands)), bool)
        for k, (_v, w) in enumerate(rows):
            Dm[k, [ci[c] for c in w[4]]] = True
        print(f"[stats] {head}: {len(rows)} windows ({y.sum()} pos) in {len(vids)} videos, {len(cands)} candidates, "
              f"{len(strata)} strata, {time.time() - t0:.0f}s", flush=True)
        # per (video, stratum, candidate) the 2x2 cells -> bootstrap by resampling videos
        cell = np.zeros((len(vids), len(strata), len(cands), 4), np.int32)
        for yy, dd, q in ((1, 1, 0), (1, 0, 1), (0, 1, 2), (0, 0, 3)):
            m = (y == yy)
            for j in range(len(cands)):
                mm = m & (Dm[:, j] == dd)
                np.add.at(cell[:, :, j, q], (V[mm], Sx[mm]), 1)
        rng = np.random.default_rng(zlib.crc32(head.encode()))
        bsum = np.stack([cell[rng.integers(0, len(vids), len(vids))].sum(0) for _ in range(a.boot)])  # (B, S, J, 4)
        strat_pos = {s: int((y & (Sx == si[s])).sum()) for s in strata}
        strat_n = {s: int((Sx == si[s]).sum()) for s in strata}
        out = []
        for j, c in enumerate(cands):
            tab = cell[:, :, j].sum(0)
            lor, chi2 = mh(tab)
            bl = np.array([mh(bsum[b, :, j])[0] for b in range(a.boot)])
            bl = bl[np.isfinite(bl)]
            lo, hi = (np.percentile(bl, [2.5, 97.5]) if len(bl) > 10 else (float("nan"), float("nan")))
            n11, n10, n01, n00 = (int(x) for x in tab.sum(0))
            raw = math.log(((n11 + .5) * (n00 + .5)) / ((n10 + .5) * (n01 + .5)))
            sp_ = {}
            for s in ("train", "val", "test"):
                m = Sp == s
                d = Dm[:, j]
                sp_[s] = {"pos_D": int((m & y & d).sum()), "pos_noD": int((m & y & ~d).sum()),
                          "neg_D": int((m & ~y & d).sum()), "neg_noD": int((m & ~y & ~d).sum())}
            out.append({"cand": c, "n11": n11, "n10": n10, "n01": n01, "n00": n00,
                        "p_D_pos": n11 / max(n11 + n10, 1), "p_D_neg": n01 / max(n01 + n00, 1),
                        "log_or_raw": raw, "log_or_mh": lor, "ci": [float(lo), float(hi)], "cmh_chi2": chi2,
                        "cmh_p": math.erfc(math.sqrt(chi2 / 2)) if np.isfinite(chi2) else float("nan"),
                        "no_effect": bool(lo <= 0 <= hi and abs(lor) < math.log(1.5)), "split": sp_})
        res[head] = {"windows": len(rows), "pos": int(y.sum()), "videos": len(vids),
                     "strata": {s: [strat_pos[s], strat_n[s]] for s in strata}, "cands": out}
        md += [f"## {head}: {len(rows)} windows, {int(y.sum())} positives, {len(vids)} videos", "",
               "Strata (pos / windows): " + ", ".join(f"{s} {strat_pos[s]}/{strat_n[s]}" for s in strata), "",
               "Candidates with 0.05 <= P(D|neg) <= 0.95 and >= 10 pos with D, by |log OR_MH| (no effect first). "
               "Train aligned = pos&D / neg&!D; reversed test = pos&!D / neg&D.", "",
               "| D | P(D\\|pos) | P(D\\|neg) | OR raw | OR_MH [95% CI] | CMH p | no effect | train pos&D / neg&!D "
               "| test pos&!D / neg&D |", "|---|---|---|---|---|---|---|---|---|"]
        ok = [r for r in out if 0.05 <= r["p_D_neg"] <= 0.95 and r["n11"] >= 10 and np.isfinite(r["log_or_mh"])]
        for r in sorted(ok, key=lambda r: abs(r["log_or_mh"])):
            tr, te = r["split"]["train"], r["split"]["test"]
            md.append(f"| {r['cand']} | {r['p_D_pos']:.2f} | {r['p_D_neg']:.2f} | {math.exp(r['log_or_raw']):.2f} "
                      f"| {math.exp(r['log_or_mh']):.2f} [{math.exp(r['ci'][0]):.2f}, {math.exp(r['ci'][1]):.2f}] "
                      f"| {r['cmh_p']:.3g} | {'yes' if r['no_effect'] else ''} | {tr['pos_D']} / {tr['neg_noD']} "
                      f"| {te['pos_noD']} / {te['neg_D']} |")
        md.append("")
        (sync / "shortcut_stats.json").write_text(json.dumps(res, indent=1))
        (sync / "shortcut_stats.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    print(f"[stats] -> {sync}", flush=True)


if __name__ == "__main__":
    main()
