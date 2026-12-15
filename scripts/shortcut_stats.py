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

(2026-12-15, P0 "D hygiene") D must be chosen on train videos only, on the units R1 uses, with the ego speed fixed
(the defaults keep the window units on all videos above):
  --unit clip            the clip units of shortcut_clips.py (ego heads): positive [o - H - W, o + 1) (o an onset, the
                         head not active before), negative [t - H - W, t) every H + W frames without an onset nearby
                         (H = --hist, W = --win); the clip-level D status: has D = some agent of the group holds the
                         label in >= --d_on of the clip frames, lacks D <= --d_off, in between: out of that candidate's
                         2x2. Strata at the decision frame (o, resp. t) - 1 as for the windows.
  --ego_speed_strata N   the ego-speed bin joins the stratum key: the ego's speed as prim_rules estimates it
                         (add_headway -> ego_speed_boxes; with --wod3d the Waymo ego speed where measured, add_wod3d)
                         averaged over the W frames before the decision frame, N quantile bins over the units of the
                         run (the cut points recorded; spNA = unknown speed)
  --fold_meta <ds>/meta  per fold of --folds the stats on that fold's train + val source videos only (the clip names
                         of split_nat_f<k>.json -> videos); a per-fold verdict per candidate
  equivalence (TOST)     equivalent = the 90% video-bootstrap CI of log OR_MH inside (-m, m), m = --eq_margin (log 1.5);
                         the bootstrap TOST p; the number of candidates screened / with no effect / equivalent (each
                         verdict is per candidate: with many screened, some pass by chance)

  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    python scripts/shortcut_stats.py --heads AV-Stop,Car:Stop
  (train-only per fold, as R1 uses it: scripts/rpp_shortcut.sh stats)
    python scripts/shortcut_stats.py --heads AV-Stop --unit clip --ego_speed_strata 3 \
      --fold_meta /storage-01/ml-jsha/CauVid_Data/synthetic/rpp_sc_lpark/meta --folds 0,1,2
"""
import argparse
import json
import math
import os
import re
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


def _winit(cfg):
    from src.exp_roadpp import prim_rules as pr
    _A.update(cfg, pr=pr, ah=pr.agent_head(cfg["head"]))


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


def _clips(T, onsets, active, cnt, ctx_fn, key):
    """(2026-12-15, --unit clip) the clip units of shortcut_clips.video_clips (replicated exactly: there they are cut
    inline while the clip gt is written) with the clip-level D status of every candidate ->
    [(key, t, y, stratum, [has D], [in between: out of the candidate's 2x2])], t = the decision frame (o / t)."""
    H, W, on_, off_ = _A["hist"], _A["win"], _A["d_on"], _A["d_off"]
    starts = set(onsets) | set((np.nonzero(active[1:] & ~active[:-1])[0] + 1).tolist())
    cl = []
    for o in onsets:                    # positive [o - H - W, o + 1): the head not active before the onset
        if o - H - W >= 0 and not active[o - H - W:o].any():
            cl.append((o - H - W, o + 1, 1))
    t = H + W
    while t + W <= T:                   # negative [t - H - W, t): no start in [s, t + W], not active; then t += H + W
        s = t - H - W
        if not any(s <= x <= t + W for x in starts) and not active[s:t].any():
            cl.append((s, t, 0))
            t += H + W
        else:
            t += W
    cum = {c: np.concatenate([[0], np.cumsum(v > 0)]) for c, v in cnt.items()}   # frames with D in [0, t)
    out = []
    for s, e, y in cl:
        t = e - 1 if y else e
        has, mid = [], []
        for c, cs in cum.items():
            fr = int(cs[e] - cs[s]) / (e - s)          # = shortcut_clips' don[s:e].mean()
            if fr >= on_:
                has.append(c)
            elif fr > off_:
                mid.append(c)
        out.append((key, int(t), y, ctx_fn(t - 1), has, mid))
    return out


def _units(T, onsets, active, valid, cnt, ctx_fn, key):
    """The units of --unit: [(key, t, y, stratum, [has D], [out of the 2x2])] (windows: the D status is binary)."""
    if _A["unit"] == "clip":
        return _clips(T, onsets, active, cnt, ctx_fn, key)
    return [w + ([],) for w in _windows(T, onsets, active, valid, cnt, ctx_fn, key)]


def _ego_speed(vid, T, agents):
    """(2026-12-15, --ego_speed_strata) (T,) the ego's speed as prim_rules estimates it (nan: unknown) and whether the
    Waymo ego speed was used: add_headway (the boxes' closing speeds) -> ego_speed_boxes; with PR_WOD3D (--wod3d) the
    measured ego speed of <wod3d>/<vid>.npz where finite (add_wod3d: ego[:, 0], the file's length must be T)."""
    pr = _A["pr"]
    if _A.get("d_ex"):      # (2026-12-15) as R1 (--pr_calib_exclude dstr): the dataset D's tubes never enter the
        g, lab = _A["d_ex"].split(":", 1)   # horizon / ego speed (parked cars are labelled Stop: else the speed bin,
        agents = {u: r for u, r in agents.items()   # spNA above all, is a proxy of D); video level: any frame with D
                  if not (r["group"] == g and lab in r["lab"] and r["lab"][lab].any())}
    pr.add_headway(vid, T, agents)              # only adds r["dq"]; boxes and labels unchanged
    sp = pr._G.get("ego_sp")
    sp = np.full(T, np.nan) if sp is None else np.asarray(sp, float)
    return sp, pr._G.get("w3_ego") is not None


def _with_speed(units, sp):
    """+ the ego's mean speed over [t - W, t) of each unit (nan: unknown; None without --ego_speed_strata)."""
    if sp is None:
        return [u + (None,) for u in units]
    W, out = _A["win"], []
    for u in units:
        seg = sp[max(0, u[1] - W):u[1]]
        out.append(u + (float(np.nanmean(seg)) if np.isfinite(seg).any() else float("nan"),))
    return out


def video_windows(path):
    pr = _A["pr"]
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, _A["labels"])
    ah = _A["ah"]
    sp, w3 = _ego_speed(vid, T, agents) if _A["speed"] else (None, False)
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
        return vid, _with_speed(_units(T, onsets, active, np.ones(T, bool), cnt, ctx, vid), sp), w3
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
        out += _units(T, onsets, lab, present, cnt, ctx, uid)
    return vid, _with_speed(out, sp), w3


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


def clip_video(name):
    """(2026-12-15) "<video>_c<start>" (do-pair arms "...__ped1" / "__ped0") -> the source video."""
    m = re.fullmatch(r"(.+)_c\d+(?:__ped[01])?", name)
    if m is None:
        raise SystemExit(f"[stats] not a clip name: {name}")
    return m.group(1)


def fold_runs(a):
    """(2026-12-15, --fold_meta) per fold k: ({video: "train" / "val"} of split_nat_f<k>.json, info); the fold's test
    videos never enter. Videos without any clip of the clip dataset are in no split file and stay out."""
    runs = []
    for k in [int(x) for x in a.folds.split(",") if x.strip()]:
        f = Path(a.fold_meta) / f"split_nat_f{k}.json"
        js = json.loads(f.read_text())
        sp = js["splits"]
        if "fold" in js and int(js["fold"]) != k:
            raise SystemExit(f"[stats] {f}: fold {js['fold']} != {k}")
        vs = {s: {clip_video(c) for c in sp.get(s, [])} for s in ("train", "val", "test")}
        if (vs["train"] | vs["val"]) & vs["test"] or vs["train"] & vs["val"]:
            raise SystemExit(f"[stats] {f}: a video in two splits")
        of = {**{v: "train" for v in vs["train"]}, **{v: "val" for v in vs["val"]}}
        runs.append((k, of, {"file": str(f), "videos_train": len(vs["train"]), "videos_val": len(vs["val"]),
                             "videos_test_excluded": len(vs["test"])}))
    return runs


def head_stats(head, rows, of, a, seed, t0, folded=False):
    """The 2x2 per candidate and stratum, OR_MH, CMH, the video bootstrap CI and TOST over `rows` [(video, unit)]
    -> (json dict, md lines)."""
    uw = "windows" if a.unit == "window" else "clips"
    sp_info = None
    keys = [w[3] for _v, w in rows]
    if a.ego_speed_strata > 0:          # (2026-12-15) the ego-speed bin joins the stratum key
        spv = np.array([w[6] for _v, w in rows], float)
        fin = np.isfinite(spv)
        cuts = (np.quantile(spv[fin], np.arange(1, a.ego_speed_strata) / a.ego_speed_strata).tolist()
                if fin.any() else [])
        keys = [k + (f"sp{int(np.searchsorted(cuts, v, side='right'))}" if np.isfinite(v) else "spNA")
                for k, v in zip(keys, spv)]
        sp_info = {"bins": a.ego_speed_strata, "cuts_mps": [round(float(c), 3) for c in cuts],
                   "units_unknown": int((~fin).sum()), "units": len(rows)}
    cands = sorted({c for _v, w in rows for c in w[4]})
    strata = sorted(set(keys))
    vids = sorted({v for v, _w in rows})
    vi, si, ci = ({x: i for i, x in enumerate(z)} for z in (vids, strata, cands))
    y = np.array([w[2] for _v, w in rows], bool)
    V = np.array([vi[v] for v, _w in rows], int)
    Sx = np.array([si[k] for k in keys], int)
    Sp = np.array([of[v] for v, _w in rows])
    Dm = np.zeros((len(rows), len(cands)), bool)
    Xm = np.zeros((len(rows), len(cands)), bool)     # (--unit clip) D status in between: out of the candidate's 2x2
    for k, (_v, w) in enumerate(rows):
        Dm[k, [ci[c] for c in w[4]]] = True
        Xm[k, [ci[c] for c in w[5] if c in ci]] = True
    print(f"[stats] {head}: {len(rows)} {uw} ({y.sum()} pos) in {len(vids)} videos, {len(cands)} candidates, "
          f"{len(strata)} strata, {time.time() - t0:.0f}s", flush=True)
    if not rows:
        return {uw: 0, "pos": 0, "videos": 0, "strata": {}, "cands": [], "screened": 0}, \
            [f"## {head}: no {uw}", ""]
    # per (video, stratum, candidate) the 2x2 cells -> bootstrap by resampling videos
    cell = np.zeros((len(vids), len(strata), len(cands), 4), np.int32)
    for yy, dd, q in ((1, 1, 0), (1, 0, 1), (0, 1, 2), (0, 0, 3)):
        m = (y == yy)
        for j in range(len(cands)):
            mm = m & (Dm[:, j] == dd) & ~Xm[:, j]
            np.add.at(cell[:, :, j, q], (V[mm], Sx[mm]), 1)
    rng = np.random.default_rng(seed)
    bsum = np.stack([cell[rng.integers(0, len(vids), len(vids))].sum(0) for _ in range(a.boot)])  # (B, S, J, 4)
    strat_pos = {s: int((y & (Sx == si[s])).sum()) for s in strata}
    strat_n = {s: int((Sx == si[s]).sum()) for s in strata}
    me = a.eq_margin
    out = []
    for j, c in enumerate(cands):
        tab = cell[:, :, j].sum(0)
        lor, chi2 = mh(tab)
        bl = np.array([mh(bsum[b, :, j])[0] for b in range(a.boot)])
        bl = bl[np.isfinite(bl)]
        lo, hi = (np.percentile(bl, [2.5, 97.5]) if len(bl) > 10 else (float("nan"), float("nan")))
        # (2026-12-15) TOST: equivalent = the 90% CI inside (-m, m); p = the larger bootstrap tail beyond a margin
        lo9, hi9 = (np.percentile(bl, [5, 95]) if len(bl) > 10 else (float("nan"), float("nan")))
        p_tost = float(max((bl <= -me).mean(), (bl >= me).mean())) if len(bl) > 10 else float("nan")
        n11, n10, n01, n00 = (int(x) for x in tab.sum(0))
        raw = math.log(((n11 + .5) * (n00 + .5)) / ((n10 + .5) * (n01 + .5)))
        sp_ = {}
        for s in ("train", "val", "test"):
            m = Sp == s
            d, x = Dm[:, j], Xm[:, j]
            sp_[s] = {"pos_D": int((m & y & d).sum()), "pos_noD": int((m & y & ~d & ~x).sum()),
                      "neg_D": int((m & ~y & d).sum()), "neg_noD": int((m & ~y & ~d & ~x).sum())}
        out.append({"cand": c, "n11": n11, "n10": n10, "n01": n01, "n00": n00,
                    "p_D_pos": n11 / max(n11 + n10, 1), "p_D_neg": n01 / max(n01 + n00, 1),
                    "log_or_raw": raw, "log_or_mh": lor, "ci": [float(lo), float(hi)], "cmh_chi2": chi2,
                    "cmh_p": math.erfc(math.sqrt(chi2 / 2)) if np.isfinite(chi2) else float("nan"),
                    "no_effect": bool(lo <= 0 <= hi and abs(lor) < math.log(1.5)), "split": sp_,
                    "ci90": [float(lo9), float(hi9)], "tost_p": p_tost, "equivalent": bool(-me < lo9 and hi9 < me),
                    "n_out": int(Xm[:, j].sum())})
    ok = [r for r in out if 0.05 <= r["p_D_neg"] <= 0.95 and r["n11"] >= 10 and np.isfinite(r["log_or_mh"])]
    n_ok = len(ok)
    for r in out:
        r["screened"] = any(r is q for q in ok)
        r["equivalent_bonf"] = bool(r["screened"] and np.isfinite(r["tost_p"]) and r["tost_p"] * n_ok < 0.05)
    n_ne, n_eq = sum(r["no_effect"] for r in ok), sum(r["equivalent"] for r in ok)
    n_bf = sum(r["equivalent_bonf"] for r in ok)
    res = {uw: len(rows), "pos": int(y.sum()), "videos": len(vids),
           "strata": {s: [strat_pos[s], strat_n[s]] for s in strata}, "cands": out,
           "unit": a.unit, "screened": n_ok, "n_cands": len(out), "n_no_effect": n_ne, "n_equivalent": n_eq,
           "n_equivalent_bonf": n_bf, "eq_margin": me}
    if sp_info is not None:
        res["ego_speed"] = sp_info
    md = ([f"## {head}: {len(rows)} {uw}, {int(y.sum())} positives, {len(vids)} videos", ""] if not folded else [])
    if sp_info is not None:
        md += [f"Ego-speed bins (m/s cut points): {sp_info['cuts_mps']}; unknown speed (spNA): "
               f"{sp_info['units_unknown']} / {len(rows)} {uw}", ""]
    md += [f"Strata (pos / {uw}): " + ", ".join(f"{s} {strat_pos[s]}/{strat_n[s]}" for s in strata), "",
           "Candidates with 0.05 <= P(D|neg) <= 0.95 and >= 10 pos with D, by |log OR_MH| (no effect first). "
           "Train aligned = pos&D / neg&!D; reversed test = pos&!D / neg&D.", "",
           "| D | P(D\\|pos) | P(D\\|neg) | OR raw | OR_MH [95% CI] | CMH p | no effect | train pos&D / neg&!D "
           "| test pos&!D / neg&D | OR_MH 90% CI | TOST p | equivalent |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    show = ok
    if a.cands:                         # (2026-12-15) --cands: the table only; the counts stay over every candidate
        cs = a.cands.split(",")
        show = [r for r in out if r["cand"] in cs and np.isfinite(r["log_or_mh"])]
    for r in sorted(show, key=lambda r: abs(r["log_or_mh"])):
        tr, te = r["split"]["train"], r["split"]["test"]
        eq = ("yes (Bonf.)" if r["equivalent_bonf"] else "yes") if r["equivalent"] else ""
        md.append(f"| {r['cand']}{'' if r['screened'] else ' (not screened)'} | {r['p_D_pos']:.2f} "
                  f"| {r['p_D_neg']:.2f} | {math.exp(r['log_or_raw']):.2f} "
                  f"| {math.exp(r['log_or_mh']):.2f} [{math.exp(r['ci'][0]):.2f}, {math.exp(r['ci'][1]):.2f}] "
                  f"| {r['cmh_p']:.3g} | {'yes' if r['no_effect'] else ''} | {tr['pos_D']} / {tr['neg_noD']} "
                  + ("| - |" if folded else f"| {te['pos_noD']} / {te['neg_D']} |")
                  + f" {math.exp(r['ci90'][0]):.2f}, {math.exp(r['ci90'][1]):.2f} | {r['tost_p']:.3g} | {eq} |")
    md += ["", f"Screened {n_ok} of {len(out)} candidates (the filter above): no effect {n_ne}, equivalent {n_eq} "
           f"(90% CI of OR_MH inside ({math.exp(-me):.2f}, {math.exp(me):.2f})), equivalent after Bonferroni over "
           f"the {n_ok} screened (TOST p x {n_ok} < .05; bootstrap p resolution 1/{a.boot}) {n_bf}. Multiple testing: "
           f"each verdict is per candidate; 'no effect' is a failed test (low power: no evidence for no effect), and "
           f"up to 5% of the screened candidates with a real effect >= the margin pass 'equivalent' by chance "
           f"(<= {0.05 * n_ok:.1f} here).", ""]
    return res, md


def fold_verdicts(per, a, d_ds):
    """(2026-12-15) per = {fold: head_stats dict} -> ({cand: per-fold verdicts}, md lines)."""
    ks = list(per)
    byc = {k: {r["cand"]: r for r in per[k]["cands"]} for k in ks}
    cs = a.cands.split(",") if a.cands else sorted({c for k in ks for c, r in byc[k].items() if r["screened"]})
    if d_ds and d_ds not in cs:
        cs = [d_ds] + cs
    ver = {}
    for c in cs:
        rs = [byc[k].get(c) for k in ks]
        ver[c] = {"fold": ks, "log_or_mh": [r["log_or_mh"] if r else None for r in rs],
                  "ci": [r["ci"] if r else None for r in rs], "ci90": [r["ci90"] if r else None for r in rs],
                  "tost_p": [r["tost_p"] if r else None for r in rs],
                  "screened": [bool(r and r["screened"]) for r in rs],
                  "no_effect": [bool(r and r["no_effect"]) for r in rs],
                  "equivalent": [bool(r and r["equivalent"]) for r in rs]}
        v = ver[c]
        v["no_effect_all"] = all(s and n for s, n in zip(v["screened"], v["no_effect"]))
        v["equivalent_all"] = all(s and e for s, e in zip(v["screened"], v["equivalent"]))

    def cell(r):
        if r is None:
            return "(no D)"
        if not np.isfinite(r["log_or_mh"]):
            return "nan" + ("" if r["screened"] else " *")
        fl = ("N" if r["no_effect"] else "") + ("E" if r["equivalent"] else "")
        return (f"{math.exp(r['log_or_mh']):.2f} [{math.exp(r['ci'][0]):.2f}, {math.exp(r['ci'][1]):.2f}] "
                f"{fl or '-'}{'' if r['screened'] else ' *'}")

    def sk(c):
        ls = [abs(x) for x in ver[c]["log_or_mh"] if x is not None and np.isfinite(x)]
        return (-sum(s and n for s, n in zip(ver[c]["screened"], ver[c]["no_effect"])), max(ls) if ls else 9.)
    md = ["Cell = OR_MH [95% CI] and the verdict: N = no effect (CI contains 1, |log OR_MH| < log 1.5), E = "
          f"equivalent (TOST: 90% CI inside ({math.exp(-a.eq_margin):.2f}, {math.exp(a.eq_margin):.2f})), - neither; "
          "* = not screened in that fold (P(D|neg) outside [.05, .95] or < 10 pos with D); (no D) = D never held.", "",
          "| D | " + " | ".join(f"fold {k}" for k in ks) + " | no effect in all folds | equivalent in all folds |",
          "|---|" + "---|" * len(ks) + "---|---|"]
    for c in sorted(cs, key=sk):
        md.append(f"| {c}{' (dataset D)' if c == d_ds else ''} | "
                  + " | ".join(cell(byc[k].get(c)) for k in ks)
                  + f" | {'yes' if ver[c]['no_effect_all'] else ''} | {'yes' if ver[c]['equivalent_all'] else ''} |")
    md += ["", "Screened per fold: " + "; ".join(
        f"fold {k} {per[k].get('screened', 0)} of {per[k].get('n_cands', 0)} (no effect {per[k].get('n_no_effect', 0)}"
        f", equivalent {per[k].get('n_equivalent', 0)})" for k in ks)]
    if d_ds:
        v = ver[d_ds]
        md.append(f"Dataset D {d_ds}: no effect in all folds {'yes' if v['no_effect_all'] else 'NO'}, equivalent in "
                  f"all folds {'yes' if v['equivalent_all'] else 'NO'}.")
    return ver, md + [""]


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
    # (2026-12-15, P0 D hygiene) the units R1 uses, the ego speed fixed, train videos only, equivalence
    ap.add_argument("--unit", default="window", choices=("window", "clip"),
                    help="clip: the clip units of shortcut_clips.py (ego heads) with the clip-level D status")
    ap.add_argument("--hist", type=int, default=60, help="--unit clip: history frames before the window (as clips)")
    ap.add_argument("--d_on", type=float, default=0.5, help="--unit clip: has D in >= this share of the clip frames")
    ap.add_argument("--d_off", type=float, default=0.05, help="--unit clip: lacks D in <= this share")
    ap.add_argument("--ego_speed_strata", type=int, default=0,
                    help="N > 0: N quantile bins of the ego speed (mean over the W frames before the decision frame) "
                         "join the stratum key")
    ap.add_argument("--wod3d", default="", help="--ego_speed_strata: the Waymo ego speed where measured (prim_rules "
                    "--pr_wod3d files, e.g. /storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c)")
    ap.add_argument("--fold_meta", default="", help="<clip dataset>/meta: per fold of --folds the stats on its train + "
                    "val source videos only (split_nat_f<k>.json)")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--eq_margin", type=float, default=math.log(1.5), help="TOST margin on log OR_MH")
    ap.add_argument("--cands", default="", help="a,b,c: the tables show these only (the counts: every candidate)")
    a = ap.parse_args()
    os.environ["PR_MIN_BOX_H"] = str(a.min_box_h)          # before the import (prim_rules reads it at import)
    if a.wod3d:
        os.environ["PR_WOD3D"] = a.wod3d                   # read at import (W3D; add_headway -> add_wod3d)
    from src.exp_roadpp import prim_rules as pr

    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    d_ds, meta_sum = "", {}
    if a.fold_meta:
        runs = fold_runs(a)
        sf = Path(a.fold_meta) / "summary.json"
        meta_sum = json.loads(sf.read_text()) if sf.exists() else {}
        d_ds = meta_sum.get("d", "")
        for k_, v_ in (("hist", a.hist), ("win", a.win)):
            if a.unit == "clip" and k_ in meta_sum and int(meta_sum[k_]) != v_:
                print(f"[stats] WARNING: --{k_} {v_} != the clip dataset's {meta_sum[k_]} ({sf})", flush=True)
        vset = sorted(set().union(*[set(of_) for _k, of_, _i in runs]))
    else:
        split = (json.loads(Path(a.split_file).read_text())["splits"] if a.split_file
                 else pr.load_split(out_root, ds))
        of = {v: s for s, vs in split.items() for v in vs}
        runs = [(None, of, None)]
        vset = sorted(of)
    paths = [str(ds / "gt" / f"{v}_gt.json") for v in vset if (ds / "gt" / f"{v}_gt.json").exists()]
    paths = paths[:a.videos or None]
    sync = out_root / "sync" / f"{time.strftime('%Y%m%d-%H%M%S')}_shortcut_stats"
    sync.mkdir(parents=True, exist_ok=True)
    if a.fold_meta:
        print(f"[stats] {len(paths)} videos (train + val of the folds), folds " + "; ".join(
            f"{k} train {i['videos_train']} val {i['videos_val']} (test {i['videos_test_excluded']} out)"
            for k, _of, i in runs) + f" -> {sync}", flush=True)
    else:
        print(f"[stats] {len(paths)} videos, split " + ", ".join(f"{k} {len(v)}" for k, v in split.items())
              + f" -> {sync}", flush=True)

    md = [f"# Shortcut candidates (R1 step 1), {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if a.unit == "window":
        md += [f"videos {len(paths)}, window {a.win} frames, negative stride {a.stride}, D in >= {a.d_frac} of the "
               f"window, min_box_h {a.min_box_h}, video bootstrap {a.boot}", ""]
    else:
        md += [f"videos {len(paths)}, the clip units of shortcut_clips.py (history {a.hist} + window {a.win} frames; "
               f"negatives every {a.hist + a.win} frames), D status over the clip (has >= {a.d_on}, lacks <= "
               f"{a.d_off}, in between: out of that candidate's 2x2), min_box_h {a.min_box_h}, video bootstrap "
               f"{a.boot}", ""]
    if a.ego_speed_strata:
        md.append(f"Strata + the ego speed: {a.ego_speed_strata} quantile bins of the mean ego speed over the {a.win} "
                  f"frames before the decision frame (prim_rules' box estimate"
                  + (f", the tubes of the dataset D {d_ds} excluded as in R1" if d_ds else "")
                  + (f"; the Waymo ego speed of {a.wod3d} where measured" if a.wod3d else "") + "; spNA = unknown).")
    if a.fold_meta:
        md.append(f"Per fold ({a.folds}) on the train + val source videos only ({a.fold_meta}/split_nat_f<k>.json; "
                  f"the fold's test videos never enter); D of the clip dataset: {d_ds or '?'}.")
    md.append(f"Equivalence (TOST): equivalent = the 90% video-bootstrap CI of OR_MH inside "
              f"({math.exp(-a.eq_margin):.2f}, {math.exp(a.eq_margin):.2f}); TOST p = the larger bootstrap tail "
              "beyond a margin.")
    if a.cands:
        md.append(f"Tables restricted to --cands {a.cands}; the screened counts are over every candidate.")
    md.append("")
    uw = "windows" if a.unit == "window" else "clips"
    cfg = dict(labels=labels, win=a.win, stride=a.stride, d_frac=a.d_frac, unit=a.unit, hist=a.hist, d_on=a.d_on,
               d_off=a.d_off, speed=a.ego_speed_strata > 0, d_ex=d_ds)
    res = {}
    for head in a.heads.split(","):
        if a.unit == "clip" and pr.agent_head(head) is not None:
            print(f"[stats] {head}: skipped (--unit clip: ego heads only, as shortcut_clips.py)", flush=True)
            md += [f"## {head}: skipped (--unit clip: ego heads only, as shortcut_clips.py)", ""]
            continue
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_winit, initargs=({**cfg, "head": head},)) as ex:
            got = list(ex.map(video_windows, paths, chunksize=4))
        rows_all = [(vid, w) for vid, ws, _w3 in got for w in ws]
        n_w3 = sum(w3 for _v, _ws, w3 in got)
        if runs[0][0] is None:
            res[head], m_ = head_stats(head, rows_all, runs[0][1], a, zlib.crc32(head.encode()), t0)
            if "ego_speed" in res[head]:
                res[head]["ego_speed"]["videos_wod3d"] = n_w3
            md += m_
        else:
            per, md_f = {}, []
            for k, of_k, info in runs:
                rows = [(v, w) for v, w in rows_all if v in of_k]
                per[k], m_ = head_stats(f"{head} fold {k}", rows, of_k, a, zlib.crc32(f"{head}:f{k}".encode()),
                                        t0, folded=True)
                per[k].update(info)
                md_f += [f"### {head}, fold {k}: train {info['videos_train']} + val {info['videos_val']} videos "
                         f"(the {info['videos_test_excluded']} test videos excluded): {per[k].get(uw, 0)} {uw}, "
                         f"{per[k]['pos']} positives, "
                         f"{per[k]['videos']} videos with units", ""] + m_
            ver, m_v = fold_verdicts(per, a, d_ds)
            res[head] = {"unit": a.unit, "dataset_d": d_ds, "folds": {str(k): v for k, v in per.items()},
                         "verdict": ver, "videos_wod3d": n_w3}
            md += [f"## {head}: per-fold verdicts (train + val videos of each fold only)", ""] + m_v + md_f
        (sync / "shortcut_stats.json").write_text(json.dumps(res, indent=1))
        (sync / "shortcut_stats.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    print(f"[stats] -> {sync}", flush=True)


if __name__ == "__main__":
    main()
