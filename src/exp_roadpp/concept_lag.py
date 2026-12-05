"""Agent concepts from box changes, and when box quantities relate to a head (2026-12-05, the user: the box height of a
parked car changes too; can these changes be linked to concepts? and if many boxes' changes relate to braking at some
point in time, learn that relation. Principle: diagnostics only improve the generic primitives / the rule method, never
a head-specific predicate; the primitives should support time awareness.)

A  concepts (head-free, SUMO truth as the teacher, tier C; inputs the boxes only, tier A -> a box model, tier B):
   per agent and frame, from its own box track and the scene's (the ego's motion): stopped (speed < 0.5 m/s), moving
   the ego's way / oncoming / crossing (heading vs the ego's, speed >= 1), slowing (speed -1 m/s in 1 s). Features
   (`track_features`): size, offset, bottom, looming / lateral / outward drift over 0.5 / 1 / 2 s, the expansion
   rate outward drift / offset (a world-fixed point drifts from the focus of expansion at the looming rate), and the
   same relative to the scene's median (the ego's own motion). Learners: a gradient-boosted model (AUC, F1 at the val
   threshold, top features) and a symbolic rule of <= 2 threshold literals (precision / recall), per group.
   The concept models then give per frame counts ("vehicles stopped", "pedestrians crossing") and the concept
   probabilities of the centre vehicle / the largest pedestrian: new scene quantities ("cn:", a learned predicate:
   a rule needs another literal besides them).
B  time relation (the rule method, run for any head): scene quantities (`SCALARS`: counts, the scene's looming /
   drift, the light's box, the centre vehicle, the largest pedestrian, the concept quantities, their changes over
   1 s / 3 s; no change of the ego's own speed: that is the brake) aggregated over windows before the row (now,
   [0-5), [5-10), [10-20), [20-40), [40-80) frames ago; max and min), AUC of the head's positive rows vs negative
   rows (prim_rules' rows); the lag profile of the top quantities; the top --cl_top (quantity, window, agg, side)
   with cuts at quantiles of the positives become atoms "cl:<q>.<agg><op><cut>@<window>" (true: at some frame in
   the window) written to spec.json for `prim_rules --pr_extra` (C).

    ./run_roadpp_docker.sh --gpu none --concept_lag -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_concept_lag/concept_lag.md / .json / spec.json / concepts.pkl.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # before numpy / sklearn load:
    os.environ.setdefault(_v, "8")      # several runs at once on all cores oversubscribe (2026-12-05)
import gzip
import json
import pickle
import time
import warnings
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSION = "c1"
FPS = 10
CONCEPTS = ("stopped", "same_way", "oncoming", "crossing", "slowing")
AGENT_GROUPS = ("veh", "ped", "cyc")
KS = (5, 10, 20)
FEATS = (["is_veh", "is_ped", "is_cyc", "h", "aspect", "cx", "off", "bottom", "age"]
         + [f"loom{k}" for k in KS] + [f"dcx{k}" for k in KS] + [f"out{k}" for k in KS] + [f"expx{k}" for k in KS]
         + ["dbot10", "scene_loom", "scene_dcx", "scene_expx", "loom_rel", "dcx_rel", "expx_rel", "loom_m_expx"])
WINDOWS = [("now", 0, 1), ("[0-5)", 0, 5), ("[5-10)", 5, 10), ("[10-20)", 10, 20), ("[20-40)", 20, 40),
           ("[40-80)", 40, 80)]                     # (name, a, b): frames t - b + 1 .. t - a
BASE = ["n_veh", "n_ped", "n_cyc", "scene_loom", "scene_dcx", "scene_expx", "tl_h", "tl_loom", "cveh_h", "cveh_loom",
        "cveh_bottom", "lped_h", "lped_loom", "lped_off", "lped_out"]
CONCEPT_Q = ([f"n_{g}_{c}" for g in ("veh", "ped") for c in CONCEPTS] + [f"cveh_{c}" for c in CONCEPTS]
             + [f"lped_{c}" for c in CONCEPTS])
NO_DELTA = {"scene_loom", "scene_expx", "scene_dcx"}          # the ego's own motion: its change is the head itself
DELTA_SRC = [q for q in BASE + CONCEPT_Q if q not in NO_DELTA | {"lped_off", "lped_out"}]
SCALARS = BASE + CONCEPT_Q + [f"d{L // FPS}s:{q}" for L in (10, 30) for q in DELTA_SRC]


# ---------------------------------------------------------------- features (pure, numpy)
def _rate(x, k, log=False):
    out = np.full(len(x), np.nan)
    if len(x) > k:
        a = np.log(x) if log else x
        out[k:] = (a[k:] - a[:-k]) / (k / FPS)
    return out


def track_quantities(box):
    """(T, 4) box (nan: absent) -> dict of (T,) per agent quantities (no scene reference yet)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.clip(box[:, 3] - box[:, 1], 1e-4, None)
        h[np.isnan(box[:, 3])] = np.nan
        w = box[:, 2] - box[:, 0]
        cx = (box[:, 0] + box[:, 2]) / 2
        off = cx - 0.5
        q = {"h": h, "aspect": w / h, "cx": cx, "off": np.abs(off), "bottom": box[:, 3]}
        present = ~np.isnan(h)
        age = np.zeros(len(h))
        run = 0
        for t in range(len(h)):
            run = run + 1 if present[t] else 0
            age[t] = min(run, 50) if present[t] else np.nan
        q["age"] = age
        for k in KS:
            q[f"loom{k}"] = _rate(h, k, log=True)
            q[f"dcx{k}"] = _rate(cx, k)
            q[f"out{k}"] = np.sign(off) * q[f"dcx{k}"]
            q[f"expx{k}"] = q[f"out{k}"] / np.maximum(np.abs(off), 0.02)
        q["dbot10"] = _rate(box[:, 3], 10)
    return q


def scene_reference(qs, T):
    """(scene_loom, scene_dcx, scene_expx): per frame the median over the agents (the ego's motion), nan if none."""
    out = []
    for key in ("loom10", "dcx10", "expx10"):
        if not qs:
            out.append(np.full(T, np.nan))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.append(np.nanmedian(np.stack([q[key] for q in qs]), axis=0))
    return tuple(out)


def track_features(group, q, scene):
    """(T, len(FEATS)) features of one agent given its quantities and the scene reference."""
    sl, sd, se = scene
    T = len(q["h"])
    one = lambda v: np.full(T, float(v))
    cols = [one(group == "veh"), one(group == "ped"), one(group == "cyc")]
    cols += [q[k] for k in ("h", "aspect", "cx", "off", "bottom", "age")]
    cols += [q[f"loom{k}"] for k in KS] + [q[f"dcx{k}"] for k in KS] + [q[f"out{k}"] for k in KS]
    cols += [q[f"expx{k}"] for k in KS] + [q["dbot10"], sl, sd, se]
    cols += [q["loom10"] - sl, q["dcx10"] - sd, q["expx10"] - sl, q["loom10"] - q["expx10"]]
    F = np.stack(cols, axis=1)
    F[np.isnan(q["h"])] = np.nan
    return F


def video_features(agents, T):
    """{uid: (group, (T, F) features)} of a video's agent tracks (traffic lights excluded), and the scene reference
    (T frames: a video may have no agent at all)."""
    recs = {u: r for u, r in agents.items() if r["group"] in AGENT_GROUPS}
    qs = {u: track_quantities(r["box"]) for u, r in recs.items()}
    scene = scene_reference(list(qs.values()), T)
    return {u: (recs[u]["group"], track_features(recs[u]["group"], qs[u], scene)) for u in recs}, qs, scene


# ---------------------------------------------------------------- truth concepts (pure)
def heading_diff(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def world_concepts(world, sumo_id, T):
    """(T, len(CONCEPTS)) float (nan: agent or ego absent) of one agent from the SUMO world frames."""
    out = np.full((T, len(CONCEPTS)), np.nan)
    for t in range(min(T, len(world))):
        fr = world[t]
        a = fr["veh"].get(sumo_id) or fr["ped"].get(sumo_id)
        e = fr["veh"].get("ego")
        if a is None or e is None:
            continue
        sp = a["speed"]
        d = heading_diff(a["angle"], e["angle"])
        mov = sp >= 1.0
        prev = None
        if t >= FPS:
            prev = world[t - FPS]["veh"].get(sumo_id) or world[t - FPS]["ped"].get(sumo_id)
        out[t] = [sp < 0.5, mov and d < 30, mov and d > 150, mov and 60 <= d <= 120,
                  np.nan if prev is None else float(sp - prev["speed"] < -1.0)]
    return out


# ---------------------------------------------------------------- symbolic concept rule (pure)
def f1_of(pred, y):
    tp = int((pred & y).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(y.sum()), 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def literal_bank(X, names, qs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """[(text, feature index, op, cut)] threshold literals at the deciles of X (nan: false)."""
    out = []
    for j, n in enumerate(names):
        x = X[:, j]
        x = x[np.isfinite(x)]
        if len(np.unique(x)) < 2:
            continue
        for c in np.unique(np.round(np.quantile(x, qs), 4)):
            out += [(f"{n}>{c:g}", j, ">", c), (f"{n}<{c:g}", j, "<", c)]
    return out


def lit_mask(X, lit):
    _t, j, op, c = lit
    with np.errstate(invalid="ignore"):
        return (X[:, j] > c) if op == ">" else (X[:, j] < c)


def symbolic_rule(X, y, names, max_len=2):
    """Greedy conjunction of <= max_len threshold literals with the best F1 on (X, y): [(text, j, op, cut)]."""
    bank = literal_bank(X, names)
    masks = [lit_mask(X, l) for l in bank]
    rule, cur, best = [], np.ones(len(y), bool), -1.0
    for _ in range(max_len):
        cand = None
        for l, m in zip(bank, masks):
            f, _p, _r = f1_of(cur & m, y)
            if f > best + 1e-4 and (cand is None or f > cand[0]):
                cand = (f, l, m)
        if cand is None:
            break
        best, rule, cur = cand[0], rule + [cand[1]], cur & cand[2]
    return rule


def rule_mask(X, rule):
    m = np.ones(len(X), bool)
    for l in rule:
        m &= lit_mask(X, l)
    return m


# ---------------------------------------------------------------- scene quantities and windows (pure)
def concept_probs(models, F):
    """(n, len(CONCEPTS)) probabilities of the concept models on feature rows (nan rows -> nan)."""
    out = np.full((len(F), len(CONCEPTS)), np.nan)
    ok = ~np.isnan(F[:, 3])
    if ok.any():
        for k, c in enumerate(CONCEPTS):
            out[ok, k] = np.round(models[c].predict_proba(F[ok])[:, 1] * 20) / 20      # 0.05 steps: readable cuts
    return out


def _select(qs_list, which):
    """(T,) index into qs_list of the centre (box spans x = 0.5, tallest) or the largest agent, -1 if none."""
    if not qs_list:
        return None
    H = np.stack([np.nan_to_num(q["h"], nan=-1.0) for q in qs_list])
    ok = H > 0
    if which == "centre":
        cx = np.stack([q["cx"] for q in qs_list])
        half = np.stack([q["aspect"] * q["h"] / 2 for q in qs_list])
        with np.errstate(invalid="ignore"):
            ok &= np.nan_to_num(np.abs(cx - 0.5) < half, nan=False).astype(bool)
    H = np.where(ok, H, -1.0)
    idx = H.argmax(axis=0)
    idx[~ok.any(axis=0)] = -1
    return idx


def scene_scalars(T, agents, models=None, thr=None):
    """{name: (T,) float} of SCALARS for one video (nan: undefined); models None: no concept quantities (nan)."""
    feats, qs, scene = video_features(agents, T)
    s = {}
    for g in AGENT_GROUPS:
        s[f"n_{g}"] = np.sum([~np.isnan(qs[u]["h"]) for u, (gg, _F) in feats.items() if gg == g], axis=0) \
            if any(gg == g for gg, _F in feats.values()) else np.zeros(T)
    s["scene_loom"], s["scene_dcx"], s["scene_expx"] = scene
    tls = [r for r in agents.values() if r["group"] == "tl"]
    tq = [track_quantities(r["box"]) for r in tls]
    for name in ("tl_h", "tl_loom"):
        s[name] = np.zeros(T) if name == "tl_h" else np.full(T, np.nan)
    if tq:
        idx = _select(tq, "largest")
        for t in np.nonzero(idx >= 0)[0]:
            s["tl_h"][t] = tq[idx[t]]["h"][t]
            s["tl_loom"][t] = tq[idx[t]]["loom10"][t]
    probs = {}
    if models and feats:            # one prediction per video (per agent: thousands of tiny calls)
        us_all = list(feats)
        P = concept_probs(models, np.concatenate([feats[u][1] for u in us_all]))
        probs = {u: P[i * T:(i + 1) * T] for i, u in enumerate(us_all)}
    for g, sel, pre, keys in (("veh", "centre", "cveh", ("h", "loom10", "bottom")),
                              ("ped", "largest", "lped", ("h", "loom10", "off", "out10"))):
        us = [u for u, (gg, _F) in feats.items() if gg == g]
        names = {"loom10": "loom", "out10": "out"}
        for k in keys:
            s[f"{pre}_{names.get(k, k)}"] = np.full(T, np.nan)
        for c in CONCEPTS:
            s[f"{pre}_{c}"] = np.full(T, np.nan)
        if not us:
            continue
        idx = _select([qs[u] for u in us], sel)
        for t in np.nonzero(idx >= 0)[0]:
            u = us[idx[t]]
            for k in keys:
                s[f"{pre}_{names.get(k, k)}"][t] = qs[u][k][t]
            if probs:
                for ci, c in enumerate(CONCEPTS):
                    s[f"{pre}_{c}"][t] = probs[u][t, ci]
    for g in ("veh", "ped"):
        for ci, c in enumerate(CONCEPTS):
            if not probs:
                s[f"n_{g}_{c}"] = np.full(T, np.nan)
                continue
            us = [u for u, (gg, _F) in feats.items() if gg == g]
            s[f"n_{g}_{c}"] = np.sum([np.nan_to_num(probs[u][:, ci], nan=0.0) >= thr[c] for u in us], axis=0) \
                if us else np.zeros(T)
    for L in (10, 30):
        for q in DELTA_SRC:
            x = s[q]
            d = np.full(T, np.nan)
            if T > L:
                d[L:] = x[L:] - x[:-L]
            s[f"d{L // FPS}s:{q}"] = d
    return {k: np.asarray(s[k], dtype=float) for k in SCALARS}


def windowed(x, a, b, agg):
    """(T,) max / min of x over frames t - b + 1 .. t - a (nan ignored; nan if none)."""
    T = len(x)
    stack = np.full((b - a, T), np.nan)
    for i, lag in enumerate(range(a, b)):
        if lag < T:
            stack[i, lag:] = x[:T - lag]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(stack, axis=0) if agg == "max" else np.nanmin(stack, axis=0)


def atom_name(q, agg, op, cut, win):
    pre = "cn:" if q.split(":")[-1] in CONCEPT_Q else "cl:"
    return f"{pre}{q}.{agg}{op}{cut:g}" + ("" if win == "now" else f"@{win}")


def extra_atoms(scal, spec_atoms):
    """(T, len(spec_atoms)) bool atoms of one video: spec atom {"q", "agg", "op", "cut", "win"} true if q's max / min
    over the window satisfies op cut."""
    T = len(next(iter(scal.values())))
    cache, cols = {}, []
    wins = {n: (a, b) for n, a, b in WINDOWS}
    for at in spec_atoms:
        key = (at["q"], at["agg"], at["win"])
        if key not in cache:
            a, b = wins[at["win"]]
            cache[key] = windowed(scal[at["q"]], a, b, at["agg"])
        v = cache[key]
        with np.errstate(invalid="ignore"):
            cols.append((v > at["cut"]) if at["op"] == ">" else (v < at["cut"]))
    return np.stack(cols, axis=1) if cols else np.zeros((T, 0), bool)


def auc(y, s):
    """ROC AUC (ties half) of scores s (nan rows dropped), nan if a class is missing."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    _u, first, counts = np.unique(ss, return_index=True, return_counts=True)
    for f, c in zip(first, counts):
        ranks[order[f:f + c]] = f + (c + 1) / 2
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pick_atoms(table, top, per_q=2, qs=(0.25, 0.5, 0.75)):
    """Atoms from the rows {"q", "win", "agg", "auc", "pos": positive values}: by |auc - 0.5|, <= per_q per quantity
    (its changes d1s / d3s included),
    side by the AUC (> 0.5: op ">"), cuts at the positives' quantiles (the atom holds on 75 / 50 / 25 % of them)."""
    out, used, picked = [], defaultdict(int), []
    for r in sorted(table, key=lambda r: -abs(r["auc"] - 0.5)):
        if len(picked) >= top or r["auc"] != r["auc"]:
            continue
        base_q = r["q"].split(":")[-1]          # d1s:x, d3s:x and x share the quota of x
        if used[base_q] >= per_q:
            continue
        wgrp = "now" if r["win"] in ("now", "[0-5)") else r["win"]      # a second pick: another time, not a copy
        if any(p["q"].split(":")[-1] == base_q and ("now" if p["win"] in ("now", "[0-5)") else p["win"]) == wgrp
               for p in picked):
            continue
        pos = np.asarray(r["pos"], float)
        pos = pos[np.isfinite(pos)]
        if len(pos) < 10:
            continue
        op = ">" if r["auc"] > 0.5 else "<"
        cuts = np.quantile(pos, qs if op == ">" else qs[::-1])
        cuts = sorted({float(f"{c:.2g}") for c in cuts})
        hold = lambda c: float(((pos > c) if op == ">" else (pos < c)).mean())
        cuts = [c for c in cuts if 0.1 <= hold(c) <= 0.95]         # discrete values: a quartile may hold never
        if not cuts:
            continue
        used[base_q] += 1
        picked.append(r)
        for c in cuts:
            out.append({"q": r["q"], "agg": r["agg"], "op": op, "cut": c, "win": r["win"],
                        "name": atom_name(r["q"], r["agg"], op, c, r["win"]), "auc": r["auc"]})
    return out, picked


# ---------------------------------------------------------------- workers
_W = {}


def single_thread():
    """One OpenMP thread in a worker process (16 workers x all-core HGB predictions oversubscribe the CPU)."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(1)


def _winit(labels_json, head, neg_keep, models=None, thr=None, max_rows=None):
    _W.update(labels=labels_json, head=head, neg_keep=neg_keep, models=models, thr=thr, max_rows=max_rows,
              _limit=single_thread())


def concept_rows(args_):
    """Part A rows of one video: (features (n, F), truth (n, C), group per row); every 5th frame of every agent."""
    gpath, wpath = args_
    from src.exp_roadpp.prim_rules import parse_video
    vid = Path(gpath).name[:-len("_gt.json")]
    if not Path(wpath).exists():
        return np.zeros((0, len(FEATS))), np.zeros((0, len(CONCEPTS))), [], 0, 0
    data = json.loads(Path(gpath).read_text())["data"]
    T, agents, _ego = parse_video(data, _W["labels"])
    with gzip.open(wpath, "rt") as fh:
        world = json.load(fh)
    feats, _qs, _scene = video_features(agents, T)
    Fs, Ys, Gs = [], [], []
    n_agents = n_matched = 0
    for u, (g, F) in feats.items():
        n_agents += 1
        sid = str(u)[len(vid) + 1:] if str(u).startswith(vid + "-") else str(u)
        if not any(sid in fr["veh"] or sid in fr["ped"] for fr in world[:T:10]):
            continue
        n_matched += 1
        Y = world_concepts(world, sid, T)
        ts = np.arange(10, T, 5)
        ts = ts[~np.isnan(F[ts, 3]) & ~np.isnan(Y[ts, 0])]
        Fs.append(F[ts]); Ys.append(Y[ts]); Gs += [g] * len(ts)
    if not Fs:
        return np.zeros((0, len(FEATS))), np.zeros((0, len(CONCEPTS))), [], n_agents, n_matched
    return np.concatenate(Fs), np.concatenate(Ys), Gs, n_agents, n_matched


def lag_rows(gpath):
    """Part B rows of one video: per row (prim_rules rows) the windowed scalars (n, len(SCALARS) * len(WINDOWS) * 2),
    the onset key (or None); and the onset frames."""
    from src.exp_roadpp.prim_rules import head_onsets, parse_video, rows_of
    vid = Path(gpath).name[:-len("_gt.json")]
    data = json.loads(Path(gpath).read_text())["data"]
    T, agents, ego = parse_video(data, _W["labels"])
    onsets = head_onsets(ego, _W["head"], T)
    active = np.array([_W["head"] in ego[t] for t in range(T)])
    rng = np.random.default_rng(zlib.crc32(vid.encode()))
    t, o = rows_of(T, onsets, active, _W["neg_keep"], rng)
    scal = scene_scalars(T, agents, _W["models"], _W["thr"])
    cols = []
    for q in SCALARS:
        for _n, a, b in WINDOWS:
            for agg in ("max", "min"):
                cols.append(windowed(scal[q], a, b, agg)[t] if len(t) else np.zeros(0))
    V = np.stack(cols, axis=1) if len(t) else np.zeros((0, len(cols)))
    return vid, V.astype(np.float32), [(vid, int(x)) if x >= 0 else None for x in o]


# ---------------------------------------------------------------- main
def main():
    from concurrent.futures import ProcessPoolExecutor

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score

    from src.exp_roadpp import config, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--cl_head", type=str, default="AV-Brake")
    parser.add_argument("--cl_videos", type=int, default=400, help="train videos of part A (val / test: half)")
    parser.add_argument("--cl_lag_videos", type=int, default=0, help="train videos of part B (0: all)")
    parser.add_argument("--cl_workers", type=int, default=16)
    parser.add_argument("--cl_neg_keep", type=float, default=0.25)
    parser.add_argument("--cl_top", type=int, default=30, help="(quantity, window, agg) picked as atoms")
    parser.add_argument("--cl_max_rows", type=int, default=400000, help="part A train rows at most")
    parser.add_argument("--cl_threads", type=int, default=8,
                        help="OpenMP threads of the main process (two levels at once on all cores: oversubscribed)")
    args = utils_pipe.parse_args(parser)
    from threadpoolctl import threadpool_limits
    _limit = threadpool_limits(args.cl_threads)
    args = config.machine_setup(args)
    t0 = time.time()
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    gp = lambda v: str(dataset / "gt" / f"{v}_gt.json")
    wp = lambda v: str(dataset / "meta" / "world" / f"{v}.json.gz")
    vids = {s: [v for v in sorted(split[s]) if Path(gp(v)).exists()] for s in ("train", "val", "test")}
    nA = {"train": args.cl_videos, "val": args.cl_videos // 2, "test": args.cl_videos // 2}
    out = config.sync_dir(args, "concept_lag")
    md = [f"# Agent concepts from box changes, and their time relation to {args.cl_head} ({VERSION}, {args.exp})", ""]

    # ---- A: concepts
    A = {}
    with ProcessPoolExecutor(args.cl_workers, initializer=_winit, initargs=(labels_json, args.cl_head, 0.0)) as ex:
        for s in ("train", "val", "test"):
            Fs, Ys, Gs, na, nm = [], [], [], 0, 0
            for F, Y, G, a_, m_ in ex.map(concept_rows, [(gp(v), wp(v)) for v in vids[s][:nA[s]]], chunksize=4):
                Fs.append(F); Ys.append(Y); Gs += G; na += a_; nm += m_
            F, Y, G = np.concatenate(Fs), np.concatenate(Ys), np.array(Gs)
            if s == "train" and len(F) > args.cl_max_rows:
                k = np.random.default_rng(0).choice(len(F), args.cl_max_rows, replace=False)
                F, Y, G = F[k], Y[k], G[k]
            A[s] = (F, Y, G)
            print(f"[CL] A {s}: {len(F)} agent rows; {nm}/{na} tracks matched to the world; {time.time() - t0:.0f} s")
    models, thr, crep = {}, {}, []
    Ftr, Ytr, Gtr = A["train"]
    Fva, Yva, _Gva = A["val"]
    Fte, Yte, Gte = A["test"]
    for ci, c in enumerate(CONCEPTS):
        ok = ~np.isnan(Ytr[:, ci])
        m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Ftr[ok], Ytr[ok, ci] > 0.5)
        models[c] = m
        okv = ~np.isnan(Yva[:, ci])
        pv = m.predict_proba(Fva[okv])[:, 1]
        yv = Yva[okv, ci] > 0.5
        grid = np.linspace(0.05, 0.95, 19)
        thr[c] = float(grid[int(np.argmax([f1_of(pv >= g, yv)[0] for g in grid]))])
        for g in ("veh", "ped"):
            okt = ~np.isnan(Yte[:, ci]) & (Gte == g)
            if okt.sum() < 50:
                continue
            yt = Yte[okt, ci] > 0.5
            pt = m.predict_proba(Fte[okt])[:, 1]
            f1, p, r = f1_of(pt >= thr[c], yt)
            okr = ~np.isnan(Ytr[:, ci]) & (Gtr == g)
            sub = np.nonzero(okr)[0]
            sub = sub[np.random.default_rng(1).permutation(len(sub))[:60000]]
            rule = symbolic_rule(Ftr[sub], Ytr[sub, ci] > 0.5, FEATS) if yt.any() else []
            rf1, rp, rr = f1_of(rule_mask(Fte[okt], rule), yt) if rule else (0.0, 0.0, 0.0)
            pi_rows = np.random.default_rng(2).permutation(int(okt.sum()))[:3000]
            imp = permutation_importance(m, Fte[okt][pi_rows], yt[pi_rows], scoring="roc_auc", n_repeats=2,
                                         random_state=0) if yt[pi_rows].any() and (~yt[pi_rows]).any() else None
            top = [FEATS[j] for j in np.argsort(-imp.importances_mean)[:5]] if imp is not None else []
            crep.append({"concept": c, "group": g, "n": int(okt.sum()), "base": float(yt.mean()), "auc": auc(yt, pt),
                         "ap": float(average_precision_score(yt, pt)) if yt.any() else float("nan"),
                         "thr": thr[c], "f1": f1, "p": p, "r": r, "top": top,
                         "rule": " & ".join(l[0] for l in rule), "rule_f1": rf1, "rule_p": rp, "rule_r": rr})
            print(f"[CL] A {c} / {g}: AUC {crep[-1]['auc']:.3f}, rule F1 {rf1:.2f}; {time.time() - t0:.0f} s",
                  flush=True)
    with open(out / "concepts.pkl", "wb") as fh:
        pickle.dump({"models": models, "thr": thr, "feats": FEATS, "version": VERSION}, fh)
    t_a = time.time() - t0
    print(f"[CL] A done {t_a:.0f} s")
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    md += ["## A. Agent concepts from the box track (teacher: SUMO truth; inputs: boxes only)", "",
           f"Rows: every 5th frame of every agent track matched to the world (train {len(Ftr)}, val {len(Fva)}, test "
           f"{len(Fte)}). Gradient-boosted model on {len(FEATS)} box features (fit on train, F1 threshold on val, "
           f"scored on test) vs a symbolic rule of <= 2 threshold literals (greedy F1 on train).", "",
           "| concept | group | test rows | base rate | AUC | AP | P / R / F1 at val thr | top features | "
           "symbolic rule | rule P / R / F1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in crep:
        md.append(f"| {r['concept']} | {r['group']} | {r['n']} | {r['base']:.3f} | {f3(r['auc'])} | {f3(r['ap'])} | "
                  f"{r['p']:.2f} / {r['r']:.2f} / {r['f1']:.2f} | {', '.join(r['top'])} | `{r['rule']}` | "
                  f"{r['rule_p']:.2f} / {r['rule_r']:.2f} / {r['rule_f1']:.2f} |")
    md.append("")

    # ---- B: time relation of the scene quantities to the head
    t1 = time.time()
    lag_v = vids["train"][:args.cl_lag_videos or None]
    with ProcessPoolExecutor(args.cl_workers, initializer=_winit,
                             initargs=(labels_json, args.cl_head, args.cl_neg_keep, models, thr)) as ex:
        Vs, keys = [], []
        for _vid, V, k in ex.map(lag_rows, [gp(v) for v in lag_v], chunksize=4):
            Vs.append(V); keys += k
    V = np.concatenate(Vs)
    y = np.array([k is not None for k in keys])
    n_on = len({k for k in keys if k is not None})
    print(f"[CL] B: {len(V)} rows ({int(y.sum())} positive, {n_on} onsets) of {len(lag_v)} videos; "
          f"{time.time() - t1:.0f} s")
    table, j = [], 0
    for q in SCALARS:
        for wn, _a, _b in WINDOWS:
            for agg in ("max", "min"):
                x = V[:, j]
                if wn == "now" and agg == "min":        # one frame: min = max
                    j += 1
                    continue
                table.append({"q": q, "win": wn, "agg": agg, "auc": auc(y, x), "pos": x[y].tolist(),
                              "cover": float(np.isfinite(x[y]).mean()) if y.any() else 0.0})
                j += 1
    spec_atoms, picked = pick_atoms([r for r in table if r["cover"] >= 0.2], args.cl_top)
    spec = {"version": VERSION, "concepts": str(out / "concepts.pkl"), "atoms": spec_atoms, "head": args.cl_head}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    t_b = time.time() - t1
    # lag profile of the top quantities (max agg if it is the picked side, else min)
    best_q = []
    for r in picked:
        if r["q"] not in best_q:
            best_q.append(r["q"])
    prof = {(r["q"], r["win"], r["agg"]): r["auc"] for r in table}
    md += [f"## B. When do the scene quantities relate to {args.cl_head}? (train, {len(lag_v)} videos)", "",
           f"Rows as prim_rules (positive: an onset in the next 1-{5} frames; negative: none near), {int(y.sum())} "
           f"positive / {int((~y).sum())} negative ({n_on} onsets). Each quantity aggregated over a window before the "
           f"row (max / min over frames t - b + 1 .. t - a); AUC of positives vs negatives (0.5: no relation; < 0.5: "
           f"lower before the head). Concept quantities (cn:) use the part A models.", "",
           "Lag profile of the top quantities (AUC, max | min):", "",
           "| quantity | " + " | ".join(n for n, _a, _b in WINDOWS) + " |", "|---|" + "---|" * len(WINDOWS)]
    for q in best_q[:20]:
        md.append(f"| {q} | " + " | ".join((f"{prof[(q, n, 'max')]:.2f}" if n == "now" else f"{prof[(q, n, 'max')]:.2f} \\| {prof[(q, n, 'min')]:.2f}")
                                           for n, _a, _b in WINDOWS) + " |")
    md += ["", f"Picked (top {args.cl_top} by |AUC - 0.5|, <= 2 per quantity and its changes) -> {len(spec_atoms)} atoms "
               f"(cuts at the positives' quartiles):", "",
           "| quantity | window | agg | AUC | atoms |", "|---|---|---|---|---|"]
    for r in picked:
        names_ = [a["name"] for a in spec_atoms if (a["q"], a["win"], a["agg"]) == (r["q"], r["win"], r["agg"])]
        md.append(f"| {r['q']} | {r['win']} | {r['agg']} | {r['auc']:.3f} | {', '.join(f'`{n}`' for n in names_)} |")
    md += ["", f"Time: A {t_a:.0f} s, B {t_b:.0f} s. Spec for prim_rules --pr_extra: {out / 'spec.json'}"]
    (out / "concept_lag.md").write_text("\n".join(md) + "\n")
    with open(out / "concept_lag.json", "w") as fh:
        json.dump({"version": VERSION, "concepts": crep, "thr": thr,
                   "lag": [{k: v for k, v in r.items() if k != "pos"} for r in table],
                   "atoms": spec_atoms, "time_s": {"A": t_a, "B": t_b}}, fh, indent=1, default=str)
    print("\n".join(md))
    print(f"[CL] {out}/concept_lag.md / .json; spec {out}/spec.json")


if __name__ == "__main__":
    main()
