"""Which latent variable explains the weak cues before the brakes rule set A misses? (2026-12-05, the user: use causal
methods to see which cues are independent. Weak cues that co-occur because of one common cause become independent of
the head given that cause; finding it = the predicate to invent. Called from `prim_rules --pr_latent True`.)

On the train rows (positives of the onsets A misses, a sample of negatives):
  A  pool: atoms enriched before the missed onsets, near copies dropped (as the residual step); latent factors of
     the pool (factor analysis with varimax rotation on the standardized atoms): which cues group together;
  B  match: each factor's rank correlation with SUMO truth quantities of the ego (`truth_series`: distance and time to
     the stop line, in the junction, speed, lead gap / time to collision / closing, pedestrians on a crossing near,
     vehicles in the junction near, red / amber) - analysis only, tier C;
  C  conditional independence: the share of the cues' mutual information with the head that a variable Z explains,
     1 - sum_c I(c; y | Z) / sum_c I(c; y) (Z binned; minus the share of a shuffled Z: the estimator's bias), for
     every truth quantity and every factor; per cause group of
     the missed onsets as well; and the head from Z alone vs the cues vs both (gradient-boosted, AUC on held-out
     videos): does the latent carry what the cues carry?
"""
import gzip
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

TRUTH = ["to_junction", "junction_reach", "in_junction", "speed", "lead_gap", "lead_ttc", "lead_closing",
         "peds_crossing_near", "veh_in_junction_near", "red"]
NBINS = 8


# ---------------------------------------------------------------- truth (pure given the world frames)
def _to_junction(road, lane_len, lane_pos):
    if road.startswith(":C"):
        return float("nan"), 1.0
    if road.endswith("2C"):
        return lane_len - lane_pos, 0.0
    return float("nan"), 0.0


def truth_series(world):
    """(T, len(TRUTH)) float of the ego per world frame (nan: n/a)."""
    T = len(world)
    out = np.full((T, len(TRUTH)), np.nan)
    for t, fr in enumerate(world):
        e = fr["veh"].get("ego")
        if e is None:
            continue
        tj, inj = _to_junction(e["road"], e["lane_len"], e["lane_pos"])
        sp = e["speed"]
        lead = None
        for vid, v in fr["veh"].items():
            if vid != "ego" and v.get("lane") == e.get("lane") and 0 < v["lane_pos"] - e["lane_pos"] <= 80:
                if lead is None or v["lane_pos"] < lead["lane_pos"]:
                    lead = v
        gap = lead["lane_pos"] - e["lane_pos"] if lead else float("nan")
        closing = sp - lead["speed"] if lead else float("nan")
        ttc = (gap / closing if closing > 0.1 else 30.0) if lead else float("nan")
        d = lambda a: math.hypot(a["x"] - e["x"], a["y"] - e["y"])
        peds = sum(1 for p in fr["ped"].values() if p.get("road", "").startswith(":") and d(p) <= 50)
        vinj = sum(1 for vid, v in fr["veh"].items() if vid != "ego" and v["road"].startswith(":") and d(v) <= 40)
        tl = fr.get("tl")
        red = float(bool(tl and tl.get("state", "")[:1] in ("r", "R", "y", "Y")))
        out[t] = [tj, tj / max(sp, 0.5) if tj == tj else np.nan, inj, sp, gap, ttc, closing, peds, vinj, red]
    return out


def truth_rows(args_):
    """Worker: (vid, world path, frames) -> (len(frames), len(TRUTH)) truth rows (nan if no world file)."""
    vid, wpath, ts = args_
    ts = np.asarray(ts, dtype=np.int64)
    if not Path(wpath).exists():
        return vid, np.full((len(ts), len(TRUTH)), np.nan)
    with gzip.open(wpath, "rt") as fh:
        world = json.load(fh)
    S = truth_series(world)
    out = np.full((len(ts), len(TRUTH)), np.nan)
    ok = ts < len(S)
    out[ok] = S[ts[ok]]
    return vid, out


# ---------------------------------------------------------------- information (pure)
def entropy(counts):
    p = counts[counts > 0] / max(counts.sum(), 1)
    return float(-(p * np.log(p)).sum())


def mutual_info(a, b):
    """I(a; b) of two small-int arrays (nats)."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    ka, kb = a.max() + 1, b.max() + 1
    joint = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    return entropy(joint.sum(1)) + entropy(joint.sum(0)) - entropy(joint.ravel())


def cond_mutual_info(a, b, z):
    """I(a; b | z) = sum_z p(z) I(a; b | z)."""
    z = np.asarray(z, np.int64)
    out = 0.0
    for v in np.unique(z):
        m = z == v
        if m.sum() > 1:
            out += m.mean() * mutual_info(a[m], b[m])
    return out


def bin_of(x, nbins=NBINS):
    """Quantile bins 0..nbins-1 of a float array; nan -> its own bin nbins."""
    x = np.asarray(x, float)
    out = np.full(len(x), nbins, dtype=np.int64)
    ok = np.isfinite(x)
    if ok.sum() > nbins:
        edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, nbins + 1)[1:-1]))
        out[ok] = np.searchsorted(edges, x[ok], side="right")
    elif ok.any():
        out[ok] = 0
    return out


def explained_share(C, y, z):
    """1 - sum_c I(c; y | z) / sum_c I(c; y) over the columns of C (bool), y (bool), z (int bins)."""
    yi = y.astype(np.int64)
    mi = sum(mutual_info(C[:, j].astype(np.int64), yi) for j in range(C.shape[1]))
    cmi = sum(cond_mutual_info(C[:, j].astype(np.int64), yi, z) for j in range(C.shape[1]))
    return 1.0 - cmi / max(mi, 1e-12), mi, cmi


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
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


def factor_groups(C, k, seed=0):
    """Varimax factor analysis of the standardized bool columns: (loadings (cols, k), scores (rows, k))."""
    from sklearn.decomposition import FactorAnalysis
    Z = C.astype(float)
    sd = Z.std(0)
    Z = (Z - Z.mean(0)) / np.where(sd > 0, sd, 1.0)
    fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=seed).fit(Z)
    L = fa.components_.T
    S = fa.transform(Z)
    sign = np.sign(L.sum(0) + 1e-12)            # orient each factor so its loadings are mostly positive
    return L * sign, S * sign


# ---------------------------------------------------------------- the analysis (called from prim_rules)
def analyse(X, names, pos_rows, neg_rows, row_keys, onset_cause, world_dir, workers, k=6, pool_size=40,
            min_load=0.3, seed=0):
    """X: (rows, atoms) bool train atoms; pos_rows / neg_rows: row indices (positives of the missed onsets /
    negatives); row_keys: (vid, frame) per row; onset_cause: cause per positive row. Returns (markdown, json)."""
    from concurrent.futures import ProcessPoolExecutor

    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    neg_rows = rng.choice(neg_rows, min(len(neg_rows), 25000), replace=False) if len(neg_rows) else neg_rows
    rows = np.r_[pos_rows, neg_rows]
    y = np.r_[np.ones(len(pos_rows), bool), np.zeros(len(neg_rows), bool)]
    cz = list(onset_cause) + ["negative"] * len(neg_rows)
    Xr = X[rows]
    # A. the pool and its factors
    ps, ns = Xr[y].mean(0), Xr[~y].mean(0)
    score = np.where((ps >= 0.15) & (ps > ns), ps * np.log((ps + 1e-3) / (ns + 1e-3)), -np.inf)
    pool = []
    for j in np.argsort(-score):
        if not np.isfinite(score[j]) or len(pool) >= pool_size:
            break
        cj = Xr[:, j]
        if pool:
            P_ = Xr[:, pool]
            inter = (P_ & cj[:, None]).sum(0)
            union = (P_ | cj[:, None]).sum(0)
            if (inter >= 0.8 * np.maximum(union, 1)).any():
                continue
        pool.append(int(j))
    C = Xr[:, pool]
    keep = C.std(0) > 0
    pool = [p for p, kp in zip(pool, keep) if kp]
    C = C[:, keep]
    k = min(k, max(1, C.shape[1] - 1))
    L, S = factor_groups(C, k, seed)
    # B. truth per row
    by_vid = defaultdict(list)
    for i, r in enumerate(rows):
        vid, t = row_keys[r]
        by_vid[vid].append((i, t))
    Tr = np.full((len(rows), len(TRUTH)), np.nan)
    jobs = [(vid, str(Path(world_dir) / f"{vid}.json.gz"), [t for _i, t in lst]) for vid, lst in by_vid.items()]
    with ProcessPoolExecutor(workers) as ex:
        for vid, out in ex.map(truth_rows, jobs, chunksize=8):
            idx = [i for i, _t in by_vid[vid]]
            Tr[idx] = out
    has_truth = float(np.isfinite(Tr[:, TRUTH.index("speed")]).mean())
    corr = np.array([[spearman(S[:, f], Tr[:, q]) for q in range(len(TRUTH))] for f in range(k)])
    # C. conditional independence: explained share of the cues' information on the head
    groups = {"all missed onsets": np.ones(len(rows), bool)}
    for name, pat in (("approach", "approach"), ("pedestrian ahead", "pedestrian ahead"), ("red / amber", "red")):
        sel = np.array([c == "negative" or c.startswith(pat) for c in cz])
        if (sel & y).sum() >= 30:
            groups[name] = sel
    zs = {f"truth:{q}": bin_of(Tr[:, i]) for i, q in enumerate(TRUTH)}
    zs.update({f"factor {f + 1}": bin_of(S[:, f]) for f in range(k)})
    ci = {}
    for gname, sel in groups.items():       # minus the share of a shuffled Z (the plug-in bias of many bins)
        ci[gname] = {}
        for zn, z in zs.items():
            zz = z[sel]
            base = np.mean([explained_share(C[sel], y[sel], rng.permutation(zz))[0] for _ in range(2)])
            ci[gname][zn] = explained_share(C[sel], y[sel], zz)[0] - base
    # head from Z alone / cues / both, held-out videos (crc32 parity)
    fold = np.array([zlib.crc32(row_keys[r][0].encode()) % 2 for r in rows])
    tr, te = fold == 0, fold == 1

    def fit_auc(F):
        if tr.sum() < 50 or te.sum() < 50 or y[tr].all() or not y[tr].any():
            return float("nan")
        m = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(F[tr], y[tr])
        return auc(y[te], m.predict_proba(F[te])[:, 1])
    Tfull = np.nan_to_num(Tr, nan=-1.0)
    aucs = {"cues (pool)": fit_auc(C.astype(float)), "truth (all quantities)": fit_auc(Tfull),
            "cues + truth": fit_auc(np.c_[C.astype(float), Tfull]), "factors": fit_auc(S)}
    for q in ("junction_reach", "to_junction", "lead_ttc", "peds_crossing_near"):
        aucs[f"truth:{q} alone"] = fit_auc(Tfull[:, [TRUTH.index(q)]])
    # report
    md = ["## Latent variables behind the weak cues of the missed onsets (causal check)", "",
          f"Train rows: {len(pos_rows)} positive rows of the onsets rule set A misses, {len(neg_rows)} negatives; "
          f"world truth found for {has_truth:.0%}. Pool: {len(pool)} enriched atoms (no near copies). "
          f"Factor analysis (varimax, {k} factors) on the standardized pool atoms.", "",
          "### A/B. Factors: their cues and the truth they match (Spearman of the factor score)", "",
          "| factor | cues (loading >= %.1f) | " % min_load + " | ".join(TRUTH) + " |",
          "|---|---|" + "---|" * len(TRUTH)]
    for f in range(k):
        cues = [f"{names[pool[j]]} ({L[j, f]:.2f})" for j in np.argsort(-L[:, f]) if L[j, f] >= min_load][:8]
        md.append(f"| {f + 1} | {'; '.join(cues) or '-'} | " + " | ".join(
            "-" if c != c else f"{c:+.2f}" for c in corr[f]) + " |")
    md += ["", "### C. Share of the cues' information on the head explained by Z: 1 - sum I(c; y | Z) / sum I(c; y)",
           "", "(minus the same for a shuffled Z: the bias of the binned estimate. 1: the cues are independent of the "
               "head given Z - Z is their common cause; 0: Z explains no more than chance). Truth Z is external "
               "(the causal test); a factor is a function of the cues themselves: its share only says how much of "
               "their information on the head it summarizes", "",
           "| Z | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    order = sorted(zs, key=lambda zn: -ci["all missed onsets"][zn])
    for zn in order:
        md.append(f"| {zn} | " + " | ".join(f"{ci[g][zn]:.2f}" for g in groups) + " |")
    md += ["", "Head (missed onsets vs negatives) from ..., gradient-boosted, AUC on held-out videos:", "",
           "| input | AUC |", "|---|---|"] + [f"| {a} | {v:.3f} |" for a, v in aucs.items()] + [""]
    js = {"pool": [names[p] for p in pool], "loadings": L.tolist(), "corr": corr.tolist(), "truth": TRUTH,
          "ci": ci, "auc": aucs, "rows": [int(len(pos_rows)), int(len(neg_rows))], "has_truth": has_truth}
    return md, js
