"""What does a junction approach look like in the boxes, 100 m, 60 m, 50 m, ... 10 m before the stop line? (2026-12-05,
the user: we need to perceive what 60 m / 50 m / 40 m / 30 m / 20 m before the traffic light look like, even when the
light is not visible: which process an event goes through before it happens.)

Why: after bp_onset the junction approach is ~55-60 % of the unexplained AV-Brake onsets (L0s, L1); box_invent could
not learn "to the junction < 60 m" or "reach the junction within 4 / 6 s" from its hand-built box quantities (they
reduce to "a traffic light is visible"). Missing information in the boxes, or a quantity the grammar lacks?

Per ego frame on an incoming edge (SUMO truth, tier C teacher, analysis only) of the val / test videos:
  truth   m to the stop line (`world_preds._to_junction`), time to reach it (m / max(speed, 0.5)), speed, acceleration,
          the signal state, AV-Brake onsets;
  boxes   every ego quantity of `box_invent.VideoBoxes.quantities(None, t)` (tier A: the boxes only): the traffic
          light (count, height, looming, drift), the scene's looming, per class group counts / the corridor agent,
          the ego's lead, gestalt groups; plus the traffic light's time to contact tau = 2 / looming (looming =
          d ln area / dt, so tau = h / (dh / dt): the time to reach it, observable without distance or speed).
Report:
  1. profile per distance bin (BINS_M): share of frames with a traffic light box, its median height and tau, the
     other cues; the truth (speed, red share, brake onsets per minute);
  2. the process: per approach episode (one pass over an incoming edge), the distance at which the light's box
     first appears, at which the deceleration begins (acc < DECEL), and of each brake onset;
  3. separability: gradient-boosted classifiers on the box quantities, fit on val, scored on test: AUC of "< c m"
     (c in CUTS_M) and "reach < s seconds" (REACH_S), each from the frame alone and with the history (the quantities
     minus their values 1 / 2 / 3 s before, LAGS: the process up to t), all frames and the frames without a light box;
     a distance bin classifier (confusion matrix) and the top quantities (permutation) of the history models;
  4. alignment check: rank correlation of the light's box height and the distance at frame offsets (max at 0 if the
     box frames are the world frames, as `world_preds` assumes).

    ./run_roadpp_docker.sh --gpu none --approach_profile -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_approach_profile/approach_profile.md / .json / .png.
"""
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

FPS = 10
BINS_M = [0, 10, 20, 30, 40, 50, 60, 80, 100, 150]
CUTS_M = [10, 20, 30, 40, 50, 60, 80]
REACH_S = [2, 4, 6, 8]
LAGS = (10, 20, 30)                 # frames: the history features are q(t) - q(t - lag)
DECEL = -0.5                        # m/s^2: the deceleration begins
TAU_MIN_LOOM = 0.02                 # 1/s: below this looming the light's tau is undefined (not approaching)
MAX_TAU = 30.0
PROFILE = [                         # (row label, quantity or derived key, statistic)
    ("light box visible (share)", "tl_visible", "mean"),
    ("lights in view (mean)", "ego_tl_count", "mean"),
    ("light box height (median, image h)", "ego_tl_h", "median"),
    ("light tau = 2 / looming (median, s)", "tl_tau", "median"),
    ("light vertical drift (median, img/s)", "ego_tl_vy", "median"),
    ("scene looming (median, 1/s)", "ego_scene_loom", "median"),
    ("vehicles in view (mean)", "veh_count", "mean"),
    ("vehicles in the corridor (mean)", "veh_corr_count", "mean"),
    ("corridor vehicle height (median)", "veh_corr_h", "median"),
    ("pedestrians in view (mean)", "ped_count", "mean"),
    ("pedestrians in the corridor (mean)", "ped_corr_count", "mean"),
    ("max pedestrian move to the centre (median)", "ped_max_toward", "median"),
    ("lead: image distance from the bottom (median)", "lead_dist", "median"),
    ("lead queue length (mean)", "lead_queue", "mean"),
    ("vehicle groups (mean)", "gst_n_groups", "mean"),
    ("vehicles moving the majority way (median share)", "gst_flow_frac", "median"),
]
TRUTH = [("speed (median, m/s)", "speed", "median"), ("acceleration (median, m/s^2)", "acc", "median"),
         ("red / amber (share)", "red", "mean"), ("time to the stop line (median, s)", "reach", "median")]


# ---------------------------------------------------------------- pure helpers (numpy)
def bin_of(x, edges=BINS_M):
    """Index of the bin [edges[i], edges[i+1]) holding x, or -1 (nan / outside)."""
    if x != x or x < edges[0] or x >= edges[-1]:
        return -1
    return int(np.searchsorted(edges, x, side="right") - 1)


def bin_names(edges=BINS_M):
    return [f"{a}-{b}" for a, b in zip(edges, edges[1:])]


def tl_tau(loom):
    """Time to contact of the light from its looming (d ln area / dt): 2 / loom, nan if not approaching."""
    if loom != loom or loom < TAU_MIN_LOOM:
        return float("nan")
    return min(2.0 / loom, MAX_TAU)


def episodes(tj):
    """Approach episodes of one video: maximal runs of frames with a finite distance to the stop line that keeps
    falling (a jump up of > 5 m starts a new one: a new incoming edge). tj: (T,) float, nan off incoming edges.
    Returns [(start, end)] (end exclusive)."""
    out, start = [], None
    for t in range(len(tj)):
        ok = tj[t] == tj[t]
        if ok and start is not None and tj[t] > tj[t - 1] + 5.0:
            out.append((start, t))
            start = t
        elif ok and start is None:
            start = t
        elif not ok and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, len(tj)))
    return out


def first_where(mask, lo, hi):
    """First frame in [lo, hi) where mask holds, or None."""
    idx = np.nonzero(mask[lo:hi])[0]
    return lo + int(idx[0]) if len(idx) else None


def quantiles(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = np.asarray([x for x in xs if x == x], dtype=float)
    return [float(np.quantile(xs, q)) for q in qs] if len(xs) else [float("nan")] * len(qs)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (a == a) & (b == b)
    if ok.sum() < 10:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(y, s):
    """ROC AUC (ties half), nan if one class is missing."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def history(Q, lag_rows):
    """(n, 1 + len(LAGS), q) -> (n, q * (1 + len(LAGS))): the quantities at t, then q(t) - q(t - lag) per lag."""
    cur = Q[:, 0]
    return np.concatenate([cur] + [cur - Q[:, 1 + k] for k in range(lag_rows)], axis=1)


# ---------------------------------------------------------------- world truth of one video
def world_series(world):
    """Per world frame: m to the stop line (nan off incoming edges), speed, acceleration, red / amber."""
    from src.exp_roadpp.world_preds import _to_junction
    T = len(world)
    tj, sp, acc, red = (np.full(T, np.nan) for _ in range(4))
    for t, fr in enumerate(world):
        e = fr["veh"].get("ego")
        if e is None:
            continue
        tj[t] = _to_junction(e["road"], e["lane_len"], e["lane_pos"])[0]
        sp[t], acc[t] = e["speed"], e.get("acc", np.nan)
        tl = fr.get("tl")
        red[t] = float(bool(tl and tl.get("state", "")[:1] in ("r", "R", "y", "Y")))
    return tj, sp, acc, red


# ---------------------------------------------------------------- main
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from tqdm import tqdm

    from src.exp_roadpp import box_invent, config, ego_flow, utils_pipe
    from src.exp_roadpp.synth.sumo.run import ego_brake_onsets
    parser = utils_pipe.get_parser()
    parser.add_argument("--ap_videos", type=int, default=400, help="val and test videos at most, each")
    parser.add_argument("--ap_stride", type=int, default=2, help="every k-th frame (LAGS must be multiples of it)")
    parser.add_argument("--ap_perm_rows", type=int, default=4000, help="test rows of the permutation importance")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    dataset = Path(args.dataset_path)
    atoms_dir = args.output_dir / "step_dataset_output" / "atoms"
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    flow_dir = args.output_dir.parent / "ego_flow_cache" / ego_flow.VERSION
    QN = box_invent.QUANTITIES
    qi = {q: i for i, q in enumerate(QN)}
    names = bin_names()
    rows = {"split": [], "vid": [], "t": [], "tj": [], "reach": [], "speed": [], "acc": [], "red": [], "Q": []}
    proc = defaultdict(list)                  # process: distances of first light box, decel start, brake onsets
    onset_bins = np.zeros(len(names))
    align = defaultdict(lambda: ([], []))     # offset -> (log tl_h, log tj)
    offsets = (-10, -4, 0, 4, 10)
    n_flow = 0
    for split, fname in (("val", "val_boxes.pt"), ("test", "test_boxes.pt")):
        boxes = torch.load(atoms_dir / fname, map_location="cpu")
        vids = sorted(boxes)[:args.ap_videos]
        for vid in tqdm(vids, desc=f"Videos ({split})"):
            wpath = dataset / "meta" / "world" / f"{vid}.json.gz"
            gpath = dataset / "gt" / f"{vid}_gt.json"
            if not wpath.exists():
                continue
            with gzip.open(wpath, "rt") as fh:
                world = json.load(fh)
            tj, sp, acc, red = world_series(world)
            flow = None
            fc = ego_flow.load_cache(str(flow_dir), vid) if flow_dir.exists() else None
            if fc is not None and len(fc["frames"]):
                ser = ego_flow.denoised_series({int(f): tuple(r) for f, r in zip(fc["frames"], fc["raw"])})
                flow = {s: (ser[s][0], ser[s][2]) for s in ("yaw", "speed")}
                n_flow += 1
            vb = box_invent.VideoBoxes(boxes[vid], flow)
            cache = {}

            def q_at(t):
                if t < 0:
                    return np.full(len(QN), np.nan)
                if t not in cache:
                    cache[t] = np.asarray(vb.quantities(None, t), dtype=float)
                return cache[t]
            T = len(world)
            sel = [t for t in range(0, T, args.ap_stride) if bin_of(tj[t]) >= 0]
            for t in sel:
                q = np.stack([q_at(t)] + [q_at(t - L) for L in LAGS])
                rows["split"].append(split); rows["vid"].append(vid); rows["t"].append(t)
                rows["tj"].append(tj[t]); rows["reach"].append(tj[t] / max(sp[t], 0.5))
                rows["speed"].append(sp[t]); rows["acc"].append(acc[t]); rows["red"].append(red[t])
                rows["Q"].append(q)
                h = q[0, qi["ego_tl_h"]]
                for o in offsets:
                    if 0 <= t + o < T and h == h and tj[t + o] == tj[t + o] and tj[t + o] > 0.5:
                        align[o][0].append(math.log(h)); align[o][1].append(math.log(tj[t + o]))
            # the process per approach episode (every frame, not strided)
            onsets = []
            if gpath.exists():
                data = json.loads(gpath.read_text())["data"]
                onsets = [o - 1 for o in ego_brake_onsets(data, labels_json) if 0 <= o - 1 < T]
            for o in onsets:
                b = bin_of(tj[o])
                if b >= 0:
                    onset_bins[b] += 1
            tl_seen = np.array([len([u for u in vb.at.get(t, []) if vb.is_tl[u]]) > 0 for t in range(T)])
            decel = np.nan_to_num(acc, nan=0.0) < DECEL
            for lo, hi in episodes(tj):
                if np.nanmax(tj[lo:hi]) < 60 or np.nanmin(tj[lo:hi]) > 10:      # a full approach only
                    continue
                f = first_where(tl_seen, lo, hi)
                proc["first light box (m)"].append(tj[f] if f is not None else np.nan)
                proc["light box never seen"].append(float(f is None))
                f = first_where(decel & (tj < 100), lo, hi)
                proc["deceleration begins (m)"].append(tj[f] if f is not None else np.nan)
                proc["speed at 100-60 m (m/s)"].append(np.nanmedian(np.where((tj[lo:hi] >= 60), sp[lo:hi], np.nan))
                                                       if (tj[lo:hi] >= 60).any() else np.nan)
                for o in onsets:
                    if lo <= o < hi:
                        proc["brake onset (m)"].append(tj[o])
        del boxes
    split = np.array(rows["split"])
    tj = np.array(rows["tj"]); reach = np.array(rows["reach"])
    Q3 = np.stack(rows["Q"])                                   # (n, 1 + lags, q)
    Q = Q3[:, 0]
    bins = np.array([bin_of(x) for x in tj])
    n_rows = len(tj)
    print(f"[Approach] {n_rows} frames on incoming edges (val {int((split == 'val').sum())}, test "
          f"{int((split == 'test').sum())}); ego flow for {n_flow} videos")

    derived = {"tl_visible": (Q[:, qi["ego_tl_count"]] > 0).astype(float),
               "tl_tau": np.array([tl_tau(x) for x in Q[:, qi["ego_tl_loom"]]]),
               "speed": np.array(rows["speed"]), "acc": np.array(rows["acc"]), "red": np.array(rows["red"]),
               "reach": reach}
    col = lambda k: derived[k] if k in derived else Q[:, qi[k]]

    def stat(x, how):
        x = x[x == x]
        if not len(x):
            return float("nan")
        return float(np.mean(x) if how == "mean" else np.median(x))
    prof = {}
    for label, key, how in PROFILE + TRUTH:
        x = col(key)
        prof[label] = [stat(x[bins == b], how) for b in range(len(names))]
    frames_per_bin = [int((bins == b).sum()) for b in range(len(names))]
    minutes = np.array(frames_per_bin) * args.ap_stride / FPS / 60
    prof["brake onsets per minute"] = [float(onset_bins[b] / minutes[b]) if minutes[b] > 0 else float("nan")
                                       for b in range(len(names))]

    # separability: fit on val, score on test
    keep_cols = [j for j in range(Q.shape[1]) if np.isfinite(Q[split == "val", j]).any()]
    X_now = Q[:, keep_cols]
    X_hist = history(Q3[:, :, keep_cols], len(LAGS))
    hist_names = ([QN[j] for j in keep_cols] + [f"d{L // FPS}s:{QN[j]}" for L in LAGS for j in keep_cols])
    va, te = split == "val", split == "test"
    no_tl = Q[:, qi["ego_tl_count"]] <= 0

    def fit(X, y):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
        m.fit(X[va], y[va])
        return m
    sep, models = [], {}
    tasks = [(f"< {c} m", tj < c) for c in CUTS_M] + [(f"reach < {s} s", reach < s) for s in REACH_S]
    for name, y in tasks:
        res = {"task": name, "share": float(y[te].mean())}
        for arm, X in (("now", X_now), ("history", X_hist)):
            if len(np.unique(y[va])) < 2:
                continue
            m = fit(X, y)
            p = m.predict_proba(X[te])[:, 1]
            res[arm] = auc(y[te], p)
            res[f"{arm}_no_light"] = auc(y[te][no_tl[te]], p[no_tl[te]])
            models[(name, arm)] = m
        sep.append(res)
        print(f"[Approach] {name}: AUC now {res.get('now', float('nan')):.3f} history "
              f"{res.get('history', float('nan')):.3f} (no light box: {res.get('now_no_light', float('nan')):.3f} / "
              f"{res.get('history_no_light', float('nan')):.3f})")
    # distance bins (multiclass), history features
    mb = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X_hist[va], bins[va])
    pred = mb.predict(X_hist[te])
    conf = np.zeros((len(names), len(names)), int)
    for a, b in zip(bins[te], pred):
        conf[a, b] += 1
    # top quantities of two history models (permutation on test rows)
    rng = np.random.default_rng(0)
    tops = {}
    for name in ("< 60 m", "reach < 4 s", "< 30 m"):
        m = models.get((name, "history"))
        if m is None:
            continue
        y = dict(tasks)[name]
        idx = np.nonzero(te)[0]
        idx = rng.choice(idx, min(len(idx), args.ap_perm_rows), replace=False)
        pi = permutation_importance(m, X_hist[idx], y[idx], scoring="roc_auc", n_repeats=3, random_state=0)
        order = np.argsort(-pi.importances_mean)[:10]
        tops[name] = [(hist_names[j], float(pi.importances_mean[j])) for j in order]
    align_r = {o: spearman(*align[o]) for o in offsets}

    # report
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    f2 = lambda x: "-" if x is None or x != x else f"{x:.2f}"
    md = [f"# Junction approach profile from the boxes ({args.exp})", "",
          f"{n_rows} ego frames on incoming edges (every {args.ap_stride}nd frame; val {int(va.sum())} / test "
          f"{int(te.sum())}); bins = m before the stop line (SUMO truth). Box quantities: `box_invent` ego row "
          f"(tier A). Ego flow cache: {n_flow} videos.", "",
          "## 1. Profile per distance bin", "", "| quantity | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names), "| frames | " + " | ".join(str(n) for n in frames_per_bin) + " |"]
    md += [f"| {k} | " + " | ".join(f3(x) for x in v) + " |" for k, v in prof.items()]
    md += ["", "## 2. The process per approach episode (full approaches: from >= 60 m to < 10 m)", "",
           "| event | episodes / onsets | p10 | p25 | median | p75 | p90 |", "|---|---|---|---|---|---|---|"]
    for k, v in proc.items():
        if k == "light box never seen":
            md.append(f"| {k} (share) | {len(v)} | {f3(np.mean(v) if v else float('nan'))} | | | | |")
        else:
            md.append(f"| {k} | {int(np.sum(np.isfinite(v)))} | " + " | ".join(f2(x) for x in quantiles(v)) + " |")
    md += ["", "## 3. Separability from the boxes (fit on val, test AUC)", "",
           "now = the frame's quantities; history = + their change over the last 1 / 2 / 3 s. no light = test frames "
           "without a traffic light box.", "",
           "| task | positive share | now | history | now, no light | history, no light |", "|---|---|---|---|---|---|"]
    md += [f"| {r['task']} | {r['share']:.2f} | {f3(r.get('now'))} | {f3(r.get('history'))} | "
           f"{f3(r.get('now_no_light'))} | {f3(r.get('history_no_light'))} |" for r in sep]
    md += ["", "Distance bin from the boxes (history features), test: rows = true bin, columns = predicted; "
           f"exact {np.trace(conf) / max(conf.sum(), 1):.2f}, within one bin "
           f"{sum(conf[i, j] for i in range(len(names)) for j in range(len(names)) if abs(i - j) <= 1) / max(conf.sum(), 1):.2f}",
           "", "| true \\ pred | " + " | ".join(names) + " | recall |", "|---|" + "---|" * (len(names) + 1)]
    for i in range(len(names)):
        md.append(f"| {names[i]} | " + " | ".join(str(conf[i, j]) for j in range(len(names)))
                  + f" | {f2(conf[i, i] / conf[i].sum() if conf[i].sum() else float('nan'))} |")
    for name, lst in tops.items():
        md += ["", f"Top quantities, history model \"{name}\" (permutation AUC drop, test):", ""]
        md += [f"- {n}: {v:.3f}" for n, v in lst]
    md += ["", "## 4. Alignment check", "",
           "Rank correlation of log light box height with log m to the stop line at frame offset o (box frame t vs "
           "world frame t + o); strongest (most negative) at 0 if the frames align: "
           + ", ".join(f"{o:+d}: {f3(r)}" for o, r in align_r.items())]
    out = config.sync_dir(args, "approach_profile")
    (out / "approach_profile.md").write_text("\n".join(md) + "\n")
    with open(out / "approach_profile.json", "w") as fh:
        json.dump({"bins": names, "frames": frames_per_bin, "profile": prof, "process": {k: quantiles(v) for k, v in
                   proc.items()}, "separability": sep, "confusion": conf.tolist(), "tops": tops,
                   "alignment": {str(k): v for k, v in align_r.items()}}, fh, indent=1)
    # charts: the light per bin; other cues per bin; AUC per cut
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    xs = np.arange(len(names))
    ax[0].bar(xs, prof["light box visible (share)"], color="#9ecae1", label="light box visible (share)")
    a2 = ax[0].twinx()
    a2.plot(xs, prof["light box height (median, image h)"], "o-", color="#08519c", label="height")
    a2.plot(xs, np.array(prof["light tau = 2 / looming (median, s)"]) / 100, "s--", color="#e6550d",
            label="tau / 100 s")
    ax[0].set_xticks(xs, names, rotation=45); ax[0].set_title("traffic light by distance (m)")
    ax[0].legend(loc="upper right", fontsize=8); a2.legend(loc="upper center", fontsize=8)
    for k in ("vehicles in the corridor (mean)", "pedestrians in view (mean)", "scene looming (median, 1/s)",
              "speed (median, m/s)", "brake onsets per minute"):
        v = np.array(prof[k], float)
        ax[1].plot(xs, v / (np.nanmax(np.abs(v)) or 1), "o-", label=k)
    ax[1].set_xticks(xs, names, rotation=45); ax[1].set_title("other cues (each / its max)")
    ax[1].legend(fontsize=7)
    lab = [r["task"] for r in sep]
    for arm, st in (("now", "o-"), ("history", "s-"), ("now_no_light", "o--"), ("history_no_light", "s--")):
        ax[2].plot(range(len(sep)), [r.get(arm, np.nan) for r in sep], st, label=arm)
    ax[2].set_xticks(range(len(sep)), lab, rotation=45); ax[2].set_ylim(0.5, 1.0)
    ax[2].set_title("AUC from the boxes (test)"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "approach_profile.png", dpi=110)
    print("\n".join(md))
    print(f"[Approach] {out}/approach_profile.md / .json / .png")


if __name__ == "__main__":
    main()
