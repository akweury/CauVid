"""Which ego brakes are random? A predictability ceiling per brake cause from the SUMO truth (2026-12-04, the user: the
model should also find what is pure chance and needs no explanation). Tier C: the simulator's state is used for
this analysis only, never as a model input.

A brake class is random relative to the world state if even the full state cannot predict it: its onset rate does
not rise above the background in any state. A class the full state predicts but the observable atoms do not is a
missing predicate, not chance. Per frame t of every video (the ego present), from the world state at t only:
  ego: speed, speed change over the last 1 s, m to the stop line, in / after the junction, lane index;
  signal: none / red / amber / green, its distance, frames since its state changed;
  lead (own lane): free gap, speed difference, acceleration;
  pedestrians: on a crossing / walking area ahead within 50 m (count, nearest along / lateral), s since the nearest
  such pedestrian stepped on it;
  injected-rule triggers seen by the ego (fired or not, `meta/firings`): s since the last R1 / R3 trigger.
Label: an ego AV-Brake onset in [t + LEAD_MIN, t + LEAD_MAX] frames (0.5-1.5 s ahead: the brake itself is not yet in
the state); negatives: no onset in [t - 10, t + 20]. A gradient-boosted classifier is fit on the train + val videos
and scored on the test videos (the stratified split). Per brake cause (`brake_causes.classify`, the onset's
category): AUC of its onsets (mean score over their positive frames) against the negative frames, a bootstrap CI over
onsets, the verdict (predictable: CI low > 0.65; random: CI covers 0.55; weak otherwise), the top features by
permutation (AUC drop on that cause), and the onset rate per minute of driving in the matching state (the background
rate lambda of a random class).

    ./run_roadpp_docker.sh --gpu none --brake_random -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_brake_random/brake_random.md / .json.
"""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LEAD_MIN, LEAD_MAX = 5, 15          # frames ahead of t the onset must lie in (positives)
NEG_BEFORE, NEG_AFTER = 10, 20      # negatives: no onset in [t - NEG_BEFORE, t + NEG_AFTER]
NEG_STRIDE = 2                      # every 2nd negative frame
PED_RANGE, PED_LATERAL = 50.0, 8.0
CAP_S = 10.0                        # "long ago / never" for the seconds-since features
FEATURES = ("speed", "dspeed_1s", "stop_line_m", "inside", "after", "lane_index",
            "tl_none", "tl_red", "tl_amber", "tl_green", "tl_m", "tl_age_s",
            "lead_gap_m", "lead_dv", "lead_acc",
            "ped_n", "ped_along_m", "ped_lateral_m", "ped_on_s",
            "r1_trigger_s", "r3_trigger_s")


# ---------------------------------------------------------------- pure functions (unit-testable)
def heading(angle):
    a = math.radians(angle)
    return math.sin(a), math.cos(a)


def tl_class(tl):
    if not tl:
        return "none"
    c = tl.get("state", "")[:1]
    return "red" if c in ("r", "R") else "amber" if c in ("y", "Y") else "green"


def ped_starts(world):
    """{pid: first world index on a crossing / walking area (internal edge)} per crossing episode: the start of
    the current episode at each index, as {pid: [(start, end)]}."""
    runs = defaultdict(list)
    on = {}
    for i, fr in enumerate(world):
        cur = {pid for pid, p in fr.get("ped", {}).items() if p.get("road", "").startswith(":")}
        for pid in cur - set(on):
            on[pid] = i
        for pid in set(on) - cur:
            runs[pid].append((on.pop(pid), i))
        # still on: open run
    for pid, s in on.items():
        runs[pid].append((s, len(world)))
    return runs


def frame_features(world, i, route_last, runs, triggers):
    """Feature vector (FEATURES order) of world index i, or None without the ego."""
    fr = world[i]
    e = fr["veh"].get("ego")
    if e is None:
        return None
    j = max(i - 10, 0)
    e1 = world[j]["veh"].get("ego") or e
    inside = e["road"].startswith(":")
    stop = 0.0 if inside else max(e["lane_len"] - e["lane_pos"], 0.0)
    tl = fr.get("tl")
    cls = tl_class(tl)
    age = 0
    while i - age - 1 >= 0 and tl_class(world[i - age - 1].get("tl")) == cls and age < CAP_S * 10:
        age += 1
    gap, dv, acc = 200.0, 0.0, 0.0
    for vid, v in fr["veh"].items():
        if vid == "ego" or v["lane"] != e["lane"] or v["lane_pos"] <= e["lane_pos"]:
            continue
        g = v["lane_pos"] - v["length"] - e["lane_pos"]
        if g < gap:
            gap, dv, acc = g, v["speed"] - e["speed"], v.get("acc", 0.0)
    hx, hy = heading(e["angle"])
    n, along_min, lat_min, on_s = 0, PED_RANGE, PED_LATERAL * 4, CAP_S
    for pid, p in fr.get("ped", {}).items():
        if not p.get("road", "").startswith(":"):
            continue
        dx, dy = p["x"] - e["x"], p["y"] - e["y"]
        along, lat = dx * hx + dy * hy, abs(-dx * hy + dy * hx)
        if not 0 < along <= PED_RANGE or lat > PED_LATERAL * 4:
            continue
        n += 1
        if along < along_min:
            along_min, lat_min = along, lat
        for s, t in runs.get(pid, ()):
            if s <= i < t:
                on_s = min(on_s, (i - s) / 10.0)
    since = lambda fs: min([(i + 1 - f) / 10.0 for f in fs if f <= i + 1] + [CAP_S])
    return [e["speed"], e["speed"] - e1["speed"], stop, float(inside), float(e["road"] == route_last),
            float(e.get("lane_index", 0)),
            float(cls == "none"), float(cls == "red"), float(cls == "amber"), float(cls == "green"),
            float(tl.get("dist", 200.0)) if tl else 200.0, age / 10.0,
            gap, dv, acc, float(n), along_min, lat_min, on_s,
            since(triggers.get("R1", ())), since(triggers.get("R3", ()))]


def frame_labels(n_frames, onsets):
    """(label, onset per frame): 1 if an onset lies in [t + LEAD_MIN, t + LEAD_MAX] (its onset), 0 if none in
    [t - NEG_BEFORE, t + NEG_AFTER], -1 otherwise (1-based frames t = 1 .. n_frames)."""
    lab = np.full(n_frames + 1, -1)
    which = np.full(n_frames + 1, -1)
    os_ = sorted(onsets)
    for t in range(1, n_frames + 1):
        pos = [o for o in os_ if t + LEAD_MIN <= o <= t + LEAD_MAX]
        if pos:
            lab[t], which[t] = 1, pos[0]
        elif not any(t - NEG_BEFORE <= o <= t + NEG_AFTER for o in os_):
            lab[t] = 0
    return lab, which


def auc(pos, neg):
    """AUC of positive vs negative scores (rank statistic, ties half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_auc(pos, neg, n=300, seed=0):
    """(low, high) 95% CI of the AUC, onsets resampled (the negatives subsampled to 20000 once)."""
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(neg) > 20000:
        neg = rng.choice(neg, 20000, replace=False)
    if len(pos) < 2:
        return float("nan"), float("nan")
    neg_sorted = np.sort(neg)
    vals = []
    for _ in range(n):
        p = rng.choice(pos, len(pos), replace=True)
        below = np.searchsorted(neg_sorted, p, side="left")
        eq = np.searchsorted(neg_sorted, p, side="right") - below
        vals.append(float(((below + 0.5 * eq) / len(neg_sorted)).mean()))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def verdict(lo, hi):
    if lo != lo:
        return "too few"
    if lo > 0.65:
        return "predictable"
    if lo <= 0.55:
        return "random" if hi < 0.7 else "undetermined"
    return "weak"


# ---------------------------------------------------------------- main (server, CPU)
def main():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from src.exp_roadpp import brake_causes, config, residual_clips, rtpt_utils, utils_pipe
    from src.exp_roadpp.synth.sumo import render as sumo_render
    from src.exp_roadpp.synth.sumo.run import ego_brake_onsets
    parser = utils_pipe.get_parser()
    parser.add_argument("--br_videos", type=int, default=0, help="the first videos (sorted; 0: all)")
    parser.add_argument("--br_perm", type=int, default=8, help="top features listed per cause (permutation)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    dataset = Path(args.dataset_path)
    maps = json.loads((dataset / "meta" / "maps.json").read_text())
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    test = set(split["test"])
    vids = sorted(p.name[:-len("_gt.json")] for p in (dataset / "gt").glob("*_gt.json"))[:args.br_videos or None]
    print(f"[Brake random] {dataset}: {len(vids)} videos ({sum(v in test for v in vids)} test)")
    X, Y, V, O, T = [], [], [], [], []
    cat_of, state_frames = {}, Counter()
    rtpt = rtpt_utils.start("brake-random", len(vids))
    for vid in vids:
        rtpt_utils.step(rtpt, "videos")
        _labels, data, world, firings = sumo_render._video(dataset, vid)
        res = json.loads((dataset / "meta" / "results" / f"{vid}.json").read_text())
        route_last = (res.get("ego_route") or [None])[-1]
        onsets = ego_brake_onsets(data, labels_json)
        for o in onsets:
            ctx = residual_clips.event_context(dataset, vid, o, maps)
            if ctx is None:
                continue
            w_on = min(max(o - 1, 0), len(world) - 1)
            w_b = max(w_on - 10, 0)
            red = brake_causes.red_ahead(world, w_on)
            lead = brake_causes.slower_lead(world[w_b])
            ped = brake_causes.ped_ahead(world[w_b]) or brake_causes.ped_ahead(world[w_on])
            cat_of[(vid, o)] = brake_causes.classify(ctx, red, lead, ped)
        runs = ped_starts(world)
        triggers = defaultdict(list)
        for f in firings:
            if f.get("agent_is_ego") and f.get("frame_body"):
                triggers[f["rule"]].append(int(f["frame_body"]))
        n_frames = min(max([int(k) for k in data.get("frames", {})] or [len(world)]), len(world))
        lab, which = frame_labels(n_frames, onsets)
        for t in range(1, n_frames + 1):
            if lab[t] < 0 or (lab[t] == 0 and t % NEG_STRIDE):
                continue
            x = frame_features(world, t - 1, route_last, runs, triggers)
            if x is None:
                continue
            X.append(x); Y.append(int(lab[t])); V.append(vid); O.append(int(which[t])); T.append(vid in test)
            if lab[t] == 0 and vid in test:
                fr = world[t - 1]
                st = ("red / amber light" if brake_causes.red_ahead(world, t - 1, 0) else
                      "slower lead" if brake_causes.slower_lead(fr) else
                      "pedestrian ahead (no R1)" if brake_causes.ped_ahead(fr) else
                      "in junction" if x[3] else "after junction" if x[4] else
                      "approach" if x[2] <= 30.0 else "open road")
                state_frames[st] += NEG_STRIDE
    X, Y, T = np.asarray(X, float), np.asarray(Y), np.asarray(T, bool)
    O = np.asarray(O)
    print(f"[Brake random] {len(X)} frames ({int(Y.sum())} positive), train {int((~T).sum())}, test {int(T.sum())}")
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         class_weight="balanced", random_state=0)
    clf.fit(X[~T], Y[~T])
    Xt, Yt, Vt, Ot = X[T], Y[T], [v for v, t in zip(V, T) if t], O[T]
    s = clf.predict_proba(Xt)[:, 1]
    neg = s[Yt == 0]

    def onset_scores(score):
        per = defaultdict(list)
        for k in np.nonzero(Yt == 1)[0]:
            per[(Vt[k], int(Ot[k]))].append(score[k])
        return {key: float(np.mean(v)) for key, v in per.items()}
    sc = onset_scores(s)
    by_cat = defaultdict(list)
    for key, v in sc.items():
        by_cat[cat_of.get(key, "no category")].append((key, v))
    overall = auc([v for _k, v in sc.items()], neg)
    rng = np.random.default_rng(0)
    rows, out = [], {}
    order = [c for c in brake_causes.ORDER if c in by_cat] + sorted(set(by_cat) - set(brake_causes.ORDER))
    for c in order:
        pos = [v for _k, v in by_cat[c]]
        a = auc(pos, neg)
        lo, hi = bootstrap_auc(pos, neg)
        # permutation importance on this cause: AUC drop when a feature is shuffled over the test frames
        keys = {k for k, _v in by_cat[c]}
        imp = []
        if len(pos) >= 5:
            for fi, name in enumerate(FEATURES):
                Xp = Xt.copy()
                Xp[:, fi] = rng.permutation(Xp[:, fi])
                sp = clf.predict_proba(Xp)[:, 1]
                scp = onset_scores(sp)
                imp.append((a - auc([scp[k] for k in keys], sp[Yt == 0]), name))
            imp.sort(reverse=True)
        st_name = {"approach, straight": "approach", "approach, turning": "approach", "in junction, straight":
                   "in junction", "in junction, turning": "in junction"}.get(c, c)
        minutes = state_frames.get(st_name, 0) / 600.0
        rate = len(pos) / minutes if minutes else float("nan")
        v = verdict(lo, hi)
        out[c] = {"onsets": len(pos), "auc": a, "ci": [lo, hi], "verdict": v, "rate_per_min": rate,
                  "state_minutes": minutes, "top_features": [[n, round(d, 3)] for d, n in imp[:args.br_perm]]}
        top = ", ".join(f"{n} {d:+.2f}" for d, n in imp[:4] if d > 0.005) or "-"
        rows.append(f"| {c} | {len(pos)} | {a:.3f} | [{lo:.2f}, {hi:.2f}] | **{v}** | "
                    f"{rate:.2f} / {minutes:.0f} min | {top} |" if minutes else
                    f"| {c} | {len(pos)} | {a:.3f} | [{lo:.2f}, {hi:.2f}] | **{v}** | - | {top} |")
    md = [f"# Which ego brakes are random? Predictability from the SUMO state ({dataset.name})", "",
          f"Gradient-boosted classifier on the world state at frame t (tier C, analysis only; features: "
          f"{', '.join(FEATURES)}), label: an AV-Brake onset {LEAD_MIN / 10:g}-{LEAD_MAX / 10:g} s ahead; train + val "
          f"videos fit, {len(set(Vt))} test videos scored. Per cause: AUC of its onsets (mean score over their "
          "positive frames) vs the negative frames, 95% bootstrap CI over onsets, verdict (predictable: CI low > "
          "0.65; random: CI low <= 0.55 and high < 0.7; weak / undetermined otherwise), the onset rate per minute in "
          "the matching state (test, the background rate of a random class), the top features by permutation "
          f"(AUC drop). Overall test AUC {overall:.3f}.", "",
          "| cause | test onsets | AUC | 95% CI | verdict | rate / state time | top features (AUC drop) |",
          "|---|---|---|---|---|---|---|"] + rows
    md += ["", "Minutes of test driving per state (negative frames): " +
           ", ".join(f"{k} {v / 600:.0f}" for k, v in state_frames.most_common())]
    rep = config.sync_dir(args, "brake_random")
    (rep / "brake_random.json").write_text(json.dumps({"overall_auc": overall, "causes": out,
                                                       "features": FEATURES}, indent=1))
    (rep / "brake_random.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Brake random] {rep}/brake_random.md")


if __name__ == "__main__":
    main()
