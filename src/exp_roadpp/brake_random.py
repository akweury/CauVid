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

v2 (2026-12-04): v1 scored every cause against all negatives, so the state alone (stopped / slow frames never brake)
made every class "predictable" (open road AUC 0.98): it mixed eligibility (in which state a brake can happen) with
timing (when it happens). Now also:
  car following: an "open road" onset with a lead ahead that decelerates or closes in the 2 s before it (LEAD_FOLLOW_M,
    brake_causes' slower lead only looks 1 s back within 25 m) is its own cause;
  state-matched AUC: a cause's onsets against the negatives of its own state (STATE_OF) with the ego moving
    (>= MOVING m/s): can the state predict *when* within the state;
  within-video timing: per onset, its score 0.5-1.5 s before vs the mean score of the same video's frames of the same
    state 3-8 s before (TIMING_EARLY), moving; paired win rate (0.5: timing unpredictable), bootstrap CI;
  open road / car following: the distance to the stop line of their onsets vs the moving open-road negatives (an
    early junction approach filed as open road), and the rate lambda per minute of moving driving in the state.
Verdict v2 from the state-matched CI and the timing win rate (random: both near 0.5).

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
MOVING = 1.5                        # m/s: the ego counts as moving (R1's min speed)
LEAD_FOLLOW_M, LEAD_FOLLOW_ACC, LEAD_FOLLOW_DV = 60.0, -0.5, -0.5   # car following: lead gap, its acc, closing speed
FOLLOW_LOOK = 20                    # frames before the onset searched for a decelerating / closing lead
TIMING_EARLY = (80, 30)             # frames before the onset of the early (control) window
CAUSE_STATE = {"car following": "following", "open road": "open road", "approach, straight": "approach",
               "approach, turning": "approach", "in junction, straight": "in junction",
               "in junction, turning": "in junction", "after junction": "after junction",
               "red / amber light": "red / amber light", "slower lead": "following",
               "pedestrian ahead (no R1)": "pedestrian ahead (no R1)", "R1 pedestrian (injected)": "*",
               "R3 lead brakes (injected)": "following"}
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
    ld = lead_of(fr)
    gap, dv, acc = ld if ld and ld[0] < 200.0 else (200.0, 0.0, 0.0)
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


def lead_of(fr):
    """(free gap m, speed difference lead - ego, lead acceleration) of the nearest vehicle ahead on the ego's lane,
    None without one (or without the ego)."""
    e = fr["veh"].get("ego")
    if e is None:
        return None
    best = None
    for vid, v in fr["veh"].items():
        if vid == "ego" or v["lane"] != e["lane"] or v["lane_pos"] <= e["lane_pos"]:
            continue
        g = v["lane_pos"] - v["length"] - e["lane_pos"]
        if best is None or g < best[0]:
            best = (g, v["speed"] - e["speed"], v.get("acc", 0.0))
    return best


def car_following(world, w_on, look=FOLLOW_LOOK):
    """A lead within LEAD_FOLLOW_M that decelerates (acc <= LEAD_FOLLOW_ACC) or closes in (lead - ego speed <=
    LEAD_FOLLOW_DV) in any of the `look` frames up to w_on."""
    for i in range(max(w_on - look, 0), w_on + 1):
        ld = lead_of(world[i])
        if ld and ld[0] <= LEAD_FOLLOW_M and (ld[2] <= LEAD_FOLLOW_ACC or ld[1] <= LEAD_FOLLOW_DV):
            return True
    return False


def state_of(red, slower, ped, inside, after, stop_m, lead_gap, near_m=30.0):
    """The state class of a frame (as brake_causes' order, plus "following": a lead within LEAD_FOLLOW_M)."""
    return ("red / amber light" if red else "following" if slower else "pedestrian ahead (no R1)" if ped else
            "in junction" if inside else "after junction" if after else "approach" if stop_m <= near_m else
            "following" if lead_gap <= LEAD_FOLLOW_M else "open road")


def paired_win(pos, early, n=1000, seed=0):
    """Win rate of pos[i] > early[i] (ties half) and its bootstrap 95% CI over pairs."""
    pos, early = np.asarray(pos, float), np.asarray(early, float)
    if not len(pos):
        return float("nan"), float("nan"), float("nan")
    w = (pos > early) + 0.5 * (pos == early)
    rng = np.random.default_rng(seed)
    bs = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(n)]
    return float(w.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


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
    parser.add_argument("--br_near_m", type=float, default=30.0,
                        help="m to the junction / stop line below which a brake / frame counts as 'approach' "
                             "(brake_causes default 30; v2: the open-road onsets all lie at 30-60 m)")
    parser.add_argument("--br_drop", type=str, default="",
                        help="comma-separated FEATURES left out of the classifier (e.g. speed,dspeed_1s: the ego's "
                             "own kinematics may show the deceleration that begins before the brake label)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    dataset = Path(args.dataset_path)
    maps = json.loads((dataset / "meta" / "maps.json").read_text())
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    test = set(split["test"])
    vids = sorted(p.name[:-len("_gt.json")] for p in (dataset / "gt").glob("*_gt.json"))[:args.br_videos or None]
    print(f"[Brake random] {dataset}: {len(vids)} videos ({sum(v in test for v in vids)} test)")
    X, Y, V, O, T, ST, FR = [], [], [], [], [], [], []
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
            c = brake_causes.classify(ctx, red, lead, ped, near_m=args.br_near_m)
            cat_of[(vid, o)] = "car following" if c == "open road" and car_following(world, w_on) else c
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
            st = ""
            if vid in test:
                fr = world[t - 1]
                st = state_of(brake_causes.red_ahead(world, t - 1, 0), brake_causes.slower_lead(fr),
                              brake_causes.ped_ahead(fr), x[3], x[4], x[2], x[12], args.br_near_m)
                if lab[t] == 0 and x[0] >= MOVING:
                    state_frames[st] += NEG_STRIDE
            X.append(x); Y.append(int(lab[t])); V.append(vid); O.append(int(which[t])); T.append(vid in test)
            ST.append(st); FR.append(t)
    X, Y, T = np.asarray(X, float), np.asarray(Y), np.asarray(T, bool)
    O = np.asarray(O)
    print(f"[Brake random] {len(X)} frames ({int(Y.sum())} positive), train {int((~T).sum())}, test {int(T.sum())}")
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         class_weight="balanced", random_state=0)
    drop = [f for f in args.br_drop.split(",") if f]
    unknown = set(drop) - set(FEATURES)
    if unknown:
        raise ValueError(f"--br_drop: unknown features {sorted(unknown)}")
    keep = [i for i, f in enumerate(FEATURES) if f not in drop]
    clf.fit(X[~T][:, keep], Y[~T])
    Xt, Yt, Vt, Ot = X[T], Y[T], [v for v, t in zip(V, T) if t], O[T]
    STt = np.asarray([st for st, t in zip(ST, T) if t])
    FRt = np.asarray([f for f, t in zip(FR, T) if t])
    moving = Xt[:, 0] >= MOVING
    s = clf.predict_proba(Xt[:, keep])[:, 1]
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
            for fi in keep:
                name = FEATURES[fi]
                Xp = Xt.copy()
                Xp[:, fi] = rng.permutation(Xp[:, fi])
                sp = clf.predict_proba(Xp[:, keep])[:, 1]
                scp = onset_scores(sp)
                imp.append((a - auc([scp[k] for k in keys], sp[Yt == 0]), name))
            imp.sort(reverse=True)
        st_name = {"approach, straight": "approach", "approach, turning": "approach", "in junction, straight":
                   "in junction", "in junction, turning": "in junction"}.get(c, c)
        minutes = state_frames.get(CAUSE_STATE.get(c, st_name), 0) / 600.0
        rate = len(pos) / minutes if minutes else float("nan")
        v = verdict(lo, hi)
        out[c] = {"onsets": len(pos), "auc": a, "ci": [lo, hi], "verdict": v, "rate_per_min": rate,
                  "state_minutes": minutes, "top_features": [[n, round(d, 3)] for d, n in imp[:args.br_perm]]}
        top = ", ".join(f"{n} {d:+.2f}" for d, n in imp[:4] if d > 0.005) or "-"
        rows.append(f"| {c} | {len(pos)} | {a:.3f} | [{lo:.2f}, {hi:.2f}] | **{v}** | "
                    f"{rate:.2f} / {minutes:.0f} min | {top} |" if minutes else
                    f"| {c} | {len(pos)} | {a:.3f} | [{lo:.2f}, {hi:.2f}] | **{v}** | - | {top} |")
    # ---- v2: state-matched AUC, within-video timing, stop-line distances
    neg_idx = np.nonzero((Yt == 0) & moving)[0]
    by_vid = defaultdict(list)
    for k in neg_idx:
        by_vid[Vt[k]].append(k)
    rows2, out2 = [], {}
    for c in order:
        stc = CAUSE_STATE.get(c)
        keys = [k for k, _v in by_cat[c]]
        if stc is None or not keys:
            continue
        nm = s[neg_idx] if stc == "*" else s[neg_idx][STt[neg_idx] == stc]
        pos = [sc[k] for k in keys]
        a = auc(pos, nm)
        lo, hi = bootstrap_auc(pos, nm)
        pw, early = [], []
        for (vid, o) in keys:
            cand = [k for k in by_vid.get(vid, ()) if o - TIMING_EARLY[0] <= FRt[k] <= o - TIMING_EARLY[1]
                    and (stc == "*" or STt[k] == stc)]
            if cand:
                pw.append(sc[(vid, o)])
                early.append(float(s[cand].mean()))
        w, wlo, whi = paired_win(pw, early)
        v2 = ("too few" if len(pos) < 5 else
              "random" if lo <= 0.55 and hi < 0.7 and (wlo != wlo or wlo <= 0.5) else
              "timing predictable" if lo > 0.65 and wlo == wlo and wlo > 0.6 else
              "state-level only" if lo > 0.65 else "weak / undetermined")
        out2[c] = {"state": stc, "onsets": len(pos), "neg_frames": int(len(nm)), "auc_matched": a, "ci": [lo, hi],
                   "timing_pairs": len(pw), "timing_win": w, "timing_ci": [wlo, whi], "verdict": v2}
        rows2.append(f"| {c} | {stc} | {len(pos)} | {len(nm)} | {a:.3f} [{lo:.2f}, {hi:.2f}] | "
                     + (f"{w:.2f} [{wlo:.2f}, {whi:.2f}] ({len(pw)})" if pw else "-") + f" | **{v2}** |")
    # distance to the stop line: open road / car following onsets vs moving open-road negatives
    bins = [0, 30, 60, 100, 200, 1e9]
    names_b = ["<30", "30-60", "60-100", "100-200", ">=200"]
    def hist(vals):
        h = np.histogram(np.asarray(vals, float), bins=bins)[0]
        return " | ".join(f"{x / max(h.sum(), 1):.2f}" for x in h) + f" | {int(h.sum())}"
    pos_idx = {}
    for k in np.nonzero(Yt == 1)[0]:
        pos_idx.setdefault((Vt[k], int(Ot[k])), k)          # the first (earliest) positive frame of each onset
    dist_rows = []
    for c in ("open road", "car following"):
        ks = [pos_idx[k] for k, _v in by_cat.get(c, []) if k in pos_idx]
        if ks:
            dist_rows.append(f"| {c} onsets | {hist(Xt[ks, 2])} |")
    nk = neg_idx[STt[neg_idx] == "open road"]
    dist_rows.append(f"| open-road negatives (moving) | {hist(Xt[nk, 2])} |")
    v2md = ["", "## v2: state-matched and within-video timing tests", "",
            f"Negatives: test frames with no onset nearby, ego moving (>= {MOVING} m/s), of the cause's state "
            "(state classes: red / amber light, following (a lead within "
            f"{LEAD_FOLLOW_M:g} m or brake_causes' slower lead), pedestrian ahead, in / after junction, approach "
            f"(<= {args.br_near_m:g} m to the stop line), open road; R1: all moving frames). Timing: the onset's score 0.5-1.5 s "
            f"before vs the mean score of the same video's moving frames of that state {TIMING_EARLY[1] / 10:g}-"
            f"{TIMING_EARLY[0] / 10:g} s before; win rate 0.5 = the state cannot tell when. 'car following' = an "
            f"open-road onset with a lead within {LEAD_FOLLOW_M:g} m decelerating (<= {LEAD_FOLLOW_ACC} m/s2) or "
            f"closing (<= {LEAD_FOLLOW_DV} m/s) in the {FOLLOW_LOOK / 10:g} s before.", "",
            "| cause | state | test onsets | negatives (state, moving) | AUC matched [CI] | timing win [CI] (pairs) "
            "| verdict v2 |", "|---|---|---|---|---|---|---|"] + rows2 + \
           ["", "Distance to the stop line (m) at the first positive frame, shares:", "",
            "| set | " + " | ".join(names_b) + " | n |", "|---|" + "---|" * (len(names_b) + 1)] + dist_rows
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
    md += ["", "Minutes of moving test driving per state (negative frames): " +
           ", ".join(f"{k} {v / 600:.0f}" for k, v in state_frames.most_common())] + v2md
    tag = f"brake_random_near{args.br_near_m:g}" + (f"_no-{'-'.join(drop)}" if drop else "")
    md[0] += f" [approach <= {args.br_near_m:g} m" + (f"; without {', '.join(drop)}]" if drop else "]")
    rep = config.sync_dir(args, tag)
    (rep / "brake_random.json").write_text(json.dumps({"overall_auc": overall, "causes": out, "v2": out2,
                                                       "features": FEATURES}, indent=1))
    (rep / "brake_random.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Brake random] {rep}/brake_random.md")


if __name__ == "__main__":
    main()
