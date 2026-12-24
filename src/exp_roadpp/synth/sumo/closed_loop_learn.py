"""Closed-loop pilot, learning (2026-12-23): learn the ego's braking from N = 1-5 demo videos (the demonstrator is
`closed_loop.TrueR3`), verify / repair it with k = 0-5 test drives, measure it on held-out seeds.

Input: only what the frames show (`Feats`): generic quantities of the ego and of the nearest vehicle ahead in its
lane (speed, acceleration from the speed track, gap, closing speed, TTC, time headway). The ego's own acceleration is
the head's action and never a cause. No predicate or rule is given: candidates are onsets of thresholded literals
`f op theta` (thresholds = quantiles of the demo values), for every feature.

1. Cause (demos): a literal's onset that precedes the ego's brake onsets (within [o - 3 s, o - 0.3 s]; coverage C)
   and is followed by one (precision P). Hypotheses H = the best literal per (feature, op) with C >= 0.8, P >= 0.5,
   ranked by F1, then timing error.
2. Timing (demos): brake `lag` s after the onset, lag = median of the demo lags (MAE recorded).
3. Verify (drives): drive with the current rule list on a fresh seed; observe danger (TTC < 1.5 s / collision) and
   the brake rate. Failures are attributed and repaired:
     late      danger, a rule fired in the 3 s before it (its brake started or still pending) -> lag - 0.5 s
     miss      danger, no rule fired before it -> OR the best hypothesis that fired before the danger in this
               drive (else the next hypothesis)
     spurious  no danger, but a firing with nothing approaching (closing speed <= 0.3 m/s from the firing until
               0.5 s after its brake): a brake without a reason -> drop that rule (else the next hypothesis)
   (A brake-rate test against the demos was tried first: one drive is too noisy for it, correct rules were dropped.)
Baseline as a component swap: a GBM on the same features (lags 0 / 0.5 / 1 / 1.5 s) replaces the rule search, same
brake action, threshold by F1 of its onsets on the demos (leave-one-video-out scores when N >= 2), k = 0 only.

  python -m src.exp_roadpp.synth.sumo.closed_loop_learn --out <dir> [--draws 20 --Ns 1,3,5 --ks 0,1,3,5 --eval 200]
"""
import argparse
import json
import os
import math
import random
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # sklearn per process (Pool workers): threads only slowed it
import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

FEATS = ["ego.v", "lead.v", "lead.a", "lead.gap", "lead.closing", "lead.ttc", "lead.thw"]
FI = {f: i for i, f in enumerate(FEATS)}
CAP = 99.0
W_S, MIN_LEAD_S, DANGER_LOOKBACK_S = 3.0, 0.3, 3.0
GBM_LAGS = (0, 5, 10, 15)
GBM_LAG_S = 0.3             # the GBM fires 0.3-0.5 s before the onset (its labels): brake 0.3 s later
DEMO_POOL, DRIVE_BASE = 10_000, 20_000


# ------------------------------------------------------------------ features (online, prefix only)
class Feats:
    def __init__(self):
        self.vh = {}

    def step(self, w):
        x = np.full(len(FEATS), np.nan)
        acc = {}
        for vid, v in w["veh"].items():
            h = self.vh.setdefault(vid, [])
            h.append(v["speed"])
            del h[:-(C.ACC_WINDOW + 1)]
            acc[vid] = (h[-1] - h[0]) / (C.DT * (len(h) - 1)) if len(h) > 1 else 0.0
        ego = w["veh"]["ego"]
        x[FI["ego.v"]] = ego["speed"]
        ahead = [(v["lane_pos"], vid) for vid, v in w["veh"].items() if vid != "ego" and v["lane"] == ego["lane"]
                 and 0 < v["lane_pos"] - ego["lane_pos"] <= C.MAX_RANGE]
        if ahead:
            vid = min(ahead)[1]
            l = w["veh"][vid]
            gap = l["lane_pos"] - l["length"] - ego["lane_pos"]
            closing = ego["speed"] - l["speed"]
            x[FI["lead.v"]], x[FI["lead.a"]], x[FI["lead.gap"]] = l["speed"], acc[vid], gap
            x[FI["lead.closing"]] = closing
            x[FI["lead.ttc"]] = min(gap / closing, CAP) if closing > 0.05 else CAP
            x[FI["lead.thw"]] = min(gap / max(ego["speed"], 0.1), CAP)
        return x


def lit_true(vals, op, th):
    with np.errstate(invalid="ignore"):
        t = vals < th if op == "<" else vals > th
    return t & np.isfinite(vals)


def rule_text(r):
    return f"onset({r['f']} {r['op']} {r['th']:.2f}) -> brake after {r['lag']:.2f} s"


# ------------------------------------------------------------------ demos
def episode_data(res):
    """Features, ego brake onsets (frame indices), moving / braking masks of an episode with frames."""
    fx, bo = Feats(), C.BrakeOnsets()
    F, onsets, moving, braking = [], [], [], []
    for k, w in enumerate(res["frames"]):
        F.append(fx.step(w))
        e = w["veh"]["ego"]
        if bo.step(e):
            onsets.append(k)
        moving.append(e["speed"] >= C.R3["min_speed"])
        braking.append(bo.braking)
    return {"F": np.array(F), "onsets": np.array(onsets, int), "moving": np.array(moving),
            "braking": np.array(braking), "T": len(F), "dur": res["duration"]}


def demo(seed, env):
    return episode_data(C.run_episode(seed, C.TrueR3(env=env, seed=seed), env=env, keep_frames=True))


# ------------------------------------------------------------------ 1 + 2: cause and timing from the demos
def literal_stats(demos, f, op, th):
    W, m0 = int(round(W_S / C.DT)), int(round(MIN_LEAD_S / C.DT))
    fi = FI[f]
    n_ons, cov, n_ev, n_tp, lags = 0, 0, 0, 0, []
    for d in demos:
        tr = lit_true(d["F"][:, fi], op, th)
        on = np.flatnonzero(tr & ~np.r_[False, tr[:-1]])
        ok = on[d["moving"][on] & ~d["braking"][on] & (on <= d["T"] - 1 - W)]
        n_ev += len(ok)
        n_tp += sum(bool(((d["onsets"] > s) & (d["onsets"] <= s + W)).any()) for s in ok)
        for o in d["onsets"]:
            n_ons += 1
            prev = on[(on >= o - W) & (on <= o - m0)]
            if len(prev):
                cov += 1
                lags.append((o - prev[-1]) * C.DT)
    c = cov / max(n_ons, 1)
    p = n_tp / max(n_ev, 1)
    lag = float(np.median(lags)) if lags else 0.0
    mae = float(np.mean(np.abs(np.array(lags) - lag))) if lags else math.inf
    return {"f": f, "op": op, "th": float(th), "lag": round(lag, 2), "C": round(c, 3), "P": round(p, 3),
            "F1": round(2 * c * p / (c + p), 3) if c + p else 0.0, "mae": round(mae, 3), "n_events": n_ev}


TIE = ["general"]   # (2026-12-24) ties on the demos (F1, MAE): "general" = the widest threshold (fires on more cases:
                    # "<" the highest, ">" the lowest); "specific" = the first in the scan, the narrowest (before: with
                    # one demo brake it chose e.g. onset(lead.v < 9.06), blind to mild lead brakes; 17 / 50 draws > .05)


def _rank(s):
    """Thresholds of one (feature, op). general: F1, then the widest (the MAE is not used here: run lb1 2026-12-24, N = 3,
    onset(lead.v < 9.67) won over onset(lead.v < 12) on MAE .167 vs .267 s - 3 lags, noise - and missed mild brakes;
    5 / 50 draws > .05). The MAE ranks across features only (`mine`). specific: F1, MAE, the first = the narrowest."""
    gen = s["th"] if s["op"] == "<" else -s["th"]
    return (s["F1"], gen) if TIE[0] == "general" else (s["F1"], -s["mae"], -gen)


def mine(demos, c_min=0.8, p_min=0.5):
    best = {}
    for f in FEATS:
        vals = np.concatenate([d["F"][d["moving"], FI[f]] for d in demos])
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            continue
        for th in np.unique(np.round(np.quantile(vals, np.linspace(0.05, 0.95, 10)), 3)):
            for op in "<>":
                s = literal_stats(demos, f, op, th)
                if s["C"] >= c_min and s["P"] >= p_min:
                    key = (f, op)
                    if key not in best or _rank(s) > _rank(best[key]):
                        best[key] = s
    H = sorted(best.values(), key=lambda s: (-s["F1"], s["mae"]))
    if not H and c_min > 0.5:
        return mine(demos, 0.5, 0.3)
    return H


# ------------------------------------------------------------------ policies
class Learned(C.Braker):
    name = "learned"

    def __init__(self, rules, env=C.ENV, seed=0):
        super().__init__(env, seed)
        self.rules, self.fx, self.prev, self.fired = rules, Feats(), [False] * len(rules), []

    def trigger(self, frames, t):
        w = frames[-1]
        x = self.fx.step(w)
        moving = w["veh"]["ego"]["speed"] >= C.R3["min_speed"]
        out = []
        for i, r in enumerate(self.rules):
            tr = bool(lit_true(x[FI[r["f"]]:FI[r["f"]] + 1], r["op"], r["th"])[0])
            if tr and not self.prev[i] and moving:
                out.append(t + r["lag"])
                self.fired.append((t, i))
            self.prev[i] = tr
        return out


def lagged(Fhist):
    """Row of the GBM: the features now and GBM_LAGS frames back (nan before the start)."""
    row = []
    for L in GBM_LAGS:
        row.append(Fhist[-1 - L] if len(Fhist) > L else np.full(len(FEATS), np.nan))
    return np.concatenate(row)


class GBMPolicy(C.Braker):
    name = "gbm"

    def __init__(self, model, thr, env=C.ENV, seed=0):
        super().__init__(env, seed)
        self.model, self.thr, self.fx, self.hist, self.prev = model, thr, Feats(), [], False

    def trigger(self, frames, t):
        self.hist.append(self.fx.step(frames[-1]))
        del self.hist[:-(max(GBM_LAGS) + 1)]
        s = self.model.predict_proba(lagged(self.hist)[None])[0, 1] >= self.thr
        fire = s and not self.prev
        self.prev = s
        return [t + GBM_LAG_S] if fire else []


def gbm_rows(d):
    X = np.array([lagged(list(d["F"][max(0, k - max(GBM_LAGS)):k + 1])) for k in range(d["T"])])
    y = np.zeros(d["T"], int)
    for o in d["onsets"]:       # 0.3-0.5 s before the onset, as the rules' MIN_LEAD_S: the own brake not yet in
        y[max(0, o - 5):max(0, o - 2)] = 1
    keep = (d["moving"] & ~d["braking"]) | (y == 1)
    return X, y, keep


def onset_f1(scores_list, demos, thr):
    tp = n_ev = n_on = 0
    for sc, d in zip(scores_list, demos):
        s = sc >= thr
        ev = np.flatnonzero(s & ~np.r_[False, s[:-1]])
        n_ev += len(ev)
        n_on += len(d["onsets"])
        tp += sum(bool(((ev >= o - 8) & (ev <= o - 2)).any()) for o in d["onsets"])
    p, c = tp / max(n_ev, 1), tp / max(n_on, 1)
    return 2 * p * c / (p + c) if p + c else 0.0


def fit_gbm(demos):
    from sklearn.ensemble import HistGradientBoostingClassifier

    def fit(ds):
        X, y, keep = zip(*[gbm_rows(d) for d in ds])
        X, y = np.concatenate([x[k] for x, k in zip(X, keep)]), np.concatenate([v[k] for v, k in zip(y, keep)])
        return HistGradientBoostingClassifier(max_iter=200, min_samples_leaf=5, random_state=0).fit(X, y)

    model = fit(demos)
    if len(demos) >= 2:        # leave-one-video-out scores for the threshold
        scores = [fit([e for j, e in enumerate(demos) if j != i]).predict_proba(gbm_rows(d)[0])[:, 1]
                  for i, d in enumerate(demos)]
    else:
        scores = [model.predict_proba(gbm_rows(demos[0])[0])[:, 1]]
    cands = np.unique(np.quantile(np.concatenate(scores), np.linspace(0.5, 0.999, 60)))
    thr = max(cands, key=lambda t: onset_f1(scores, demos, t))
    return model, float(thr)


# ------------------------------------------------------------------ 3: verify with test drives
def drive(rules, seed, env, demo_rate, H):
    pol = Learned(rules, env=env, seed=seed)
    res = C.run_episode(seed, pol, env=env, keep_frames=True)
    frames = res["frames"]
    danger = next((k for k, w in enumerate(frames) if C.ttc_of(w) < env["near_ttc"] or C.gap_of(w) <= 0), None)
    rate = len(res["ego_brakes"]) / max(res["duration"], C.DT) * 60
    log = {"seed": seed, "collided": res["collided"], "danger_t": None if danger is None else frames[danger]["t"],
           "brakes_per_min": round(rate, 2), "rules_before": [rule_text(r) for r in rules]}
    new = [dict(r) for r in rules]
    if danger is not None:
        td = frames[danger]["t"]
        own = [t for t, _ in pol.fired if td - DANGER_LOOKBACK_S <= t <= td]
        if own:
            log["failure"] = "late"
            new = [dict(r, lag=round(max(0.0, r["lag"] - 0.5), 2)) for r in new]
        else:
            log["failure"] = "miss"
            d = episode_data(res)
            lo, hi = int(round((td - W_S) / C.DT)), int(round((td - MIN_LEAD_S) / C.DT))
            fired = []
            for h in H:
                tr = lit_true(d["F"][:, FI[h["f"]]], h["op"], h["th"])
                on = np.flatnonzero(tr & ~np.r_[False, tr[:-1]])
                if ((on >= lo) & (on <= hi)).any() and not any(_same(h, r) for r in new):
                    fired.append(h)
            if fired:
                new.append(dict(fired[0]))
            else:
                new = _next(H, new)
    elif _spurious(pol, frames, rules):
        bad = _spurious(pol, frames, rules)
        log["failure"] = "spurious"
        log["spurious_rules"] = [rule_text(rules[i]) for i in sorted(bad)]
        if len(new) > len(bad):
            new = [r for i, r in enumerate(new) if i not in bad]
        else:
            new = _next(H, new)
    else:
        log["failure"] = None
    log["rules_after"] = [rule_text(r) for r in new]
    return new, log


def _spurious(pol, frames, rules, closing_min=0.3):
    """Rules (indices) with a firing after which nothing approached the ego until 0.5 s after its brake."""
    t0 = frames[0]["t"]
    closing = [w["veh"]["ego"]["speed"] - w["veh"]["lead"]["speed"] if "lead" in w["veh"] else 0.0 for w in frames]
    bad = set()
    for t, i in pol.fired:
        a = int(round((t - t0) / C.DT))
        b = min(len(frames), int(round((t + rules[i]["lag"] + 0.5 - t0) / C.DT)) + 1)
        if b - a >= 3 and max(closing[a:b]) <= closing_min:
            bad.add(i)
    return bad


def _same(a, b):
    return a["f"] == b["f"] and a["op"] == b["op"] and abs(a["th"] - b["th"]) < 1e-9


def _next(H, rules):
    used = [i for i, h in enumerate(H) if any(_same(h, r) for r in rules)]
    i = (max(used) + 1) if used else 0
    return [dict(H[i])] if i < len(H) else rules


# ------------------------------------------------------------------ evaluation
def evaluate(make, seeds, env):
    rs = [C.run_episode(s, make(s), env=env) for s in seeds]
    m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
    return {k: round(v, 4) for k, v in m.items()}


def job(a):
    draw, Ns, ks, eval_seeds, env, use_gbm, lead_brakes, tie = a
    TIE[0] = tie
    rng = random.Random(10_007 * draw + 1)
    cands = [s for s in range(DEMO_POOL, DEMO_POOL + 5_000)     # --demo_lead_brakes: videos with exactly that many
             if lead_brakes < 0 or len(C.lead_script(s, env)) == lead_brakes]      # lead brakes (the user's choice)
    pool = rng.sample(cands, max(Ns))                                   # nested demo sets: first N
    demos_all = [demo(s, env) for s in pool]
    out, memo = [], {}

    def ev(rules):
        key = json.dumps(rules, sort_keys=True)
        if key not in memo:
            memo[key] = evaluate(lambda s: Learned(rules, env=env, seed=s), eval_seeds, env)
        return memo[key]

    for N in Ns:
        demos = demos_all[:N]
        demo_rate = sum(len(d["onsets"]) for d in demos) / sum(d["dur"] for d in demos) * 60
        H = mine(demos)
        rules = [dict(H[0])] if H else []
        logs = []
        for k in range(max(ks) + 1):
            if k in ks:
                out.append({"draw": draw, "N": N, "k": k, "method": "rules", "demo_seeds": pool[:N],
                            "n_onsets": int(sum(len(d["onsets"]) for d in demos)), "H": H[:8],
                            "rules": [rule_text(r) for r in rules], "drives": list(logs),
                            "eval": ev(rules) if rules else None})
            if k == max(ks) or not rules:
                break
            rules, log = drive(rules, DRIVE_BASE + 100 * draw + 10 * N + k, env, demo_rate, H)
            logs.append(log)
        if use_gbm and sum(len(d["onsets"]) for d in demos) >= 2:
            model, thr = fit_gbm(demos)
            out.append({"draw": draw, "N": N, "k": 0, "method": "gbm", "demo_seeds": pool[:N], "thr": thr,
                        "eval": evaluate(lambda s: GBMPolicy(model, thr, env=env, seed=s), eval_seeds, env)})
    return out


# ------------------------------------------------------------------ report
def table(records, base):
    keys = ["collision", "near_miss", "unnecessary_per_min", "brakes_per_min", "mean_speed"]
    lines = ["| method | N | k | draws | " + " | ".join(keys) + " |", "|---" * (4 + len(keys)) + "|"]
    groups = sorted({(r["method"], r["N"], r["k"]) for r in records if r["eval"]})
    for g in groups:
        rs = [r["eval"] for r in records if (r["method"], r["N"], r["k"]) == g and r["eval"]]
        cells = []
        for k in keys:
            v = np.array([r[k] for r in rs])
            cells.append(f"{v.mean():.3f} ± {v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0:.3f}")
        lines.append(f"| {g[0]} | {g[1]} | {g[2]} | {len(rs)} | " + " | ".join(cells) + " |")
    for p, m in base.items():
        lines.append(f"| {p} (baseline) | - | - | - | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |")
    return "\n".join(lines)


def plot(records, base, Ns, ks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    slots = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    series = [(("rules", k), f"rules, k={k} drives") for k in ks] + [(("gbm", 0), "GBM (k=0)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (key, lab) in zip(axes, [("collision", "collision rate"), ("near_miss", "near miss or collision"),
                                     ("unnecessary_per_min", "unnecessary brakes / min")]):
        for (meth, k), (_, name), col in zip([s[0] for s in series], series, slots):
            xs, ys, es = [], [], []
            for N in Ns:
                v = np.array([r["eval"][key] for r in records
                              if r["method"] == meth and r["k"] == k and r["N"] == N and r["eval"]])
                if len(v):
                    xs.append(N), ys.append(v.mean()), es.append(v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0)
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=col, lw=2, marker="o", ms=5, capsize=3, label=name)
        for p, ls in (("r3", "--"), ("aeb", ":")):
            if p in base:
                ax.axhline(base[p][key], color="#666666", lw=1, ls=ls, label=f"{p} (baseline)")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("demo videos N", fontsize=8)
        ax.set_xticks(Ns)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--Ns", default="1,3,5")
    ap.add_argument("--ks", default="0,1,3,5")
    ap.add_argument("--eval", type=int, default=200, help="held-out seeds 0..eval-1")
    ap.add_argument("--preset", default="easy", choices=list(C.PRESETS))
    ap.add_argument("--gbm", type=int, default=1)
    ap.add_argument("--tie", default="general", choices=["general", "specific"],
                    help="threshold among demo ties: the widest (default) or the narrowest (the old behaviour)")
    ap.add_argument("--demo_lead_brakes", type=int, default=-1,
                    help="(2026-12-24) demo videos only with exactly this many lead brakes (-1: any, random)")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    env = dict(C.ENV, **C.PRESETS[args.preset])
    Ns, ks = [int(x) for x in args.Ns.split(",")], [int(x) for x in args.ks.split(",")]
    seeds = list(range(args.eval))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(d, Ns, ks, seeds, env, bool(args.gbm), args.demo_lead_brakes, args.tie) for d in range(args.draws)]
    with Pool(min(args.workers, len(jobs))) as p:
        records = [r for rs in p.map(job, jobs) for r in rs]
    base = {p: evaluate(lambda s, p=p: C.POLICIES[p](env=env, seed=s), seeds, env) for p in ("no_brake", "aeb", "r3", "follow")}
    (out / "learn.json").write_text(json.dumps({"args": vars(args), "env": env, "baselines": base,
                                                "records": records}, indent=1, default=float))
    tab = table(records, base)
    (out / "learn.md").write_text(tab + "\n")
    plot(records, base, Ns, ks, out / "learn.png")
    print(tab)
    from collections import Counter
    for N in Ns:
        for k in (min(ks), max(ks)):
            c = Counter(" | ".join(r["rules"]) for r in records if r["method"] == "rules" and r["N"] == N and r["k"] == k)
            print(f"N={N} k={k} rule lists:", c.most_common(4))


if __name__ == "__main__":
    main()
