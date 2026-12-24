"""Closed-loop pilot, backward cause chain (2026-12-24, user): the model finds the definition of a collision itself, then
asks step by step which STATE always holds before / when the current condition starts.

Step 0 (definition, values): positives = the collision moments, negatives = every other frame. A value literal
`f <= theta` / `f >= theta` true at every positive and at no negative (the same value, the same outcome) is the
definition (theta midway to the nearest negative).
Steps >= 1 (states, no values; user 2026-12-24: "learn that the distance gets smaller, not TTC < 0.17; several frames,
not one"): per base quantity (ego.v, lead.v, lead.gap, lead.size) the trend over the last W frames: down / up / flat
(|change| <= eps). Derived quantities (TTC, headway, closing) are not used: they are functions of the base ones.
  step 1: positives = the K frames before each collision; which states hold at (nearly) all of them (necessary).
  step i >= 2: target = the state chosen at step i - 1; positives = the frame where the target's run that leads into
          the previous step's positives started (its onset); which other states hold there. The quantities already
          in the chain are banned. No state necessary (coverage < min_cov, even as an OR of two) -> the chain ends: the
          last state starts without a cause in this language (exogenous).
Coverage = share of positives where the state holds; lift = P(state | positive) / P(state | negative frames).
(First version, one frame back with value bounds: step 1 gave `ttc <= 0.17`, then crept along the headway.)

  python -m src.exp_roadpp.synth.sumo.closed_loop_chain [--seeds 300 --window 5 --before 10]
"""
import argparse
import itertools

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

BASE = ["ego.v", "lead.v", "lead.gap", "lead.size"]
EPS = {"ego.v": 0.05, "lead.v": 0.05, "lead.gap": 0.05, "lead.size": 0.01}
TRENDS = ("down", "up", "flat")
MIN_LIFT = 2.0      # a necessary state must also be informative: run 1 chose "ego.v flat" (coverage .99, lift 1.3: true
                    # almost everywhere) over "lead.gap down" (.95, lift 5.6)


def collect(policies, seeds):
    eps = []
    for p in policies:
        for s in seeds:
            r = C.run_episode(s, C.POLICIES[p](seed=s), keep_frames=True)
            X = np.array([[w["veh"]["ego"]["speed"], w["veh"]["lead"]["speed"], C.gap_of(w),
                           w["veh"]["lead"]["length"]] for w in r["frames"]])
            eps.append((X, len(X) - 1 if r["collided"] else None))
    return eps


def collect_probe(n, seed0):
    out = []
    for s in range(seed0, seed0 + n):
        r = C.run_episode(s, Probe(seed=s), keep_frames=True)
        X = np.array([[w["veh"]["ego"]["speed"], w["veh"]["lead"]["speed"], C.gap_of(w),
                       w["veh"]["lead"]["length"]] for w in r["frames"]])
        out.append((X, len(X) - 1 if r["collided"] else None))
    return out


def states(X, W):
    """{(quantity, trend): bool [T]} over the last W frames (the first frames: over what exists)."""
    T = len(X)
    past = X[np.maximum(np.arange(T) - W, 0)]
    d = X - past
    out = {}
    for j, q in enumerate(BASE):
        e = EPS[q]
        out[(q, "down")] = d[:, j] < -e
        out[(q, "up")] = d[:, j] > e
        out[(q, "flat")] = np.abs(d[:, j]) <= e
    return out


def name(s):
    if isinstance(s, list):
        return " OR ".join(name(x) for x in s)
    if s[0] == "&":
        return " & ".join(name(x) for x in s[1:])
    return f"{s[0]} {s[1]}"


def quantities(s):
    return {x[0] for x in s[1:]} if s[0] == "&" else {s[0]}


def add_conj(St_all, a, b):
    k = ("&", a, b)
    for St in St_all:
        if k not in St:
            St[k] = St[a] & St[b]
    return k


def step0(eps):
    pos = np.concatenate([X[[c]] for X, c in eps if c is not None])
    neg = np.concatenate([np.delete(X, [c], 0) if c is not None else X for X, c in eps])
    best = None
    for j, q in enumerate(BASE):
        for op in ("<=", ">="):
            th = pos[:, j].max() if op == "<=" else pos[:, j].min()
            hit = (neg[:, j] <= th) if op == "<=" else (neg[:, j] >= th)
            pur = len(pos) / (len(pos) + hit.sum())
            print(f"    {q} {op} {th:.2f}: necessary, purity {pur:.3f}, false hits {hit.sum()}")
            rest = neg[:, j][neg[:, j] > th] if op == "<=" else neg[:, j][neg[:, j] < th]
            if (best is None or pur > best[0]) and len(rest):
                nb = rest.min() if op == "<=" else rest.max()
                best = (pur, q, op, round((th + nb) / 2, 3))
    print(f"  -> definition: {best[1]} {best[2]} {best[3]} (purity {best[0]:.3f})")
    return best


def report(S_pos, S_neg, banned, min_cov, top=8):
    """S_pos / S_neg: {state: bool array over positives / negatives}."""
    rows = []
    for s in S_pos:
        if s[0] in banned:
            continue
        cov, pn = S_pos[s].mean(), S_neg[s].mean()
        rows.append((cov, cov / max(pn, 1e-6), s))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    for cov, lift, s in rows[:top]:
        print(f"    {name(s):22s} coverage {cov:.3f}  lift {lift:8.1f}")
    nec = [r for r in rows if r[0] >= min_cov and r[1] >= MIN_LIFT]     # necessary AND informative
    if nec:
        return max(nec, key=lambda r: r[1])[2]
    cands = [r[2] for r in rows[:12]]       # an OR of two states
    best = None
    for a, b in itertools.combinations(cands, 2):
        cov = (S_pos[a] | S_pos[b]).mean()
        lift = cov / max((S_neg[a] | S_neg[b]).mean(), 1e-6)
        if cov >= min_cov and lift >= MIN_LIFT and (best is None or lift > best[0]):
            best = (lift, [a, b], cov)
    if best:
        print(f"    OR: {name(best[1])} coverage {best[2]:.3f}  lift {best[0]:.1f}")
        return best[1]
    return None


def holds(St, s):
    return St[s] if not isinstance(s, list) else np.logical_or.reduce([St[x] for x in s])


# ------------------------------------------------------------------ cause tree (2026-12-24, user: keep every cause)
# An event can have several causes: per step every informative state (lift >= MIN_LIFT, >= MIN_SUPPORT of the target's
# onsets) is kept as an OR-alternative, over ALL onsets of the target (not only those that led to a collision: run 2
# of the chain dropped "ego.v up", 8-13% of the onsets of "lead.gap down", because no collision followed it); each
# alternative is expanded in turn (its quantity and its ancestors' banned). The tree is then checked in test drives.
MIN_SUPPORT = 0.02


def onsets(t):
    return np.flatnonzero(t[1:] & ~t[:-1]) + 1


def causes_of(target, St_all, banned):
    """[(state, coverage, lift, n)] of the target's onsets, the OR coverage, the number of onsets."""
    pos = {s: [] for s in St_all[0]}
    neg = {s: [] for s in St_all[0]}
    n = 0
    for St in St_all:
        t = St[target]
        on = onsets(t)
        stay = np.flatnonzero(~t[1:] & ~t[:-1])
        n += len(on)
        for s in St:
            pos[s].append(St[s][on])
            neg[s].append(St[s][stay])
    if n == 0:
        return [], 0.0, 0
    rows, union = [], None
    stats = {}
    for s in St_all[0]:
        if s[0] in banned or s[0] == "&" or s[1] == "flat":     # an onset is started by a change, not by "flat"
            continue
        p_, q_ = np.concatenate(pos[s]), np.concatenate(neg[s])
        stats[s] = (p_, p_.mean(), p_.mean() / max(q_.mean(), 1e-6))
    # 1) informative causes (lift >= MIN_LIFT); 2) (run 4, user: keep every cause, verify in the drives) changes that
    # explain onsets no cause so far explains, whatever their lift: a cause that acts only under some condition (the
    # ego speeding up starts the approach only near the lead's speed: lift 0.8) is kept as a candidate for the drives
    for s, (p_, cov, lift) in sorted(stats.items(), key=lambda kv: -kv[1][2]):
        if lift >= MIN_LIFT and cov >= MIN_SUPPORT and p_.sum() >= 2:
            rows.append((s, round(float(cov), 3), round(float(lift), 1), int(p_.sum())))
            union = p_ if union is None else union | p_
    while True:
        best = None
        for s, (p_, cov, lift) in stats.items():
            if any(r[0] == s for r in rows):
                continue
            new = (p_ & ~union).mean() if union is not None else cov
            if new >= MIN_SUPPORT and (best is None or new > best[1]):
                best = (s, new)
        if best is None:
            break
        p_, cov, lift = stats[best[0]]
        rows.append((best[0], round(float(cov), 3), round(float(lift), 1), int(p_.sum())))
        union = p_ if union is None else union | p_
    # conjunctions of two states of different quantities, for the onsets no single cause explains (run 3: "ego.v up"
    # alone has lift 0.8 - the ego also speeds up behind a faster lead -, "ego.v up & lead.v flat" is the cause)
    base = [k for k in St_all[0] if k[0] != "&" and k[0] not in banned]
    unexpl = ~union if union is not None else None
    for a, b in itertools.combinations(base, 2):
        if a[0] == b[0] or any(a == r[0] or b == r[0] for r in rows):
            continue
        p_ = np.concatenate([St[a][onsets(St[target])] & St[b][onsets(St[target])] for St in St_all])
        if p_.sum() < 2 or (unexpl is not None and (p_ & unexpl).sum() < 2):
            continue
        q_ = np.concatenate([(St[a] & St[b])[np.flatnonzero(~St[target][1:] & ~St[target][:-1])] for St in St_all])
        cov, lift = p_.mean(), p_.mean() / max(q_.mean(), 1e-6)
        if lift >= MIN_LIFT and cov >= MIN_SUPPORT:
            k = add_conj(St_all, a, b)
            rows.append((k, round(float(cov), 3), round(float(lift), 1), int(p_.sum())))
            union = p_ if union is None else union | p_
    rows.sort(key=lambda r: -r[1])
    return rows, (float(union.mean()) if union is not None else 0.0), n


def tree(target, St_all, banned, depth, max_depth, links, indent="  "):
    rows, cov_or, n = causes_of(target, St_all, banned)
    if not rows:
        print(f"{indent}{name(target)}: onsets {n}, no informative state -> exogenous here")
        return
    print(f"{indent}{name(target)} <= " + " OR ".join(f"[{name(s)}: cov {c}, lift {l}]" for s, c, l, _ in rows)
          + f"   (OR covers {cov_or:.3f} of {n} onsets)")
    for s, c, l, k in rows:
        links.append((s, target, c, l))
        if depth < max_depth:
            tree(s, St_all, banned | quantities(target) | quantities(s), depth + 1, max_depth, links, indent + "    ")


class Probe(C.Cruise):
    """Test drives: cruise, and at random moments an own action on the only controllable quantity (ego.v): speed up
    (+1 m/s^2) or slow down (-1.5 m/s^2) for 1.5 s - interventions on the ego's candidate causes."""
    name = "probe"

    def __init__(self, env=C.ENV, seed=0):
        super().__init__(env)
        self.rng = np.random.default_rng(seed + 77)
        self.next, self.until, self.a = 3.0, -1.0, 0.0

    def act(self, frames):
        t, v = frames[-1]["t"], frames[-1]["veh"]["ego"]["speed"]
        if t >= self.next:
            self.a = 1.0 if self.rng.random() < 0.5 else -1.5
            self.until, self.next = t + 1.5, t + self.rng.uniform(5.0, 9.0)
        if t < self.until:
            return self.a
        return self.cruise(v)


def verify(links, drives, W):
    """Per link cause -> effect: isolated onsets of the cause in the drives (no other candidate cause of the same
    effect at the onset, the effect not on yet) and how often the effect follows within 2 W frames; per effect: its
    onsets in the drives explained by none of its candidate causes."""
    St_all = [states(X, W) for X, _ in drives]
    for c, e, _, _ in links:
        for k in (c, e):
            if k[0] == "&":
                add_conj(St_all, k[1], k[2])
    by_eff = {}
    for c, e, _, _ in links:
        by_eff.setdefault(e, []).append(c)
    print(f"\n== verification in {len(drives)} test drives (probe: own speed-up / slow-down at random moments)")
    for c, e, cov, lift in links:
        others = [o for o in by_eff[e] if o != c]
        n_iso = n_fol = 0
        for St in St_all:
            for o in onsets(St[c]):
                if St[e][o] or any(St[x][o] for x in others):
                    continue
                n_iso += 1
                n_fol += bool(St[e][o + 1:o + 1 + 2 * W].any())
        verdict = ("untested (never alone)" if n_iso == 0 else "confirmed" if n_fol / n_iso >= 0.8 and n_iso >= 2
                   else "refuted" if n_fol / n_iso < 0.3 else "partial")
        print(f"  {name(c):16s} -> {name(e):16s}: alone {n_iso:3d}, effect followed {n_fol:3d}  {verdict}")
    for e, cs in by_eff.items():
        n = unexpl = 0
        for St in St_all:
            for o in onsets(St[e]):
                n += 1
                unexpl += not any(St[x][o] for x in cs)
        print(f"  onsets of {name(e):16s} in the drives: {n}, explained by none of [{', '.join(map(name, cs))}]: {unexpl}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--policies", default="no_brake,r3,aeb")
    ap.add_argument("--window", type=int, default=5, help="frames of a trend state (0.1 s each)")
    ap.add_argument("--before", type=int, default=10, help="step 1: the K frames before the collision")
    ap.add_argument("--min_cov", type=float, default=0.9)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--mode", default="tree", choices=["tree", "chain"])
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--drives", type=int, default=5, help="test drives for the verification")
    ap.add_argument("--drive_seed0", type=int, default=20_000)
    args = ap.parse_args()
    eps = collect(args.policies.split(","), range(args.seeds))
    print(f"episodes {len(eps)}, collisions {sum(c is not None for _, c in eps)}, window {args.window} frames")
    print("\n== step 0: the collision moment vs every other frame (values)")
    _, q0, op0, th0 = step0(eps)
    St = [states(X, args.window) for X, _ in eps]
    K = args.before
    # step 1: the K frames before each collision; negatives: frames not within K frames of a collision
    print(f"\n== step 1: which states hold in the {K} frames before the definition ({q0} {op0} {th0}) turns true")
    pos_ix = [np.arange(max(c - K, 0), c) if c is not None else np.array([], int) for _, c in eps]
    neg_ix = [np.arange(0, max(c - K, 0)) if c is not None else np.arange(len(X)) for X, c in eps]
    S_pos = {s: np.concatenate([St[e][s][pos_ix[e]] for e in range(len(eps))]) for s in St[0]}
    S_neg = {s: np.concatenate([St[e][s][neg_ix[e]] for e in range(len(eps))]) for s in St[0]}
    chosen = report(S_pos, S_neg, banned=set(), min_cov=args.min_cov)
    if args.mode == "tree":
        first = [s for s in S_pos if S_pos[s].mean() >= MIN_SUPPORT
                 and S_pos[s].mean() / max(S_neg[s].mean(), 1e-6) >= MIN_LIFT]
        print(f"\n== cause tree (every informative cause kept; depth {args.depth})")
        links = []
        for s in first:
            links.append((s, ("collision", ""), float(S_pos[s].mean()), 0.0))
            tree(s, St, quantities(s), 1, args.depth, links)
        drives = [(X, c) for X, c in collect_probe(args.drives, args.drive_seed0)]
        verify([l for l in links if l[1][0] != "collision"], drives, args.window)
        return
    chain = [f"{q0} {op0} {th0}"]
    anchors = [c - 1 if c is not None else None for _, c in eps]     # a frame inside the positives per collision
    banned = set()
    for k in range(2, args.steps + 1):
        if chosen is None:
            print("  -> no necessary state: the chain ends")
            break
        chain.append(name(chosen))
        banned |= {x[0] for x in (chosen if isinstance(chosen, list) else [chosen])}
        print(f"\n== step {k}: what holds when [{name(chosen)}] starts (the run leading to the step-{k - 1} positives)")
        on_ix, new_anchor = [], []
        for e, (X, c) in enumerate(eps):
            a = anchors[e]
            t = holds(St[e], chosen)
            if a is None or not t[a]:
                on_ix.append(np.array([], int)), new_anchor.append(None)
                continue
            o = a
            while o > 0 and t[o - 1]:
                o -= 1
            on_ix.append(np.array([o])), new_anchor.append(o)
        n = sum(len(i) for i in on_ix)
        print(f"  onsets found: {n} (of {sum(a is not None for a in anchors)})")
        neg2 = [np.flatnonzero(~holds(St[e], chosen)) for e in range(len(eps))]
        S_pos = {s: np.concatenate([St[e][s][on_ix[e]] for e in range(len(eps))]) for s in St[0]}
        S_neg = {s: np.concatenate([St[e][s][neg2[e]] for e in range(len(eps))]) for s in St[0]}
        anchors = new_anchor
        chosen = report(S_pos, S_neg, banned, args.min_cov)
    if chosen is not None and len(chain) <= args.steps:
        chain.append(name(chosen))
    print("\nchain: collision <= " + " <= ".join(chain))


if __name__ == "__main__":
    main()
