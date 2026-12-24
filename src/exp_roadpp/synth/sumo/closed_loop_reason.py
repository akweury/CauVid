"""Closed-loop pilot: from causes to a countermeasure by reasoning on qualitative values (2026-12-24, user: rule-driven,
concept level first; values only as sign / relative / absolute magnitude - positive, zero, negative, larger, smaller -
never a learned number like 0.13).

Qualitative atoms per frame (categorical, -1 / 0 / +1; "zero" = within a fixed sensor resolution EPS, not learned):
  sign of each base quantity (ego.v, lead.v, gap), trend of each over the last W frames (down / flat / up), and the
  relation between the same property of two objects (rel.v = sign(ego.v - lead.v): slower / same / faster).
Pipeline (nothing about this task is given except the task preference "keep the set speed"):
  1. definition: the atom value that is pure for the collision moments (step 0 of closed_loop_chain, qualitative).
  2. danger: the trend that holds before it (`closed_loop_chain`: gap down), then the atom whose value determines
     that trend (same value -> same outcome, purity per value): the danger state the reasoner must avoid.
  3. controllability (probe drives: own actions -1 / 0 / +1 at random): a quantity is controllable if its trend follows
     the action's sign.
  4. effects: T[state][action] = distribution of the danger atom W frames later (probe drives).
  5. reasoning: in a danger state choose the action that most often leaves it; elsewhere forbid the actions that lead
     into it; among the allowed actions the one closest to the task preference.
  6. closed loop: the rule table drives the ego (action primitives: +1 m/s^2, 0, -3.5 m/s^2 as rules.R3's brake).

  python -m src.exp_roadpp.synth.sumo.closed_loop_reason [--learn 2 --drives 5 --eval 300]
"""
import argparse
from collections import Counter, defaultdict

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

EPS = {"ego.v": 0.05, "lead.v": 0.05, "gap": 0.05}     # sensor resolution: what counts as zero / equal
W = 5
ACTIONS = {-1: -C.R3["decel"], 0: 0.0, 1: 1.0}          # action primitives (m/s^2)
SYM = {-1: "-", 0: "0", 1: "+"}
NAMES = {"rel.v": {-1: "ego slower", 0: "same speed", 1: "ego faster"}}


def raw(frames):
    return np.array([[w["veh"]["ego"]["speed"], w["veh"]["lead"]["speed"], C.gap_of(w)] for w in frames])


def qual(R):
    """{atom: int array} of one episode's raw [T, 3] (ego.v, lead.v, gap)."""
    def sgn(x, e):
        return np.where(x > e, 1, np.where(x < -e, -1, 0))
    T = len(R)
    past = R[np.maximum(np.arange(T) - W, 0)]
    out = {}
    for j, q in enumerate(("ego.v", "lead.v", "gap")):
        out[f"{q}.sign"] = sgn(R[:, j], EPS[q])
        out[f"{q}.trend"] = sgn(R[:, j] - past[:, j], EPS[q])
    out["rel.v"] = sgn(R[:, 0] - R[:, 1], EPS["ego.v"])
    return out


def val(atom, v):
    if atom in NAMES:
        return NAMES[atom][v]
    return f"{atom} {'+' if v > 0 else '0' if v == 0 else '-'}"


# ------------------------------------------------------------------ 1 + 2: definition and danger
def definition(eps):
    """The (atom, value set) pure for the collision moments."""
    pos, neg = defaultdict(Counter), defaultdict(Counter)
    for Q, c in eps:
        for a, v in Q.items():
            for k, x in enumerate(v):
                (pos if k == c else neg)[a][int(x)] += 1
    best = None
    for a in pos:
        vals = set(pos[a])
        hit = sum(neg[a][x] for x in vals)
        pur = sum(pos[a].values()) / (sum(pos[a].values()) + hit)
        print(f"    {a:12s} at collisions {sorted(vals)}  purity {pur:.3f}")
        if best is None or pur > best[0]:
            best = (pur, a, vals)
    return best


def determiner(eps, target_atom, target_val, exclude):
    """The atom whose values best determine target_atom == target_val (mean purity over its values, weighted)."""
    rows = []
    for a in eps[0][0]:
        if a in exclude:
            continue
        tab = defaultdict(Counter)
        for Q, _ in eps:
            for x, y in zip(Q[a], Q[target_atom] == target_val):
                tab[int(x)][bool(y)] += 1
        n = sum(sum(c.values()) for c in tab.values())
        pur = sum(max(c.values()) for c in tab.values()) / n
        rows.append((pur, a, {x: c[True] / sum(c.values()) for x, c in sorted(tab.items())}))
    rows.sort(key=lambda r: -r[0])
    for pur, a, per in rows[:5]:
        print(f"    {a:12s} purity {pur:.3f}   P(target | value): " +
              ", ".join(f"{val(a, x)}: {p:.2f}" for x, p in per.items()))
    return rows[0]


# ------------------------------------------------------------------ 3 + 4: probe drives
class Probe(C.Cruise):
    """Own actions of random sign held for 1 s (the interventions); collisions end the drive."""
    name = "probe"

    def __init__(self, env=C.ENV, seed=0):
        super().__init__(env)
        self.rng = np.random.default_rng(seed + 991)
        self.a, self.until, self.log = 0, -1.0, []

    def act(self, frames):
        t = frames[-1]["t"]
        if t >= self.until:
            self.a, self.until = int(self.rng.integers(-1, 2)), t + 1.0
        self.log.append(self.a)
        return ACTIONS[self.a]


def probe_drives(n, seed0, env):
    out = []
    for s in range(seed0, seed0 + n):
        pol = Probe(env=env, seed=s)
        r = C.run_episode(s, pol, env=env, keep_frames=True)
        acts = np.array(pol.log + [0] * (len(r["frames"]) - len(pol.log)))
        out.append((qual(raw(r["frames"])), acts, r["collided"]))
    return out


def controllable(drives):
    res = {}
    for q in ("ego.v", "lead.v", "gap"):
        agree = n = 0
        for Q, A, _ in drives:
            for k in range(len(A) - W):
                if A[k] != 0 and (k == 0 or A[k] != A[k - 1]):       # the action just started
                    n += 1
                    agree += Q[f"{q}.trend"][k + W] == A[k]
        res[q] = agree / max(n, 1)
    return res


def effects(drives, atom):
    """T[state][action] -> Counter of the atom's value W frames later (the action held throughout)."""
    T = defaultdict(lambda: defaultdict(Counter))
    for Q, A, _ in drives:
        for k in range(len(A) - W):
            if (A[k:k + W + 1] == A[k]).all():
                T[int(Q[atom][k])][int(A[k])][int(Q[atom][k + W])] += 1
    return T


# ------------------------------------------------------------------ 5: reasoning
def reason(T, danger_vals, atom):
    """{state: (action, why)}: leave a danger state with the action that most often leaves it; elsewhere the allowed
    actions (P(next in danger) < 0.5), the task picks among them."""
    rules = {}
    for s in sorted(T):
        stats = {}
        for a, c in T[s].items():
            n = sum(c.values())
            stats[a] = (sum(c[x] for x in danger_vals) / n, n)
        if s in danger_vals:
            a = min(stats, key=lambda a: stats[a][0])
            rules[s] = ("only", [a], f"danger: {SYM[a]} leaves it in {1 - stats[a][0]:.2f} of {stats[a][1]}")
        else:
            ok = [a for a in stats if stats[a][0] < 0.5]
            bad = [a for a in stats if a not in ok]
            rules[s] = ("allowed", sorted(ok), "forbidden " + (", ".join(
                f"{SYM[a]} (into danger {stats[a][0]:.2f} of {stats[a][1]})" for a in bad) or "none"))
    return rules


class Reasoned(C.Cruise):
    """The rule table drives the ego; the task preference (keep v_set) picks among the allowed actions."""
    name = "reasoned"

    def __init__(self, rules, atom, env=C.ENV, seed=0):
        super().__init__(env)
        self.rules, self.atom, self.hist = rules, atom, []

    def act(self, frames):
        self.hist.append([frames[-1]["veh"]["ego"]["speed"], frames[-1]["veh"]["lead"]["speed"], C.gap_of(frames[-1])])
        s = int(qual(np.array(self.hist[-(W + 1):]))[self.atom][-1])
        v = frames[-1]["veh"]["ego"]["speed"]
        pref = self.cruise(v)
        kind, acts, _ = self.rules.get(s, ("allowed", [-1, 0, 1], ""))
        if kind == "only":
            return ACTIONS[acts[0]]
        want = 1 if pref > 1e-3 else -1 if pref < -1e-3 else 0
        if want in acts:
            return pref                     # the task's own (graded) cruise action
        return ACTIONS[min(acts, key=lambda a: abs(a - want))]


# ------------------------------------------------------------------ 7: replay the demos against the own rules
def replay(rules, atom, episodes, horizon_s=5.0):
    """Per demo frame: the rule's verdict on the demonstrator's action (its acceleration's sign): agree (allowed /
    the required action) or not; disagreement runs (consecutive frames) and what followed within horizon_s after the
    run started: a collision, a near miss (TTC < near_ttc), or nothing."""
    H = int(round(horizon_s / C.DT))
    out = {"frames": 0, "agree": 0, "runs": []}
    for r in episodes:
        fr = r["frames"]
        Q = qual(raw(fr))
        acc = np.array([w["veh"]["ego"]["acc"] for w in fr])
        a_demo = np.where(acc > 0.05, 1, np.where(acc < -0.05, -1, 0))
        ttc = np.array([C.ttc_of(w) for w in fr])
        coll = len(fr) - 1 if r["collided"] else None
        bad = np.zeros(len(fr), bool)
        kinds = [None] * len(fr)
        for k in range(len(fr)):
            kind, acts, _ = rules.get(int(Q[atom][k]), ("allowed", [-1, 0, 1], ""))
            ok = a_demo[k] in acts
            bad[k] = not ok
            kinds[k] = (val(atom, int(Q[atom][k])), SYM[int(a_demo[k])], " ".join(SYM[a] for a in acts))
        out["frames"] += len(fr)
        out["agree"] += int((~bad).sum())
        k = 0
        while k < len(fr):
            if not bad[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(fr) and bad[j + 1]:
                j += 1
            end = min(len(fr), k + H)
            follow = ("collision" if coll is not None and k <= coll < end else
                      "near miss" if (ttc[k:end] < C.ENV["near_ttc"]).any() else "nothing")
            out["runs"].append({"policy": r["policy"], "seed": r["seed"], "t": fr[k]["t"],
                                "dur": round((j - k + 1) * C.DT, 1), "kind": kinds[k], "follow": follow})
            k = j + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--learn", type=int, default=2, help="episodes per policy (no_brake, r3, aeb) to learn from")
    ap.add_argument("--drives", type=int, default=5)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--replay", type=int, default=50, help="demo videos per demonstrator replayed in step 7")
    args = ap.parse_args()
    env = C.ENV
    eps = []
    for p in ("no_brake", "r3", "aeb"):
        for s in range(10_000, 10_000 + args.learn):
            r = C.run_episode(s, C.POLICIES[p](seed=s), keep_frames=True)
            eps.append((qual(raw(r["frames"])), len(r["frames"]) - 1 if r["collided"] else None))
    print(f"learning episodes {len(eps)}, collisions {sum(c is not None for _, c in eps)}")
    print("\n1. definition (pure at the collision moments):")
    _, datom, dvals = definition(eps)
    print(f"  -> collision = {datom} in {sorted(dvals)}")
    q = datom.rsplit(".", 1)[0]                     # the defining quantity; its trend before the collisions
    before = Counter(int(Q[f"{q}.trend"][k]) for Q, c in eps if c is not None for k in range(max(c - 10, 0), c))
    tval, n_t = before.most_common(1)[0]
    print(f"\n2. danger: before the collisions {q}.trend = {tval} in {n_t / sum(before.values()):.2f} of the "
          f"10 frames; which atom (other quantities) determines it?")
    pur, atom, per = determiner(eps, f"{q}.trend", tval, exclude={a for a in eps[0][0] if a.startswith(q + ".")})
    danger = {x for x, p in per.items() if p >= 0.5}
    print(f"  -> danger state: {', '.join(val(atom, x) for x in danger)} (gap down there)")
    drives = probe_drives(args.drives, 20_000, env)
    print(f"\n3. controllability in {args.drives} probe drives (trend follows the action's sign):")
    ctl = controllable(drives)
    for q, f in ctl.items():
        print(f"    {q:8s} {f:.2f}" + ("  controllable" if f >= 0.9 else ""))
    print(f"\n4. effects: {atom} after {W} frames, per state and action")
    T = effects(drives, atom)
    for s in sorted(T):
        for a in sorted(T[s]):
            c = T[s][a]
            print(f"    {val(atom, s):11s} action {SYM[a]}: " + ", ".join(f"{val(atom, x)} {n}" for x, n in sorted(c.items())))
    print("\n5. reasoning -> rules")
    rules = reason(T, danger, atom)
    for s, (kind, acts, why) in rules.items():
        print(f"    if {val(atom, s):11s}: {'do ' if kind == 'only' else 'allowed '}{' '.join(SYM[a] for a in acts):6s} ({why})")
    print("\n7. replay the demos: the own rules vs the demonstrator's action")
    for p in ("no_brake", "r3", "aeb", "follow"):
        demos = [C.run_episode(s, C.POLICIES[p](seed=s), keep_frames=True)
                 for s in range(10_000, 10_000 + args.replay)]
        rp = replay(rules, atom, demos)
        runs = rp["runs"]
        fol = Counter(r["follow"] for r in runs)
        kinds = Counter((r["kind"][0], r["kind"][1]) for r in runs)
        coll_eps = sum(d["collided"] for d in demos)
        print(f"  {p:8s} {len(demos)} videos ({coll_eps} with a collision): agree in {rp['agree'] / rp['frames']:.3f} "
              f"of the frames; {len(runs)} disagreements (mean {np.mean([r['dur'] for r in runs]) if runs else 0:.1f} s)"
              f" -> within 5 s: collision {fol['collision']}, near miss {fol['near miss']}, nothing {fol['nothing']}")
        for (st, a), n in kinds.most_common(3):
            sub = [r for r in runs if (r["kind"][0], r["kind"][1]) == (st, a)]
            f = Counter(r["follow"] for r in sub)
            print(f"      state '{st}', demonstrator {a} (rule: {sub[0]['kind'][2]}): {n} "
                  f"[collision {f['collision']}, near miss {f['near miss']}, nothing {f['nothing']}]")
    print(f"\n6. closed loop, {args.eval} held-out seeds")
    for preset in ("easy", "hard"):
        e = dict(C.ENV, **C.PRESETS[preset])
        for name, mk in (("reasoned", lambda s: Reasoned(rules, atom, env=e, seed=s)),
                         ("r3", lambda s: C.TrueR3(env=e, seed=s)), ("aeb", lambda s: C.AEB(env=e, seed=s)),
                         ("follow", lambda s: C.Follow(env=e, seed=s))):
            rs = [C.run_episode(s, mk(s), env=e) for s in range(args.eval)]
            m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
            print(f"    {preset:4s} {name:9s} coll {m['collision']:.3f} near {m['near_miss']:.3f} "
                  f"unnec/min {m['unnecessary_per_min']:.2f} hard-brake s/min {m['hard_brake_s_per_min']:.2f} "
                  f"v {m['mean_speed']:.2f}")


if __name__ == "__main__":
    main()
