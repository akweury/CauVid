"""Closed-loop pilot: two goals learned in order (2026-12-24, user): what is fast / slow, what is a collision, then what
is fast AND never collides. Qualitative atoms only (no learned time / distance numbers):
  rv  relative speed      sign(ego.v - lead.v): ego slower / same / faster
  ra  relative accel      sign(ego.a - lead.a): the approach shrinks / is constant / grows
  sp  absolute speed      ego.v at the highest speed seen in the demos / below it
(accelerations from the speed tracks, 5-frame mean; "same" / "constant" / "at" = within a fixed resolution EPS).

1. fast / slow: the outcome is the progress per frame; the atom value pure for the frames of the highest progress is the
   definition (fast); then what starts and what ends "slow" (the trends at its onsets / ends).
2. collision: the definition (gap negative, `closed_loop_reason.definition`), then per state (rv, ra) whether its
   entries were ever followed by a collision / near miss within 5 s (same value -> same outcome): unsafe states.
3. both: probe drives with random actions from the action set (absolute: brake -3.5, hold, speed up +1; relative:
   "decelerate more than the lead", "speed up like the lead"), held 1 s; effects per (state, action). Reasoning: allowed
   = the actions never seen to enter an unsafe state from this state (else the least often); among them the one that
   gains the most speed (to leave / avoid "slow"). Closed loop on held-out seeds.

  python -m src.exp_roadpp.synth.sumo.closed_loop_goals [--learn 2 --drives 5 --eval 300]
"""
import argparse
import itertools
from collections import Counter, defaultdict

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C
from src.exp_roadpp.synth.sumo import closed_loop_reason as R

EPS_V, EPS_A, W, H = 0.05, 0.05, 5, 50
ACTS = ["brake", "hold", "up", "rel_brake", "rel_up"]
RV = {-1: "slower", 0: "same speed", 1: "faster"}
RA = {-1: "approach shrinks", 0: "approach constant", 1: "approach grows"}
SP = {1: "fast", 0: "slow"}


def sgn(x, e):
    return np.where(x > e, 1, np.where(x < -e, -1, 0))


def tracks(frames):
    v = np.array([[w["veh"]["ego"]["speed"], w["veh"]["lead"]["speed"]] for w in frames])
    past = v[np.maximum(np.arange(len(v)) - W, 0)]
    n = np.maximum(np.minimum(np.arange(len(v)), W), 1)[:, None]
    return v, (v - past) / (n * C.DT)


def atoms(frames, v_top):
    v, a = tracks(frames)
    return {"rv": sgn(v[:, 0] - v[:, 1], EPS_V), "ra": sgn(a[:, 0] - a[:, 1], EPS_A),
            "sp": (v[:, 0] >= v_top - EPS_V).astype(int), "ego.trend": sgn(a[:, 0], EPS_A),
            "lead.trend": sgn(a[:, 1], EPS_A)}, v, a


def accel_of(act, v, a, cruise):
    """The acceleration of an action given the ego speed v and the lead's acceleration a_lead (relative actions)."""
    if act == "brake":
        return -C.R3["decel"]
    if act == "hold":
        return 0.0
    if act == "up":
        return 1.0
    if act == "rel_brake":
        return min(a - EPS_A, 0.0)
    if act == "rel_up":
        return max(a, 0.0)
    return cruise


class Probe(C.Cruise):
    name = "probe"

    def __init__(self, env=C.ENV, seed=0):
        super().__init__(env)
        self.rng = np.random.default_rng(seed + 4242)
        self.act_, self.until, self.log, self.fr = "hold", -1.0, [], []

    def act(self, frames):
        self.fr.append(frames[-1])
        t = frames[-1]["t"]
        if t >= self.until:
            self.act_, self.until = ACTS[int(self.rng.integers(len(ACTS)))], t + 1.0
        self.log.append(self.act_)
        _, a = tracks(self.fr[-(W + 1):])
        return accel_of(self.act_, frames[-1]["veh"]["ego"]["speed"], a[-1, 1], 0.0)


class Goals(C.Cruise):
    name = "goals"

    def __init__(self, policy, v_top, env=C.ENV, seed=0):
        super().__init__(env)
        self.policy, self.v_top, self.fr = policy, v_top, []

    def act(self, frames):
        self.fr.append(frames[-1])
        Q, v, a = atoms(self.fr[-(W + 2):], self.v_top)
        s = (int(Q["rv"][-1]), int(Q["ra"][-1]), int(Q["sp"][-1]), int(Q["lead.trend"][-1]))
        act = self.policy.get(s, "brake")           # an unseen state: the safest known action
        return accel_of(act, v[-1, 0], a[-1, 1], 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--learn", type=int, default=2)
    ap.add_argument("--drives", type=int, default=5)
    ap.add_argument("--eval", type=int, default=300)
    args = ap.parse_args()
    demos = [C.run_episode(s, C.POLICIES[p](seed=s), keep_frames=True)
             for p in ("no_brake", "r3", "aeb") for s in range(10_000, 10_000 + args.learn)]
    v_top = max(w["veh"]["ego"]["speed"] for r in demos for w in r["frames"])
    print(f"demos {len(demos)} ({sum(r['collided'] for r in demos)} with a collision)")

    # ---- 1. fast / slow
    print("\n1. fast / slow: progress per frame; which atom value is pure for the frames of the highest progress?")
    rows = []
    for r in demos:
        Q, v, _ = atoms(r["frames"], v_top)
        prog = v[:, 0] * C.DT
        top = prog >= prog.max() - EPS_V * C.DT
        rows.append((Q, top))
    for name in ("sp", "ego.trend", "rv", "ra"):
        tab = defaultdict(Counter)
        for Q, top in rows:
            for x, y in zip(Q[name], top):
                tab[int(x)][bool(y)] += 1
        pur = sum(max(c.values()) for c in tab.values()) / sum(sum(c.values()) for c in tab.values())
        print(f"    {name:10s} purity {pur:.3f}  " + ", ".join(f"{x}: top {c[True]} / other {c[False]}" for x, c in sorted(tab.items())))
    print(f"  -> fast = ego.v at the highest speed seen ({v_top:.1f} m/s), slow = below it")
    starts, ends = Counter(), Counter()
    for Q, _ in rows:
        sp = Q["sp"]
        for k in range(1, len(sp)):
            if sp[k - 1] == 1 and sp[k] == 0:
                starts[int(Q["ego.trend"][k])] += 1
            if sp[k - 1] == 0 and sp[k] == 1:
                ends[int(Q["ego.trend"][k])] += 1
    tr = {-1: "ego slows down", 0: "ego steady", 1: "ego speeds up"}
    print("  slow starts when: " + ", ".join(f"{tr[x]} {n}" for x, n in starts.most_common()))
    print("  slow ends when:   " + ", ".join(f"{tr[x]} {n}" for x, n in ends.most_common()) +
          "  -> slow is caused and ended by the own speed (controllable)")

    # ---- 2. collision
    print("\n2. collision")
    eps = [(R.qual(R.raw(r["frames"])), len(r["frames"]) - 1 if r["collided"] else None) for r in demos]
    _, datom, dvals = R.definition(eps)
    print(f"  -> collision = {datom} in {sorted(dvals)}")
    entries = defaultdict(Counter)
    for r in demos:
        Q, _, _ = atoms(r["frames"], v_top)
        fr = r["frames"]
        ttc = np.array([C.ttc_of(w) for w in fr])
        coll = len(fr) - 1 if r["collided"] else None
        st = list(zip(Q["rv"], Q["ra"]))
        for k in range(1, len(fr)):
            if st[k] != st[k - 1]:
                end = min(len(fr), k + H)
                d = (coll is not None and k <= coll < end) or bool((ttc[k:end] < C.ENV["near_ttc"]).any())
                entries[(int(st[k][0]), int(st[k][1]))][d] += 1
    unsafe = set()
    for s, c in sorted(entries.items()):
        flag = c[True] > 0
        if flag:
            unsafe.add(s)
        print(f"    entering ({RV[s[0]]:10s}, {RA[s[1]]:17s}): danger followed {c[True]:3d} / {sum(c.values()):4d}"
              + ("  UNSAFE" if flag else ""))

    # ---- 3. both: effects of the actions, reasoning
    print(f"\n3. both: {args.drives} probe drives, random actions from {ACTS} held 1 s")
    eff = defaultdict(lambda: defaultdict(list))
    for s in range(20_000, 20_000 + args.drives):
        pol = Probe(seed=s)
        r = C.run_episode(s, pol, keep_frames=True)
        Q, v, _ = atoms(r["frames"], v_top)
        A = pol.log
        for k in range(len(A) - W):
            if all(x == A[k] for x in A[k:k + W + 1]):
                st = (int(Q["rv"][k]), int(Q["ra"][k]), int(Q["sp"][k]), int(Q["lead.trend"][k]))
                nxt = (int(Q["rv"][k + W]), int(Q["ra"][k + W]))
                eff[st][A[k]].append((nxt in unsafe, v[k + W, 0] - v[k, 0], int(Q["sp"][k + W])))
    # the state (rv, ra, sp, lead trend); sparse states back off to coarser ones (dropping lead trend, then sp, then
    # ra): a level is used if it has an action observed safe (never into an unsafe state) in it
    levels = [lambda st: st, lambda st: st[:3], lambda st: st[:2], lambda st: st[:1]]
    pooled = [defaultdict(lambda: defaultdict(list)) for _ in levels]
    for st, d in eff.items():
        for li, f in enumerate(levels):
            for a, L in d.items():
                pooled[li][f(st)][a] += L
    LT = {-1: "lead slowing", 0: "lead steady", 1: "lead speeding up"}
    policy = {}
    print("  per state: allowed = never into an unsafe state; chosen = the most speed gained (backs off if sparse)")
    for st in sorted({k for k in itertools.product((-1, 0, 1), (-1, 0, 1), (0, 1), (-1, 0, 1))}):
        for li, f in enumerate(levels):
            d = pooled[li].get(f(st))
            if not d:
                continue
            stats = {a: (np.mean([x[0] for x in L]), np.mean([x[1] for x in L]), len(L)) for a, L in d.items()}
            safe = [a for a in stats if stats[a][0] == 0]
            if safe or li == len(levels) - 1:
                safe = safe or [min(stats, key=lambda a: stats[a][0])]
                best = max(safe, key=lambda a: stats[a][1])
                policy[st] = best
                if st in eff:
                    print(f"    ({RV[st[0]]:10s}, {RA[st[1]]:17s}, {SP[st[2]]}, {LT[st[3]]:16s}) level {li}: "
                          f"allowed {safe} -> {best}")
                break
    print(f"\n4. closed loop, {args.eval} held-out seeds")
    for preset in ("easy", "hard"):
        env = dict(C.ENV, **C.PRESETS[preset])
        for name, mk in (("goals (learned)", lambda s: Goals(policy, v_top, env=env)),
                         ("r3", lambda s: C.TrueR3(env=env, seed=s)), ("aeb", lambda s: C.AEB(env=env, seed=s)),
                         ("follow", lambda s: C.Follow(env=env, seed=s))):
            rs = [C.run_episode(s, mk(s), env=env) for s in range(args.eval)]
            m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
            print(f"    {preset:4s} {name:16s} coll {m['collision']:.3f} near {m['near_miss']:.3f} "
                  f"unnec/min {m['unnecessary_per_min']:.2f} hard s/min {m['hard_brake_s_per_min']:.2f} v {m['mean_speed']:.2f}")


if __name__ == "__main__":
    main()
