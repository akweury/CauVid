"""Closed-loop pilot with several objects (2026-12-24, user: oncoming traffic added, the rest unchanged): the three-goal
pipeline of `closed_loop_goals` over every object, without telling the model which car is "the lead".

Per object o (every vehicle but the ego), qualitative atoms (no learned numbers):
  d.sign   box distance to the ego: apart / touching (the collision definition is searched over it)
  lat      lateral relation: the boxes overlap sideways (in my lane) / beside
  ahead    in front of / behind the ego (along its heading)
  rv       sign(ego.v - o.v along the ego's heading): ego slower / same / faster
  ra       sign(ego.a - o.a along the heading): the approach shrinks / is constant / grows
  o.trend  o's own speed: down / flat / up
Ego atoms: sp (at the highest speed seen / below).
1. fast / slow as in closed_loop_goals. 2. collision: the atom value pure for the collision frames (over all objects),
then per object state (lat, ahead, rv, ra) whether its entries were ever followed by a collision with THAT object
within 5 s: unsafe states. 3. probe drives (random absolute / relative actions; the relative ones refer to the nearest
object); effects per object state; allowed = never into an unsafe state of that object; the ego's action = the
intersection over the objects, the relative actions referring to the most constrained object; the most speed gained.
--no_lat: the ablation without the lateral relation (can the model still tell the cause from the oncoming cars?).

  python -m src.exp_roadpp.synth.sumo.closed_loop_objects [--preset easy_onc --learn 2 --drives 5 --eval 300]
"""
import argparse
import itertools
import math
from collections import Counter, defaultdict

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

EPS_V, EPS_A, W, H = 0.05, 0.05, 5, 50
ABS = ["brake", "hold", "up"]
REL = ["rel_brake", "rel_up"]
ACTS = ABS + REL
NM = {"lat": {1: "in my lane", 0: "beside"}, "ahead": {1: "ahead", -1: "behind", 0: "level"},
      "rv": {-1: "ego slower", 0: "same speed", 1: "ego faster"},
      "ra": {-1: "approach shrinks", 0: "approach constant", 1: "approach grows"},
      "ot": {-1: "it slows", 0: "it steady", 1: "it speeds up"}, "sp": {1: "fast", 0: "slow"}}


def sgn(x, e):
    return np.where(x > e, 1, np.where(x < -e, -1, 0))


def heading(angle):
    a = math.radians(angle)
    return math.sin(a), math.cos(a)


def object_tracks(frames):
    """{id: dict of arrays over the frames where it is present} + the ego's arrays."""
    T = len(frames)
    ego = {k: np.array([w["veh"]["ego"][k] for w in frames]) for k in ("x", "y", "speed", "angle", "length", "width")}
    ids = sorted({i for w in frames for i in w["veh"] if i != "ego"})
    objs = {}
    for i in ids:
        ks = [k for k in range(T) if i in frames[k]["veh"]]
        o = {k: np.array([frames[j]["veh"][i][k] for j in ks]) for k in ("x", "y", "speed", "angle", "length", "width")}
        o["idx"] = np.array(ks)
        objs[i] = o
    return ego, objs


def rate(v, idx):
    """Mean change per second over the last W frames (by frame index)."""
    out = np.zeros(len(v))
    for j in range(len(v)):
        j0 = max(0, j - W)
        out[j] = (v[j] - v[j0]) / max((idx[j] - idx[j0]) * C.DT, C.DT)
    return out


def object_atoms(ego, o, v_top):
    """Per frame of o's presence: dict of atom arrays + the box distance."""
    idx = o["idx"]
    ex, ey, ev, ea = ego["x"][idx], ego["y"][idx], ego["speed"][idx], ego["angle"][idx]
    hx, hy = np.sin(np.radians(ea)), np.cos(np.radians(ea))
    rel_long = (o["x"] - ex) * hx + (o["y"] - ey) * hy
    rel_lat = -(o["x"] - ex) * hy + (o["y"] - ey) * hx
    dx = np.abs(rel_long) - (ego["length"][idx] + o["length"]) / 2
    dy = np.abs(rel_lat) - (ego["width"][idx] + o["width"]) / 2
    d = np.maximum(dx, dy)
    v_par = o["speed"] * np.cos(np.radians(o["angle"] - ea))
    a_e, a_o = rate(ev, idx), rate(v_par, idx)
    return {"d": sgn(d, 0.0).clip(0, 1), "lat": (dy <= 0).astype(int), "ahead": sgn(rel_long, 0.0),
            "rv": sgn(ev - v_par, EPS_V), "ra": sgn(a_e - a_o, EPS_A), "ot": sgn(rate(o["speed"], idx), EPS_A),
            "sp": (ev >= v_top - EPS_V).astype(int), "a_par": a_o, "dist": d}


def key(A, j, no_lat):
    k = (int(A["ahead"][j]), int(A["rv"][j]), int(A["ra"][j]))
    return k if no_lat else (int(A["lat"][j]),) + k


def kname(k, no_lat):
    names = ["ahead", "rv", "ra"] if no_lat else ["lat", "ahead", "rv", "ra"]
    return ", ".join(NM[n][v] for n, v in zip(names, k))


def accel_of(act, a_ref):
    return {"brake": -C.R3["decel"], "hold": 0.0, "up": 1.0,
            "rel_brake": min(a_ref - EPS_A, 0.0), "rel_up": max(a_ref, 0.0)}[act]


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
        a_ref = 0.0
        if self.act_ in REL:            # the nearest object
            ego, objs = object_tracks(self.fr[-(W + 1):])
            best = None
            for i, o in objs.items():
                if o["idx"][-1] != len(self.fr[-(W + 1):]) - 1:
                    continue
                A = object_atoms(ego, o, 1e9)
                if best is None or A["dist"][-1] < best[0]:
                    best = (A["dist"][-1], A["a_par"][-1])
            a_ref = best[1] if best else 0.0
        return accel_of(self.act_, a_ref)


class Policy(C.Cruise):
    name = "objects"

    def __init__(self, table, gain, v_top, no_lat, env=C.ENV, seed=0):
        super().__init__(env)
        self.table, self.gain, self.v_top, self.no_lat, self.fr = table, gain, v_top, no_lat, []

    def act(self, frames):
        self.fr.append(frames[-1])
        win = self.fr[-(W + 1):]
        ego, objs = object_tracks(win)
        allowed, crit = set(ACTS), None
        for i, o in objs.items():
            if o["idx"][-1] != len(win) - 1:
                continue
            A = object_atoms(ego, o, self.v_top)
            k = key(A, -1, self.no_lat)
            al = self.table.get(k)
            if al is None:
                continue
            if set(al) != set(ACTS) and (crit is None or len(al) < len(crit[0])):
                crit = (al, A["a_par"][-1], k)
            allowed &= set(al)
        sp = 1 if ego["speed"][-1] >= self.v_top - EPS_V else 0
        if crit is None:                # no constraint: the ego's own preference (the most speed gained)
            cands = [a for a in ABS if a in allowed] or ["hold"]
            a = max(cands, key=lambda a: self.gain.get((sp, a), 0.0))
            return accel_of(a, 0.0)
        cands = [a for a in ACTS if a in allowed] or ["brake"]
        a = max(cands, key=lambda a: self.gain.get((sp, a), 0.0))
        return accel_of(a, crit[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="easy_onc")
    ap.add_argument("--learn", type=int, default=2)
    ap.add_argument("--drives", type=int, default=5)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--no_lat", action="store_true")
    args = ap.parse_args()
    env = dict(C.ENV, **C.PRESETS[args.preset])
    demos = [C.run_episode(s, C.POLICIES[p](env=env, seed=s), env=env, keep_frames=True)
             for p in ("no_brake", "r3", "aeb") for s in range(10_000, 10_000 + args.learn)]
    v_top = max(w["veh"]["ego"]["speed"] for r in demos for w in r["frames"])
    n_obj = Counter(len(w["veh"]) - 1 for r in demos for w in r["frames"])
    print(f"demos {len(demos)} ({sum(r['collided'] for r in demos)} with a collision); objects per frame "
          f"{dict(sorted(n_obj.items()))}; no_lat {args.no_lat}")

    # ---- 2. collision: definition over all objects
    print("\n2a. collision: which object atom value is pure for the collision frames (over every object)?")
    tab = defaultdict(lambda: defaultdict(Counter))
    per_demo = []
    for r in demos:
        ego, objs = object_tracks(r["frames"])
        cf = len(r["frames"]) - 1 if r["collided"] else None
        At = {i: object_atoms(ego, o, v_top) for i, o in objs.items()}
        per_demo.append((r, objs, At, cf))
        for i, A in At.items():
            for name in ("d", "lat", "ahead", "rv", "ra"):
                for j, fidx in enumerate(objs[i]["idx"]):
                    tab[name][int(A[name][j])][fidx == cf] += 1
    for name, t in tab.items():
        for v, c in sorted(t.items()):
            if c[True]:
                print(f"    {name:6s} = {v:2d}: collision frames {c[True]}, other (frame, object) pairs {c[False]}"
                      + ("   <- pure: the definition" if c[False] == 0 else ""))
    # ---- 2b. unsafe object states
    print("\n2b. object states whose entries were followed by a collision with that object within 5 s")
    entries = defaultdict(Counter)
    for r, objs, At, cf in per_demo:
        for i, A in At.items():
            idx = objs[i]["idx"]
            hit = cf is not None and int(A["d"][-1]) == 0 and idx[-1] == cf      # this object was hit
            for j in range(1, len(idx)):
                k, kp = key(A, j, args.no_lat), key(A, j - 1, args.no_lat)
                if k != kp:
                    entries[k][bool(hit and idx[j] <= cf < idx[j] + H)] += 1
    unsafe = set()
    for k, c in sorted(entries.items()):
        if c[True]:
            unsafe.add(k)
        print(f"    ({kname(k, args.no_lat):58s}) entries {sum(c.values()):4d}, collision followed {c[True]}"
              + ("  UNSAFE" if c[True] else ""))

    # ---- 3. probe drives: effects per object state
    print(f"\n3. {args.drives} probe drives, random actions {ACTS} held 1 s")
    eff = defaultdict(lambda: defaultdict(list))
    gain = defaultdict(list)
    for s in range(20_000, 20_000 + args.drives):
        pol = Probe(env=env, seed=s)
        r = C.run_episode(s, pol, env=env, keep_frames=True)
        ego, objs = object_tracks(r["frames"])
        Lg = pol.log
        sp = (ego["speed"] >= v_top - EPS_V).astype(int)
        for k in range(len(Lg) - W):
            if all(x == Lg[k] for x in Lg[k:k + W + 1]):
                gain[(int(sp[k]), Lg[k])].append(ego["speed"][k + W] - ego["speed"][k])
        for i, o in objs.items():
            A = object_atoms(ego, o, v_top)
            idx = o["idx"]
            pos = {f: j for j, f in enumerate(idx)}
            for j, f in enumerate(idx):
                if f + W >= len(Lg) or f + W not in pos or not all(x == Lg[f] for x in Lg[f:f + W + 1]):
                    continue
                eff[key(A, j, args.no_lat)][Lg[f]].append(key(A, pos[f + W], args.no_lat) in unsafe)
    gain = {k: float(np.mean(v)) for k, v in gain.items()}
    table = {}
    for k in sorted(eff):
        st = {a: (float(np.mean(L)), len(L)) for a, L in eff[k].items()}
        ok = [a for a in st if st[a][0] == 0] or [min(st, key=lambda a: st[a][0])]
        table[k] = ok
        if set(ok) != set(st):
            print(f"    ({kname(k, args.no_lat):58s}) allowed {ok}  ("
                  + "; ".join(f"{a}: into unsafe {st[a][0]:.2f} of {st[a][1]}" for a in st if a not in ok) + ")")
    n_free = sum(set(v) == set(eff[k]) for k, v in table.items())
    print(f"    ... {n_free} other object states: every observed action allowed")
    print(f"\n4. closed loop, {args.eval} held-out seeds")
    for preset in sorted({args.preset, args.preset.replace("easy", "hard")}):
        e = dict(C.ENV, **C.PRESETS[preset])
        for name, mk in (("objects (learned)", lambda s: Policy(table, gain, v_top, args.no_lat, env=e)),
                         ("r3", lambda s: C.TrueR3(env=e, seed=s)), ("aeb", lambda s: C.AEB(env=e, seed=s)),
                         ("follow", lambda s: C.Follow(env=e, seed=s))):
            rs = [C.run_episode(s, mk(s), env=e) for s in range(args.eval)]
            m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
            print(f"    {preset:8s} {name:18s} coll {m['collision']:.3f} near {m['near_miss']:.3f} "
                  f"brakes/min {m['brakes_per_min']:.2f} unnec/min {m['unnecessary_per_min']:.2f} v {m['mean_speed']:.2f}")


if __name__ == "__main__":
    main()
