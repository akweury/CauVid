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
1. fast / slow as in closed_loop_goals. 2. collision: the atom value pure for the collision frames (over all objects).
Unsafe object states (lat, ahead, rv, ra): entries followed by a collision with THAT object within 5 s (demos + the
model's own probe drives), or states in which the definition is approached on every axis (box distance 0 = the gaps
along and across the ego heading both closed; the state is unsafe when each gap is closed or shrinking in >= 90% of its
frames; uses every frame, not only the few collisions). 3. probe drives (random absolute / relative actions; the
relative ones refer to the nearest object) give observed transitions between object states; qualitative planning on
them: expected 0.5 s steps to a safe state; allowed = the actions with the fewest steps (rarely seen actions backed off
to the state without ra). The ego's action = the intersection over the objects; goal preference: end fast, when fast
the least change, when slow the most gain.
blk (2026-12-25, platoon env): some other object overlaps my lane between me and it (existential relation); the atom
values that hold through the run-up to every collision (with the hit object, >= PURE of the frames) are necessary
conditions an unsafe state must satisfy; and an action is ruled out only if clearly (> 2 SE) and not only rarely
(> 1 - PURE) worse than the best one.
v2 (2026-12-25) after the first server grid: v1 learned unsafe states only from the 0-3 demo collisions and allowed
"any action that never entered an unsafe state", so it escaped into unlabelled sub-states (speeding up) -> .17-.34
collisions on average.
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
DT_DECIDE = 0.1
EXTRA = 5           # at most this many targeted test drives for under-observed unsafe states
MIN_OBS = 3         # fewer observations of an action in a state -> back off to the coarser state
PURE = 0.9          # "always" with tracking noise: the state makes the distance decrease in >= 90% of its frames
ABS = ["brake", "hold", "up"]
REL = ["rel_brake", "rel_up"]
ACTS = ABS + REL
NM = {"lat": {1: "in my lane", 0: "beside"}, "blk": {1: "another car in between", 0: "nothing in between"}, "ahead": {1: "ahead", -1: "behind", 0: "level"},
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
            "sp": (ev >= v_top - EPS_V).astype(int), "a_par": a_o, "dist": d, "gx": dx, "gy": dy,
            "long": rel_long, "dv": ev - v_par}


def all_atoms(ego, objs, v_top):
    """object_atoms for every object + blk: some OTHER object overlaps my lane between me and it (an existential
    relation over the objects, no ranking)."""
    At = {i: object_atoms(ego, o, v_top) for i, o in objs.items()}
    inlane = defaultdict(list)                     # frame -> longitudinal positions of objects ahead in my lane
    for i, A in At.items():
        for j, f in enumerate(objs[i]["idx"]):
            if A["lat"][j] == 1 and A["long"][j] > 0:
                inlane[f].append((A["long"][j], i))
    for i, A in At.items():
        A["blk"] = np.array([int(any(i2 != i and 0 < l2 < A["long"][j] for l2, i2 in inlane[f]))
                             for j, f in enumerate(objs[i]["idx"])])
    return At


def key(A, j, no_lat):
    k = (int(A["blk"][j]), int(A["ahead"][j]), int(A["rv"][j]), int(A["ra"][j]))
    return k if no_lat else (int(A["lat"][j]),) + k


NAMES = ["lat", "blk", "ahead", "rv", "ra"]


def kname(k, no_lat):
    names = NAMES[1:] if no_lat else NAMES
    return ", ".join(NM[n][v] for n, v in zip(names, k))


def accel_of(act, a_ref):
    return {"brake": -C.R3["decel"], "hold": 0.0, "up": 1.0,
            "rel_brake": min(a_ref - EPS_A, 0.0), "rel_up": max(a_ref, 0.0)}[act]


class Probe(C.Cruise):
    name = "probe"

    def __init__(self, env=C.ENV, seed=0, seek=None):
        """seek = (unsafe states, no_lat, v_top, eff): a targeted test drive. Drive towards the goal (fast); while some
        object is in an unsafe state, try the action least observed there so far (held 1 s)."""
        super().__init__(env)
        self.rng = np.random.default_rng(seed + 4242)
        self.act_, self.until, self.log, self.fr, self.seek = "hold", -1.0, [], [], seek

    def _in_unsafe(self):
        unsafe, no_lat, v_top, _ = self.seek
        win = self.fr[-(W + 1):]
        ego, objs = object_tracks(win)
        At = all_atoms(ego, objs, v_top)
        for i, o in objs.items():
            if o["idx"][-1] == len(win) - 1:
                k = key(At[i], -1, no_lat)
                if k in unsafe:
                    return k
        return None

    def act(self, frames):
        self.fr.append(frames[-1])
        t = frames[-1]["t"]
        k = self._in_unsafe() if self.seek is not None and t >= self.until else None
        if self.seek is not None and t >= self.until and k is None:
            self.act_ = "up" if frames[-1]["veh"]["ego"]["speed"] < self.seek[2] - EPS_V else "hold"
            self.until = t + DT_DECIDE
        elif k is not None:
            seen = self.seek[3].get(k, {})
            self.act_ = min(ACTS, key=lambda a: (len(seen.get(a, [])), self.rng.random()))
            self.until = t + 1.0
        elif t >= self.until:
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

    def __init__(self, table, gain, v_top, no_lat, env=C.ENV, seed=0, reasons=None):
        super().__init__(env)
        self.table, self.gain, self.v_top, self.no_lat, self.fr = table, gain, v_top, no_lat, []
        self.reasons, self.why, self._last = reasons, [], None      # reasons: {state: text}; why: decision log

    def _explain(self, t, a, obj, k):
        """Log a reason whenever the action or the reason changes (every action has one)."""
        if self.reasons is None:
            return
        if obj is None:
            txt = f"{a}: no object is in a collision-leading state -> my goal (be fast) decides"
        else:
            txt = f"{a} because of {obj} ({kname(k, self.no_lat)}): " + self.reasons.get(k, "constrained by the effects table")
        if (a, txt) != self._last:
            self.why.append((round(t, 1), txt))
            self._last = (a, txt)

    def act(self, frames):
        self.fr.append(frames[-1])
        win = self.fr[-(W + 1):]
        ego, objs = object_tracks(win)
        allowed, crit = set(ACTS), None
        At = all_atoms(ego, objs, self.v_top)
        for i, o in objs.items():
            if o["idx"][-1] != len(win) - 1:
                continue
            A = At[i]
            k = key(A, -1, self.no_lat)
            al = self.table.get(k)
            if al is None:
                continue
            if set(al) != set(ACTS) and (crit is None or len(al) < len(crit[0])):
                crit = (al, A["a_par"][-1], k, i)
            allowed &= set(al)
        sp = 1 if ego["speed"][-1] >= self.v_top - EPS_V else 0
        if crit is None:                # no constraint: the ego's own preference (the most speed gained)
            cands = [a for a in ABS if a in allowed] or ["hold"]
            a = max(cands, key=lambda a: self.gain.get((sp, a), (0.0, 0.0)))
            self._explain(win[-1]["t"], a, None, None)
            return accel_of(a, 0.0)
        cands = [a for a in ACTS if a in allowed] or ["brake"]
        a = max(cands, key=lambda a: self.gain.get((sp, a), (0.0, 0.0)))
        self._explain(win[-1]["t"], a, crit[3], crit[2])
        return accel_of(a, crit[1])



def learn(env, demo_seeds, probe_seeds, no_lat=False, verbose=True):
    """Stages 1-3 from demos (no_brake / r3 / aeb on demo_seeds) and probe drives -> (table, gain, v_top, unsafe, info)."""
    say = print if verbose else (lambda *a, **k: None)
    demos = [C.run_episode(s, C.POLICIES[p](env=env, seed=s), env=env, keep_frames=True)
             for p in ("no_brake", "r3", "aeb") for s in demo_seeds]
    v_top = max(w["veh"]["ego"]["speed"] for r in demos for w in r["frames"])
    probes = []
    for s in probe_seeds:                # the model's own test drives: their collisions are evidence too
        pol = Probe(env=env, seed=s)
        probes.append((C.run_episode(s, pol, env=env, keep_frames=True), pol.log))
    n_obj = Counter(len(w["veh"]) - 1 for r in demos for w in r["frames"])
    say(f"demos {len(demos)} ({sum(r['collided'] for r in demos)} with a collision); objects per frame "
          f"{dict(sorted(n_obj.items()))}; no_lat {no_lat}")

    # ---- 2. collision: definition over all objects
    say("\n2a. collision: which object atom value is pure for the collision frames (over every object)?")
    tab = defaultdict(lambda: defaultdict(Counter))
    per_demo = []
    for r in demos + [r for r, _ in probes]:
        ego, objs = object_tracks(r["frames"])
        cf = len(r["frames"]) - 1 if r["collided"] else None
        At = all_atoms(ego, objs, v_top)
        per_demo.append((r, objs, At, cf))
        for i, A in At.items():
            for name in ("d", "lat", "blk", "ahead", "rv", "ra"):
                for j, fidx in enumerate(objs[i]["idx"]):
                    tab[name][int(A[name][j])][fidx == cf] += 1
    for name, t in tab.items():
        for v, c in sorted(t.items()):
            if c[True]:
                say(f"    {name:6s} = {v:2d}: collision frames {c[True]}, other (frame, object) pairs {c[False]}"
                      + ("   <- pure: the definition" if c[False] == 0 else ""))
    # ---- 2b. unsafe object states
    say("\n2b. unsafe object states: followed by a collision with that object within 5 s, or on both axes the gap is\n    closed or always shrinking in them")
    entries = defaultdict(Counter)
    for r, objs, At, cf in per_demo:
        for i, A in At.items():
            idx = objs[i]["idx"]
            hit = cf is not None and int(A["d"][-1]) == 0 and idx[-1] == cf      # this object was hit
            for j in range(1, len(idx)):
                k, kp = key(A, j, no_lat), key(A, j - 1, no_lat)
                if k != kp:
                    entries[k][bool(hit and idx[j] <= cf < idx[j] + H)] += 1
    # determiner of the definition (as in closed_loop_reason). The box distance is 0 iff the boxes overlap along
    # both axes (gap_long <= 0 and gap_lat <= 0), so the definition is a conjunction of two axis conditions. A state
    # leads towards the definition when along EVERY axis the gap is already closed or always shrinking in it.
    # Uses every frame, not only the few collisions.
    ax = defaultdict(lambda: defaultdict(Counter))
    for r, objs, At, cf in per_demo:
        for i, A in At.items():
            for g in ("gx", "gy"):
                tr = sgn(rate(A[g], objs[i]["idx"]), EPS_V)
                for j in range(W, len(tr)):
                    ax[key(A, j, no_lat)][g][(A[g][j] <= 0) or int(tr[j]) == -1] += 1
    # necessary conditions: atom values that hold throughout the run-up (H frames) to every collision, with the hit
    # object (>= PURE of those frames); an unsafe state must agree with them
    run, at_hit = defaultdict(Counter), defaultdict(set)
    for r, objs, At, cf in per_demo:
        for i, A in At.items():
            idx = objs[i]["idx"]
            if cf is None or idx[-1] != cf or int(A["d"][-1]) != 0:
                continue
            for j in range(len(idx)):
                if cf - H <= idx[j] <= cf:
                    for n, v in zip(NAMES[1:] if no_lat else NAMES, key(A, j, no_lat)):
                        run[n][v] += 1
                        if idx[j] == cf:
                            at_hit[n].add(v)
    names = NAMES[1:] if no_lat else NAMES
    # ... and that also hold at the collision frame itself (a value that only dominates the run-up by chance, e.g. a
    # long same-speed follow before a sudden stop, is not necessary: at contact the ego must be closing in)
    need = {n: c.most_common(1)[0][0] for n, c in run.items()
            if c.most_common(1)[0][1] >= PURE * sum(c.values()) and at_hit[n] == {c.most_common(1)[0][0]}}
    say("    necessary in the run-up to every collision: "
        + (", ".join(NM[n][v] for n, v in need.items()) if need else "(no collision seen)"))
    unsafe = set()
    for k in sorted(set(entries) | set(ax)):
        c = entries[k]
        pur = {g: ax[k][g][True] / max(sum(ax[k][g].values()), 1) for g in ("gx", "gy")}
        ok_need = all(k[names.index(n)] == v for n, v in need.items())
        if c[True] or (ax[k] and min(pur.values()) >= PURE and ok_need):
            unsafe.add(k)
        say(f"    ({kname(k, no_lat):58s}) entries {sum(c.values()):4d}, collision followed {c[True]}, gap closed or "
            f"shrinking: long {pur['gx']:.2f} lat {pur['gy']:.2f}" + ("  UNSAFE" if k in unsafe else ""))

    # ---- 3. probe drives: effects per object state
    say(f"\n3. {len(probe_seeds)} probe drives, random actions {ACTS} held 1 s")
    dvc = defaultdict(lambda: defaultdict(list))   # (state, action) -> change of my speed relative to the object

    def observe(runs):
        eff, gain = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        for r, Lg in runs:
            observe_one(r, Lg, eff, gain)
        return eff, gain

    def observe_one(r, Lg, eff, gain):
        ego, objs = object_tracks(r["frames"])
        sp = (ego["speed"] >= v_top - EPS_V).astype(int)
        for k in range(len(Lg) - W):
            if all(x == Lg[k] for x in Lg[k:k + W + 1]):
                gain[(int(sp[k]), Lg[k])].append((sp[k + W], ego["speed"][k + W] - ego["speed"][k]))
        At = all_atoms(ego, objs, v_top)
        for i, o in objs.items():
            A = At[i]
            idx = o["idx"]
            pos = {f: j for j, f in enumerate(idx)}
            for j, f in enumerate(idx):
                if f + W >= len(Lg) or f + W not in pos or not all(x == Lg[f] for x in Lg[f:f + W + 1]):
                    continue
                eff[key(A, j, no_lat)][Lg[f]].append(key(A, pos[f + W], no_lat))
                dvc[key(A, j, no_lat)][Lg[f]].append(A["dv"][pos[f + W]] - A["dv"][j])
    eff, gain = observe(probes)
    # targeted test drives: unsafe states in which some action was observed < 2 MIN_OBS times
    n_extra = 0
    while n_extra < EXTRA:
        todo = [k for k in unsafe if min(len(eff.get(k, {}).get(a, [])) for a in ACTS) < 2 * MIN_OBS]
        if not todo:
            break
        s_ = max(probe_seeds) + 1 + n_extra
        pol = Probe(env=env, seed=s_, seek=(unsafe, no_lat, v_top, eff))
        probes.append((C.run_episode(s_, pol, env=env, keep_frames=True), pol.log))
        n_extra += 1
        observe_one(*probes[-1], eff, gain)
    say(f"    targeted test drives for under-observed unsafe states: {n_extra}")
    # goal preference per (fast?, action): end fast first; when fast, the least change, when slow, the most gain
    gain = {(f, a): (float(np.mean([e for e, _ in L])),
                     -abs(float(np.mean([g for _, g in L]))) if f else float(np.mean([g for _, g in L])))
            for (f, a), L in gain.items()}
    # back-off: an action seen < MIN_OBS times in a state is judged on the coarser state without the ra atom
    par = defaultdict(lambda: defaultdict(list))
    for k, d_ in eff.items():
        for a, L in d_.items():
            par[k[:-1]][a] += L
    eff = {k: {a: (eff[k][a] if len(eff[k].get(a, [])) >= MIN_OBS else par[k[:-1]][a]) for a in ACTS
               if eff[k].get(a) or par[k[:-1]].get(a)} for k in eff}
    # qualitative planning on the observed transitions: expected steps (of 0.5 s) to a safe state
    dist = {k: (0.0 if k not in unsafe else 10.0) for k in set(eff) | unsafe}
    for _ in range(30):
        for k in unsafe:
            if k in eff:
                dist[k] = min(10.0, 1.0 + min(np.mean([dist.get(n, 0.0) for n in L]) for L in eff[k].values()))
    table, reasons = {}, {}
    for k in sorted(eff):
        vals = {a: np.array([dist.get(n, 0.0) for n in L]) for a, L in eff[k].items()}
        sc = {a: float(v.mean()) for a, v in vals.items()}
        se = {a: float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0 for a, v in vals.items()}
        best = min(sc, key=sc.get)
        # an action is ruled out only if it is clearly worse than the best one (> 2 standard errors) and not only
        # rarely (by more than the noise level 1 - PURE of 'always'): rare exogenous transitions (the car ahead brakes
        # while the ego holds) are not blamed on the ego's action
        ok = [a for a in sc if sc[a] - sc[best] <= max(2 * np.hypot(se[a], se[best]), 1 - PURE) + 1e-9]
        table[k] = ok
        if k not in unsafe and set(ok) != set(sc):
            bad = [a for a in sc if a not in ok]
            reasons[k] = (f"not {'/'.join(bad)}: in the trials they led me into a collision-leading state more often "
                          f"than the others; among the rest my goal (be fast) decides")
        if set(ok) != set(sc):
            say(f"    ({kname(k, no_lat):58s}) allowed {ok}  ("
                  + "; ".join(f"{a}: steps to safe {sc[a]:.2f} of {len(eff[k][a])}" for a in sc if a not in ok) + ")")
    # ---- 3b. every action needs a reason. In a collision-leading (unsafe) state the reason is the cause: the gap
    # closes because I am faster than it. So act to remove the cause: an action that makes me less fast relative to it
    # in (almost) every trial (>= PURE), the strongest such; keep it until the object is no longer in an unsafe state
    # (= until I no longer drive into a collision). No action removes it reliably -> fall back to the planner's choice.
    say("\n3b. countermeasures with reasons (unsafe states)")
    for k in sorted(unsafe):
        L = {a: (dvc[k][a] if len(dvc[k].get(a, [])) >= MIN_OBS else
                 [x for k2 in dvc if k2[:-1] == k[:-1] for x in dvc[k2].get(a, [])]) for a in ACTS}
        st = {a: (float(np.mean(np.array(v) < -EPS_V)), float(np.mean(v)), len(v)) for a, v in L.items() if len(v) >= MIN_OBS}
        good = [a for a in st if st[a][0] >= PURE]
        if good:
            a_ = min(good, key=lambda a: st[a][1])
            table[k] = [a_]
            reasons[k] = (f"in this state I drive into a collision (the gap along me closes because I am faster); "
                          f"{a_} makes me less fast than it in {st[a_][0]:.0%} of {st[a_][2]} trials (the strongest "
                          f"such action) -> keep it until it is no longer in such a state")
        else:
            reasons[k] = (f"in this state I drive into a collision; no action made me less fast in >= {PURE:.0%} of the "
                          f"trials -> the action with the fewest steps out of such states")
        say(f"    ({kname(k, no_lat):70s}) -> {table.get(k)}  | "
            + "; ".join(f"{a}: less fast {v[0]:.0%} of {v[2]}" for a, v in st.items()))
    n_free = sum(k in eff and set(v) == set(eff[k]) for k, v in table.items())
    say(f"    ... {n_free} other object states: every observed action allowed")
    n_coll = sum(r["collided"] for r in demos) + sum(r["collided"] for r, _ in probes)
    wrong = sorted(k for k in unsafe if not no_lat and k[0] == 0)          # unsafe states of objects beside me
    return table, gain, v_top, unsafe, {"n_demo_coll": int(n_coll), "unsafe": [kname(k, no_lat) for k in sorted(unsafe)],
                                        "n_unsafe_beside": len(wrong),
                                        "n_extra_drives": n_extra, "reasons": reasons}


def evaluate(mk, env, seeds):
    rs = [C.run_episode(s, mk(s), env=env) for s in seeds]
    return C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]


BASELINES = {"r3": C.TrueR3, "aeb": C.AEB, "follow": C.Follow}
KEYS = ("collision", "near_miss", "brakes_per_min", "unnecessary_per_min", "mean_speed")


def one_draw(job):
    """One draw: fresh demo + probe seeds, learn, evaluate on the shared held-out seeds (paired across draws)."""
    d, preset, n_learn, drives, n_eval, no_lat = job
    env = dict(C.ENV, **C.PRESETS[preset])
    table, gain, v_top, unsafe, info = learn(env, range(100_000 + 1000 * d, 100_000 + 1000 * d + n_learn),
                                             range(500_000 + 1000 * d, 500_000 + 1000 * d + drives), no_lat, verbose=False)
    info.pop("reasons", None)                           # tuple keys: not JSON
    out = dict(info, draw=d, preset=preset, learn=n_learn, drives=drives, no_lat=no_lat, eval={})
    for ev in (preset, preset.replace("easy", "hard")):
        e = dict(C.ENV, **C.PRESETS[ev])
        m = evaluate(lambda s: Policy(table, gain, v_top, no_lat, env=e), e, range(n_eval))
        out["eval"][ev] = {k: float(m[k]) for k in KEYS}
    return out


def grid(args):
    import json, os, time
    from multiprocessing import Pool
    jobs = [(d, args.preset, n, args.drives, args.eval, nl) for nl in (False, True) for n in args.learn_grid
            for d in range(args.draws)]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = []
        for r in pool.imap_unordered(one_draw, jobs):
            res.append(r)
            if len(res) % 20 == 0:
                print(f"  {len(res)}/{len(jobs)} draws ({time.time() - t0:.0f} s)", flush=True)
    base = {}
    for ev in (args.preset, args.preset.replace("easy", "hard")):
        e = dict(C.ENV, **C.PRESETS[ev])
        for name, cls in BASELINES.items():
            m = evaluate(lambda s: cls(env=e, seed=s), e, range(args.eval))
            base[f"{ev}/{name}"] = {k: float(m[k]) for k in KEYS}
    json.dump({"draws": res, "baselines": base, "args": vars(args)}, open(f"{args.out}/draws.json", "w"), indent=1)
    lines = [f"objects grid: preset {args.preset}, {args.draws} draws per cell, drives {args.drives}, eval {args.eval} seeds", ""]
    hdr = f"{'cell':22s} {'env':9s} {'coll mean':>9s} {'worst':>6s} {'coll>0':>6s} {'near':>6s} {'unnec/min':>9s} {'v mean':>7s} {'v min':>6s} {'beside unsafe':>13s} {'demo coll':>9s} {'extra drives':>12s}"
    lines.append(hdr)
    for nl in (False, True):
        for n in args.learn_grid:
            rr = [r for r in res if r["no_lat"] == nl and r["learn"] == n]
            for ev in rr[0]["eval"]:
                c = np.array([r["eval"][ev]["collision"] for r in rr]); nm = np.array([r["eval"][ev]["near_miss"] for r in rr])
                u = np.array([r["eval"][ev]["unnecessary_per_min"] for r in rr]); v = np.array([r["eval"][ev]["mean_speed"] for r in rr])
                b = np.mean([r["n_unsafe_beside"] > 0 for r in rr]); dc = np.mean([r["n_demo_coll"] for r in rr])
                ex = np.mean([r.get("n_extra_drives", 0) for r in rr])
                lines.append(f"{('no_lat ' if nl else 'lat ') + f'N={n} x3 demos':22s} {ev:9s} {c.mean():9.3f} {c.max():6.3f} "
                             f"{(c > 0).mean():6.2f} {nm.mean():6.3f} {u.mean():9.2f} {v.mean():7.2f} {v.min():6.2f} {b:13.2f} {dc:9.2f} {ex:12.2f}")
    lines.append("")
    for k, m in base.items():
        lines.append(f"baseline {k:18s} coll {m['collision']:.3f} near {m['near_miss']:.3f} unnec/min "
                     f"{m['unnecessary_per_min']:.2f} v {m['mean_speed']:.2f}")
    lines.append("")
    cnt = Counter(tuple(r["unsafe"]) for r in res if not r["no_lat"])
    lines.append("learned unsafe sets (lat), count over draws:")
    for k, c in cnt.most_common(8):
        lines.append(f"  {c:4d}  {list(k)}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{args.out}/summary.txt", "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="easy_onc")
    ap.add_argument("--learn", type=int, default=2)
    ap.add_argument("--drives", type=int, default=5)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--no_lat", action="store_true")
    ap.add_argument("--draws", type=int, default=0, help="> 0: grid mode, this many fresh demo / probe draws per cell")
    ap.add_argument("--learn_grid", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="closed_loop_objects_out")
    args = ap.parse_args()
    if args.draws > 0:
        return grid(args)
    env = dict(C.ENV, **C.PRESETS[args.preset])
    table, gain, v_top, unsafe, _ = learn(env, range(10_000, 10_000 + args.learn), range(20_000, 20_000 + args.drives),
                                          args.no_lat)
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
