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
import os
from collections import Counter, defaultdict

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

EPS_V, EPS_A, W, H = 0.05, 0.05, 5, 50
DT_DECIDE = 0.1
EXTRA = 5           # at most this many targeted test drives for under-observed unsafe states
MIN_OBS = 3         # fewer observations of an action in a state -> back off to the coarser state
PURE = 0.9          # "always" with tracking noise: the state makes the distance decrease in >= 90% of its frames
NEED_AXIS = os.environ.get("CLO_NEED_AXIS", "1") == "1"
NEED_CHECK = os.environ.get("CLO_NEED_CHECK", "1") == "1"     # (2027-01-02) test run-up conditions with own drives
NEED_CHECK_MAX = 3                                              # at most this many of the EXTRA drives   # run-up conditions only on atoms no axis law uses (2026-12-31)
ABS = ["brake", "hold", "up"]
REL = ["rel_brake", "rel_up"]
ACTS = ABS + REL
NM = {"lat": {1: "in my lane", 0: "beside"}, "blk": {1: "another car in between", 0: "nothing in between"}, "ahead": {1: "ahead", -1: "behind", 0: "side by side"},
      "rv": {-1: "ego slower", 0: "same speed", 1: "ego faster"},
      "ra": {-1: "approach shrinks", 0: "approach constant", 1: "approach grows"},
      "sw": {-1: "closing sideways", 0: "steady sideways", 1: "opening sideways"},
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


def lsfit(v, idx):
    """Per j: a line fitted to the points of the last W frames (by frame index; missed frames are simply absent) ->
    (value at j, slope per second, standard error of the value, standard error of the slope). The standard errors come
    from the residuals: ~0 on clean tracks, larger under perception noise (estimated from the data, not set by hand)."""
    n = len(v)
    v = v.astype(float)
    val, slo, se_v, se_s = v.copy(), np.zeros(n), np.zeros(n), np.zeros(n)
    t_all = idx * C.DT
    j0 = 0
    for j in range(n):
        while idx[j0] < idx[j] - W:
            j0 += 1
        k = j + 1 - j0
        if k < 2:
            continue
        t, y = t_all[j0:j + 1], v[j0:j + 1]
        tm, ym = t.mean(), y.mean()
        sxx = float(((t - tm) ** 2).sum())
        b1 = float(((t - tm) * (y - ym)).sum()) / sxx
        slo[j] = b1
        if k == 2:
            continue
        val[j] = ym + b1 * (t[-1] - tm)
        res = y - (ym + b1 * (t - tm))
        s2 = float((res ** 2).sum()) / (k - 2)
        se_s[j] = np.sqrt(s2 / sxx)
        se_v[j] = np.sqrt(s2 * (1.0 / k + (t[-1] - tm) ** 2 / sxx))
    return val, slo, se_v, se_s


def sig(x, se, eps):
    """Qualitative sign, called only when significant: |x| > max(eps, 2 standard errors), else 0."""
    thr = np.maximum(eps, 2.0 * se)
    return np.where(x > thr, 1, np.where(x < -thr, -1, 0))


def object_atoms(ego, o, v_top):
    """Per frame of o's presence: dict of atom arrays + the box distance."""
    idx = o["idx"]
    ex, ey, ev, ea = ego["x"][idx], ego["y"][idx], ego["speed"][idx], ego["angle"][idx]
    hx, hy = np.sin(np.radians(ea)), np.cos(np.radians(ea))
    # (2026-12-29, perception noise) positions / speeds of the object: the fitted values over the last W frames; every
    # sign below is called only when significant (sig: > 2 standard errors of the fit)
    rel_long, _, _, _ = lsfit((o["x"] - ex) * hx + (o["y"] - ey) * hy, idx)
    rel_lat, _, _, _ = lsfit(-(o["x"] - ex) * hy + (o["y"] - ey) * hx, idx)
    dx = np.abs(rel_long) - (ego["length"][idx] + o["length"]) / 2
    dy = np.abs(rel_lat) - (ego["width"][idx] + o["width"]) / 2
    d = np.maximum(dx, dy)
    v_par, a_o, se_vp, se_ao = lsfit(o["speed"] * np.cos(np.radians(o["angle"] - ea)), idx)
    a_e = rate(ev, idx)
    # the gap along my heading changes at the relative speed (sign: it is ahead / behind); measured speeds are far more
    # precise than differentiated positions. Across my heading only positions are seen: the fitted slope of the gap.
    dxr = -(ev - v_par) * np.where(rel_long >= 0, 1.0, -1.0)
    se_dxr = se_vp
    _, dyr, _, se_dyr = lsfit(dy, idx)
    # sw (2026-12-29, cut-ins): the lateral analogue of rv - the gap across my heading closes / is steady / opens
    # ahead (2026-12-29): a box relation along my heading, symmetric to lat across it - ahead / side by side (the boxes
    # overlap along the heading) / behind; before, only the sign of the centre offset
    return {"d": sgn(d, 0.0).clip(0, 1), "lat": (dy <= 0).astype(int), "ahead": np.where(dx <= 0, 0, sgn(rel_long, 0.0)),
            "rv": sig(ev - v_par, se_vp, EPS_V), "ra": sig(a_e - a_o, se_ao, EPS_A), "ot": sig(a_o, se_ao, EPS_A),
            "sw": sig(dyr, se_dyr, EPS_V), "gxr": dxr, "gyr": dyr, "gxt": sig(dxr, se_dxr, EPS_V), "gyt": sig(dyr, se_dyr, EPS_V),
            "gxk": 2 * se_dxr <= EPS_V, "gyk": 2 * se_dyr <= EPS_V,     # the trend is known precisely (steady = steady)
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
    """(lat, blk, ahead, rv, sw, ra); ra last: the back-off drops it."""
    k = (int(A["blk"][j]), int(A["ahead"][j]), int(A["rv"][j]), int(A["sw"][j]), int(A["ra"][j]))
    return k if no_lat else (int(A["lat"][j]),) + k


NAMES = ["lat", "blk", "ahead", "rv", "sw", "ra"]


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
        elif k is not None and self.seek[3] is None:    # a check drive: do not react in the state under test
            self.act_, self.until = "hold", t + DT_DECIDE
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
        self.verdict, self.reason = {}, None    # last step: {object: does it constrain my action}, the deciding object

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
        self.verdict = {}
        for i, o in objs.items():
            if o["idx"][-1] != len(win) - 1:
                continue
            A = At[i]
            k = key(A, -1, self.no_lat)
            al = self.table.get(k)
            self.verdict[i] = False
            if al is None:                  # unseen state: back off to its seen siblings (same state, other ra)
                sib = [self.table[k[:-1] + (r,)] for r in (-1, 0, 1) if k[:-1] + (r,) in self.table]
                if not sib:
                    continue
                al = min(sib, key=len)
                k = next(k[:-1] + (r,) for r in (-1, 0, 1) if self.table.get(k[:-1] + (r,)) is al)
            self.verdict[i] = set(al) != set(ACTS)
            if set(al) != set(ACTS) and (crit is None or len(al) < len(crit[0])):
                crit = (al, A["a_par"][-1], k, i)
            allowed &= set(al)
        sp = 1 if ego["speed"][-1] >= self.v_top - EPS_V else 0
        self.reason = None if crit is None else crit[3]
        if crit is None:                # no constraint: the ego's own preference (the most speed gained)
            cands = [a for a in ABS if a in allowed] or ["hold"]
            a = max(cands, key=lambda a: self.gain.get((sp, a), (0.0, 0.0)))
            self._explain(win[-1]["t"], a, None, None)
            return accel_of(a, 0.0)
        cands = [a for a in ACTS if a in allowed] or ["brake"]
        a = max(cands, key=lambda a: self.gain.get((sp, a), (0.0, 0.0)))
        self._explain(win[-1]["t"], a, crit[3], crit[2])
        return accel_of(a, crit[1])



DEMOS = ("no_brake", "r3_p", "aeb_p")      # the demonstrators, without the privileged 'lead' label (2026-12-29)


def hit_by(r, i, A, idx, cf):
    """Object i was hit in run r: the contact is sensed (r['hit']); without that field, the box distance is 0."""
    if cf is None:
        return False
    if r.get("hit") is not None:            # sensed contact (also when the object was missed in the last frame)
        return r["hit"] == i
    return idx[-1] == cf and int(A["d"][-1]) == 0


def learn(env, demo_seeds, probe_seeds, no_lat=False, verbose=True, noise=None):
    """Stages 1-3 from demos (DEMOS on demo_seeds) and probe drives -> (table, gain, v_top, unsafe, info)."""
    say = print if verbose else (lambda *a, **k: None)
    demos = [C.run_episode(s, C.POLICIES[p](env=env, seed=s), env=env, keep_frames=True, noise=noise)
             for p in DEMOS for s in demo_seeds]
    v_top = max(w["veh"]["ego"]["speed"] for r in demos for w in r["frames"])
    probes = []
    for s in probe_seeds:                # the model's own test drives: their collisions are evidence too
        pol = Probe(env=env, seed=s)
        probes.append((C.run_episode(s, pol, env=env, keep_frames=True, noise=noise), pol.log))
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
            for name in ("d", "lat", "blk", "ahead", "rv", "sw", "ra"):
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
            hit = hit_by(r, i, A, idx, cf)                                     # this object was hit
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
                tr = A[g + "t"]                             # significant trend of the gap (closing = -1)
                for j in range(W, len(tr)):
                    if A[g][j] <= 0 or tr[j] != 0 or A[g + "k"][j]:     # else: not significant = no evidence
                        ax[key(A, j, no_lat)][g][(A[g][j] <= 0) or int(tr[j]) == -1] += 1
    # necessary conditions: atom values that hold throughout the run-up (H frames) to every collision, with the hit
    # object (>= PURE of those frames); an unsafe state must agree with them
    run, at_hit = defaultdict(Counter), defaultdict(set)

    def add_runup(items):
        for r, objs, At, cf in items:
            for i, A in At.items():
                idx = objs[i]["idx"]
                if not hit_by(r, i, A, idx, cf):
                    continue
                for j in range(len(idx)):
                    if cf - H <= idx[j] <= cf:
                        for n, v in zip(NAMES[1:] if no_lat else NAMES, key(A, j, no_lat)):
                            run[n][v] += 1
                            if idx[j] == idx[-1]:           # the last observation of the hit object (contact)
                                at_hit[n].add(v)

    def necessary():
        # ... and that also hold at the collision frame itself (a value that only dominates the run-up by chance, e.g.
        # a long same-speed follow before a sudden stop, is not necessary: at contact the ego must be closing in)
        return {n: c.most_common(1)[0][0] for n, c in run.items()
                if c.most_common(1)[0][1] >= PURE * sum(c.values()) and at_hit[n] == {c.most_common(1)[0][0]}}

    add_runup(per_demo)
    names = NAMES[1:] if no_lat else NAMES
    need = necessary()
    say("    necessary in the run-up to every collision: "
        + (", ".join(NM[n][v] for n, v in need.items()) if need else "(no collision seen)"))
    unsafe = set()
    # (2026-12-29) back-off for the verdict too: a state seen in < MIN_FR frames is judged on its coarser parent (the
    # state without ra, pooled over its observed children); unseen children of an unsafe parent are unsafe as well
    axp = defaultdict(lambda: defaultdict(Counter))
    for k, d_ in ax.items():
        for g, c in d_.items():
            axp[k[:-1]][g].update(c)
    MIN_FR = 10
    # (2026-12-29) factored verdict. The collision definition is a conjunction over the two axes (box gap along and
    # across my heading), so per axis search the smallest atom subset whose values decide 'closed or shrinking' purely
    # (>= PURE either way), pooled over every object and frame; a state is unsafe when every axis says yes. Unseen
    # combinations (e.g. side by side + closing sideways) are decided from what was seen on each axis. Undecided
    # projections fall back to the state's own frames (or its parent's).
    vals = {"lat": (0, 1), "blk": (0, 1), "ahead": (-1, 0, 1), "rv": (-1, 0, 1), "sw": (-1, 0, 1), "ra": (-1, 0, 1)}
    axis_rule = {}

    def pure_side(c):
        n_ = sum(c.values())
        if n_ < MIN_FR:
            return None
        return True if c[True] >= PURE * n_ else False if c[True] <= (1 - PURE) * n_ else None

    for g in ("gx", "gy"):
        tot = sum(sum(ax[k][g].values()) for k in ax)
        best = None
        for size in (1, 2, 3):
            for S in itertools.combinations(range(len(names)), size):
                grp = defaultdict(Counter)
                for k in ax:
                    grp[tuple(k[i] for i in S)].update(ax[k][g])
                dec = {pk: pure_side(c) for pk, c in grp.items() if pure_side(c) is not None}
                # a decided group must survive added atoms: split by any further atom, every sub-group with enough
                # frames keeps the verdict (else a rare minority - closing sideways - hides inside a pure majority)
                for i2 in range(len(names)):
                    if i2 in S or not dec:
                        continue
                    sub = defaultdict(Counter)
                    for k in ax:
                        sub[(tuple(k[i] for i in S), k[i2])].update(ax[k][g])
                    for (pk, _), c in sub.items():
                        if pk in dec and sum(c.values()) >= MIN_FR and pure_side(c) != dec[pk]:
                            del dec[pk]
                cov = sum(sum(grp[pk].values()) for pk in dec) / max(tot, 1)
                if best is None or (cov > best[2] + 1e-9 and (cov >= PURE or best[2] < PURE)):
                    best = (S, dec, cov)
            if best and best[2] >= PURE:
                break
        axis_rule[g] = best
        say(f"    axis {g}: decided by ({', '.join(names[i] for i in best[0])}) on {best[2]:.0%} of the frames: "
            + "; ".join(f"{'/'.join(NM[names[i]][v] for i, v in zip(best[0], pk))} -> "
                        f"{'closed or shrinking' if t else 'opening or steady'}" for pk, t in sorted(best[1].items())))

    def verdict(k):
        out = {}
        for g in ("gx", "gy"):
            S, dec, _ = axis_rule[g]
            pk = tuple(k[i] for i in S)
            if pk in dec:
                out[g] = dec[pk]
            else:
                src = ax[k] if k in ax and sum(ax[k][g].values()) >= MIN_FR else axp.get(k[:-1], {})
                n_ = sum(src[g].values()) if g in src else 0
                out[g] = n_ > 0 and src[g][True] >= PURE * n_
        return out

    # (2026-12-31, worst cut-in draws) a run-up condition comes from the few collisions seen (2-3 in a bad draw, all with
    # a car already in my lane); an axis law comes from every frame. Where both speak about the same atom, the axis law
    # decides: a necessary condition is kept only on atoms no axis law uses (e.g. nothing in between). Else 'in my lane,
    # steady sideways' from two rear-end collisions vetoes 'beside, closing sideways', which the axis laws call closing.
    in_law = {names[i] for g in axis_rule if axis_rule[g][2] >= PURE for i in axis_rule[g][0]}
    if NEED_AXIS:
        dropped = {n: v for n, v in need.items() if n in in_law}
        need = {n: v for n, v in need.items() if n not in in_law}
        if dropped:
            say("    run-up conditions left to the axis laws: " + ", ".join(NM[n][v] for n, v in dropped.items())
                + "; kept: " + (", ".join(NM[n][v] for n, v in need.items()) or "none"))
    space = list(itertools.product(*[vals[n] for n in names]))
    # (2027-01-02, highway draw 21) a run-up condition is a hypothesis from the few collisions seen: all 7 demo crashes
    # of a draw happened at a constant approach, so 'approach constant' became necessary and the ego kept its speed
    # when the car ahead slowed down. Test it with the model's own drives: drive into the states that the axis laws
    # call closing on both axes but the run-up conditions veto, and do not react there (hold). A collision adds its
    # run-up to the evidence; a condition it breaks is dropped. Shares the EXTRA budget with the targeted drives.
    n_check = 0
    if NEED_CHECK:
        def vetoed():
            return {k for k in space if not all(k[names.index(n)] == v for n, v in need.items())
                    and all(verdict(k).values())}
        while need and n_check < NEED_CHECK_MAX:
            vk = vetoed()
            if not vk:
                break
            s_ = max(probe_seeds) + 100 + n_check
            pol = Probe(env=env, seed=s_, seek=(vk, no_lat, v_top, None))
            r_ = C.run_episode(s_, pol, env=env, keep_frames=True, noise=noise)
            probes.append((r_, pol.log))
            n_check += 1
            if r_["collided"]:
                ego_, objs_ = object_tracks(r_["frames"])
                add_runup([(r_, objs_, all_atoms(ego_, objs_, v_top), len(r_["frames"]) - 1)])
                new_need = necessary()
                if NEED_AXIS:
                    new_need = {n: v for n, v in new_need.items() if n not in in_law}
                new_need = {n: v for n, v in new_need.items() if need.get(n) == v}    # only ever drop
                if new_need != need:
                    say(f"    check drive {n_check}: collision breaks the run-up condition(s) "
                        + ", ".join(NM[n][v] for n, v in need.items() if n not in new_need))
                    need = new_need
        say(f"    check drives for the run-up conditions: {n_check}; kept: "
            + (", ".join(NM[n][v] for n, v in need.items()) or "none"))
    for k in space:
        c = entries.get(k, Counter())
        ok_need = all(k[names.index(n)] == v for n, v in need.items())
        vd = verdict(k)
        if ok_need and ((c[True] and c[True] >= PURE * sum(c.values())) or all(vd.values())):
            unsafe.add(k)
        if k in ax or k in entries:
            say(f"    ({kname(k, no_lat):58s}) entries {sum(c.values()):4d}, collision followed {c[True]}, gap closed or "
                f"shrinking: long {vd['gx']} lat {vd['gy']}" + ("  UNSAFE" if k in unsafe else ""))
    say(f"    unsafe states (seen or not): {len(unsafe)}")
    # ---- 3. probe drives: effects per object state
    say(f"\n3. {len(probe_seeds)} probe drives, random actions {ACTS} held 1 s")
    dvc = defaultdict(lambda: defaultdict(list))   # (state, action) -> change of the rate of the gap along my heading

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
                dvc[key(A, j, no_lat)][Lg[f]].append(A["gxr"][pos[f + W]] - A["gxr"][j])
    eff, gain = observe(probes)
    # targeted test drives: unsafe states in which some action was observed < 2 MIN_OBS times
    n_extra = n_check
    while n_extra < EXTRA:
        todo = [k for k in unsafe if min(len(eff.get(k, {}).get(a, [])) for a in ACTS) < 2 * MIN_OBS]
        if not todo:
            break
        s_ = max(probe_seeds) + 1 + n_extra
        pol = Probe(env=env, seed=s_, seek=(unsafe, no_lat, v_top, eff))
        probes.append((C.run_episode(s_, pol, env=env, keep_frames=True, noise=noise), pol.log))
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
    # back-off levels for the effect of my action on my relative speed: the state, the state without ra, all
    # collision-leading states pooled (my own action's effect hardly depends on the state); the first level at which some
    # action removes the cause reliably decides, else the pooled level
    ia = names.index("ahead")       # pooled only within the same side (ahead / side by side / behind): my action's
    pool_side = {s_: {a: [x for k2 in unsafe if k2[ia] == s_ for x in dvc[k2].get(a, [])] for a in ACTS}
                 for s_ in (-1, 0, 1)}  # effect on the gap along my heading flips with the side

    def stats(L):
        return {a: (float(np.mean(np.array(v) > EPS_V)), float(np.mean(v)), len(v)) for a, v in L.items()
                if len(v) >= 2 * MIN_OBS}

    for k in sorted(unsafe):
        levels = [{a: dvc[k].get(a, []) for a in ACTS},
                  {a: [x for k2 in dvc if k2[:-1] == k[:-1] for x in dvc[k2].get(a, [])] for a in ACTS}, pool_side[k[ia]]]
        for L in levels:
            st = stats(L)
            good = [a for a in st if st[a][0] >= PURE]
            if good:
                break
        if good:
            a_ = max(good, key=lambda a: st[a][1])
            table[k] = [a_]
            reasons[k] = (f"in this state I drive into a collision (the gaps along and across my heading are closed or "
                          f"closing); {a_} opens the gap along my heading in {st[a_][0]:.0%} of {st[a_][2]} trials (the "
                          f"strongest such action) -> keep it until it is no longer in such a state")
        elif st:
            # (2026-12-29) no action removes the cause reliably: still act on the cause (not on my goal) - the action
            # that made me less fast most often (then the strongest)
            a_ = max(st, key=lambda a: (st[a][0], st[a][1]))
            table[k] = [a_]
            reasons[k] = (f"in this state I drive into a collision; no action opened the gap along my heading in >= "
                          f"{PURE:.0%} of the trials; {a_} did so most often ({st[a_][0]:.0%} of {st[a_][2]}) -> keep it "
                          f"until it is no longer in such a state")
        else:
            reasons[k] = (f"in this state I drive into a collision; no trials of any action here -> the action with the "
                          f"fewest steps out of such states")
        say(f"    ({kname(k, no_lat):70s}) -> {table.get(k)}  | "
            + "; ".join(f"{a}: opens {v[0]:.0%} of {v[2]}" for a, v in st.items()))
    n_free = sum(k in eff and set(v) == set(eff[k]) for k, v in table.items())
    say(f"    ... {n_free} other object states: every observed action allowed")
    n_coll = sum(r["collided"] for r in demos) + sum(r["collided"] for r, _ in probes)
    # wrong: unsafe states of objects beside me that do not close in sideways (they can never reach me)
    wrong = sorted(k for k in unsafe if not no_lat and k[0] == 0 and k[4] != -1)
    return table, gain, v_top, unsafe, {"n_demo_coll": int(n_coll), "unsafe": [kname(k, no_lat) for k in sorted(unsafe)],
                                        "n_unsafe_beside": len(wrong),
                                        "n_extra_drives": n_extra, "reasons": reasons}


def evaluate(mk, env, seeds, noise=None):
    rs = [C.run_episode(s, mk(s), env=env, noise=noise) for s in seeds]
    return C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]


# hand controllers: privileged (read the 'lead' label; only without noise), perception-selected, and the cut-in oracle
BASELINES = {"r3": C.TrueR3, "aeb": C.AEB, "follow": C.Follow, "r3_p": C.R3p, "aeb_p": C.AEBp, "follow_p": C.Followp,
             "follow_oracle": C.FollowOracle}
PRIVILEGED = ("r3", "aeb", "follow", "follow_oracle")
KEYS = ("collision", "near_miss", "brakes_per_min", "unnecessary_per_min", "mean_speed", "mean_speed_ok",
        "cutins_per_min", "coll_per_cutin", "cue_unnec_per_min")
EVAL_SEED0 = 10_000_000     # (2026-12-29) the final evaluation block; seeds 0.. were used during development


def one_draw(job):
    """One draw: fresh demo + probe seeds, learn, evaluate on the shared held-out seeds (paired across draws)."""
    d, preset, n_learn, drives, n_eval, no_lat, noise, learned = job
    env = dict(C.ENV, **C.PRESETS[preset])
    nz = C.NOISE[noise]
    demo_seeds = range(100_000 + 1000 * d, 100_000 + 1000 * d + n_learn)
    table, gain, v_top, unsafe, info = learn(env, demo_seeds, range(500_000 + 1000 * d, 500_000 + 1000 * d + drives),
                                             no_lat, verbose=False, noise=nz)
    info.pop("reasons", None)                           # tuple keys: not JSON
    out = dict(info, draw=d, preset=preset, learn=n_learn, drives=drives, no_lat=no_lat, noise=noise, eval={}, learned={})
    pols = {}
    if learned and not no_lat:      # the learned baselines: the same demos, drives + EXTRA random drives (same budget)
        from src.exp_roadpp.synth.sumo import closed_loop_learned as LB
        pols = LB.train_all(env, demo_seeds, range(500_000 + 1000 * d, 500_000 + 1000 * d + drives + EXTRA), nz,
                            which=learned)
    for ev in C.eval_presets(preset):
        e = dict(C.ENV, **C.PRESETS[ev])
        m = evaluate(lambda s: Policy(table, gain, v_top, no_lat, env=e), e, range(EVAL_SEED0, EVAL_SEED0 + n_eval), nz)
        out["eval"][ev] = {k: float(m[k]) for k in KEYS}
        for name, mk in pols.items():
            m = evaluate(lambda s: mk(e), e, range(EVAL_SEED0, EVAL_SEED0 + n_eval), nz)
            out["learned"].setdefault(ev, {})[name] = {k: float(m[k]) for k in KEYS}
    return out


def grid(args):
    import json, os, time
    from multiprocessing import Pool
    learned = tuple(args.learned) if args.learned != ["none"] else ()
    lat_grid = (False,) if args.skip_no_lat else (False, True)
    jobs = [(d, args.preset, n, args.drives, args.eval, nl, args.noise, learned) for nl in lat_grid
            for n in args.learn_grid for d in range(args.draws)]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    print(f"[clo] {len(jobs)} draws on {args.workers} workers (learned baselines: {', '.join(learned) or 'none'}); "
          f"a line per finished draw", flush=True)
    with Pool(args.workers) as pool:
        res = []
        for r in pool.imap_unordered(one_draw, jobs):
            res.append(r)
            ev = r["eval"][args.preset]
            print(C.progress(len(res), len(jobs), t0, "draws", f"last: {'no_lat' if r['no_lat'] else 'lat'} N={r['learn']} "
                             f"d{r['draw']} coll {ev['collision']:.3f}"), flush=True)
    json.dump({"draws": res, "baselines": {}, "args": vars(args)}, open(f"{args.out}/draws.json", "w"), indent=1)
    print(f"[clo] hand controllers ... (draws saved: {args.out}/draws.json)", flush=True)
    base = {}
    nz = C.NOISE[args.noise]
    for ev in (C.eval_presets(args.preset) if not args.no_hand else []):
        e = dict(C.ENV, **C.PRESETS[ev])
        for name, cls in BASELINES.items():
            if (nz or e.get("backend") == "highway") and name in PRIVILEGED and name != "follow_oracle":
                continue                    # they read the 'lead' label (missing under noise and in highway-env)
            m = evaluate(lambda s: cls(env=e, seed=s), e, range(EVAL_SEED0, EVAL_SEED0 + args.eval),
                         nz if name != "follow_oracle" else None)
            base[f"{ev}/{name}"] = {k: float(m[k]) for k in KEYS}
    json.dump({"draws": res, "baselines": base, "args": vars(args)}, open(f"{args.out}/draws.json", "w"), indent=1)
    lines = [f"objects grid: preset {args.preset}, noise {args.noise}, {args.draws} draws per cell, drives {args.drives}, "
             f"eval {args.eval} seeds; demonstrators {DEMOS}", ""]
    hdr = (f"{'cell':22s} {'env':17s} {'coll mean':>9s} {'worst':>6s} {'coll>0':>6s} {'near':>6s} {'unnec/min':>9s} "
           f"{'v mean':>7s} {'v ok':>6s} {'cut/min':>7s} {'coll/cut':>8s} | {'v min':>6s} {'beside unsafe':>13s} "
           f"{'demo coll':>9s} {'extra drives':>12s} {'cue unn/min':>11s}")
    lines.append(hdr)
    for nl in lat_grid:
        for n in args.learn_grid:
            rr = [r for r in res if r["no_lat"] == nl and r["learn"] == n]
            for ev in rr[0]["eval"]:
                c = np.array([r["eval"][ev]["collision"] for r in rr]); nm = np.array([r["eval"][ev]["near_miss"] for r in rr])
                u = np.array([r["eval"][ev]["unnecessary_per_min"] for r in rr]); v = np.array([r["eval"][ev]["mean_speed"] for r in rr])
                b = np.mean([r["n_unsafe_beside"] > 0 for r in rr]); dc = np.mean([r["n_demo_coll"] for r in rr])
                ex = np.mean([r.get("n_extra_drives", 0) for r in rr])
                g = lambda k_: np.mean([r["eval"][ev].get(k_, np.nan) for r in rr])
                lines.append(f"{('no_lat ' if nl else 'lat ') + f'N={n} x3 demos':22s} {ev:17s} {c.mean():9.3f} {c.max():6.3f} "
                             f"{(c > 0).mean():6.2f} {nm.mean():6.3f} {u.mean():9.2f} {v.mean():7.2f} "
                             f"{g('mean_speed_ok'):6.2f} {g('cutins_per_min'):7.2f} {g('coll_per_cutin'):8.3f} | "
                             f"{v.min():6.2f} {b:13.2f} {dc:9.2f} {ex:12.2f} {g('cue_unnec_per_min'):11.2f}")
    lines.append("")
    lines.append("learned baselines (same demos, drives + EXTRA random drives; K-nearest observation, no lead label):")
    for n in args.learn_grid:
        rr = [r for r in res if not r["no_lat"] and r["learn"] == n and r["learned"]]
        for ev in (rr[0]["learned"] if rr else {}):
            for name in rr[0]["learned"][ev]:
                c = np.array([r["learned"][ev][name]["collision"] for r in rr])
                g = lambda k: np.mean([r["learned"][ev][name][k] for r in rr])
                lines.append(f"{name + f' N={n}':22s} {ev:17s} {c.mean():9.3f} {c.max():6.3f} {(c > 0).mean():6.2f} "
                             f"{g('near_miss'):6.3f} {g('unnecessary_per_min'):9.2f} {g('mean_speed'):7.2f} "
                             f"{g('mean_speed_ok'):6.2f} {g('cutins_per_min'):7.2f} {g('coll_per_cutin'):8.3f} | "
                             f"cue unn/min {np.mean([r['learned'][ev][name].get('cue_unnec_per_min', np.nan) for r in rr]):.2f}")
    paired = [ev for ev in C.eval_presets(args.preset) if C.nocue_of(ev) in C.eval_presets(args.preset)]
    if paired:
        lines.append("")
        lines.append("parked cars, paired: extra unnecessary brakes/min = unn/min with the parked cars - without them (same "
                     "seeds, same world otherwise); mean [95% CI over draws]; rules and learned baselines (lat cells)")
        for n in args.learn_grid:
            rr = [r for r in res if not r["no_lat"] and r["learn"] == n]
            models = ["rules"] + list(rr[0]["learned"].get(paired[0], {}) if rr else [])
            for name in models:
                get = (lambda r, ev: r["eval"][ev]) if name == "rules" else (lambda r, ev: r["learned"][ev][name])
                cells = []
                for ev in paired:
                    d_ = np.array([get(r, ev)["unnecessary_per_min"] - get(r, C.nocue_of(ev))["unnecessary_per_min"]
                                   for r in rr])
                    h = 1.96 * d_.std(ddof=1) / np.sqrt(len(d_)) if len(d_) > 1 else np.nan
                    cells.append(f"{ev}: {d_.mean():+.2f} [{d_.mean() - h:+.2f}, {d_.mean() + h:+.2f}]")
                lines.append(f"  {name + f' N={n}':18s} " + "  ".join(cells))
    lines.append("")
    lines.append("hand controllers (*_p: car in front selected from what is seen; r3 / aeb / follow / follow_oracle "
                 "read privileged truth):")
    for k, m in base.items():
        lines.append(f"baseline {k:24s} coll {m['collision']:.3f} near {m['near_miss']:.3f} unnec/min "
                     f"{m['unnecessary_per_min']:.2f} v {m['mean_speed']:.2f} v ok {m['mean_speed_ok']:.2f} "
                     f"cut/min {m['cutins_per_min']:.2f} coll/cut {m['coll_per_cutin']:.3f} cue unn/min "
                     f"{m.get('cue_unnec_per_min', 0.0):.2f}")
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
    ap.add_argument("--skip_no_lat", action="store_true", help="grid without the no_lat ablation cells")
    ap.add_argument("--no_hand", action="store_true", help="grid without the hand-controller evaluation (serial)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="closed_loop_objects_out")
    ap.add_argument("--noise", default="none", choices=list(C.NOISE))
    ap.add_argument("--learned", nargs="+", default=["none"],
                    help="learned baselines per draw (closed_loop_learned): bc_gbm bc_mlp bc_tree bc_filt critic fqi iql")
    args = ap.parse_args()
    if args.draws > 0:
        return grid(args)
    env = dict(C.ENV, **C.PRESETS[args.preset])
    nz = C.NOISE[args.noise]
    table, gain, v_top, unsafe, _ = learn(env, range(10_000, 10_000 + args.learn), range(20_000, 20_000 + args.drives),
                                          args.no_lat, noise=nz)
    print(f"\n4. closed loop, {args.eval} held-out seeds")
    for preset in C.eval_presets(args.preset):
        e = dict(C.ENV, **C.PRESETS[preset])
        for name, mk in (("objects (learned)", lambda s: Policy(table, gain, v_top, args.no_lat, env=e)),
                         ("r3", lambda s: C.TrueR3(env=e, seed=s)), ("aeb", lambda s: C.AEB(env=e, seed=s)),
                         ("follow", lambda s: C.Follow(env=e, seed=s))):
            rs = [C.run_episode(s, mk(s), env=e, noise=nz) for s in range(args.eval)]
            m = C.summarize(rs, [rs[0]["policy"]])[rs[0]["policy"]]
            print(f"    {preset:8s} {name:18s} coll {m['collision']:.3f} near {m['near_miss']:.3f} "
                  f"brakes/min {m['brakes_per_min']:.2f} unnec/min {m['unnecessary_per_min']:.2f} v {m['mean_speed']:.2f}")


if __name__ == "__main__":
    main()
