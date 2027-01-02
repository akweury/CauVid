"""Closed-loop pilot (2026-12-23): braking only, a pure ego + lead straight road.

The environment is a pure-Python kinematic simulation (no SUMO): both vehicles drive on speeds the script
commands, so SUMO would add nothing here, and the env runs (and is visualised) anywhere. The frames have the
`simulate.query_world` format (one straight lane along +x, SUMO angle 90), so the same atoms / video builder
(`labels.build_video`) can read them later; the v8 closed loop will run in SUMO.

The lead drives at v_set and brakes at random times (Poisson; drop, decel and hold drawn per event), then
speeds up again. Its speed profile is drawn from the episode seed only, not from the ego, so every policy
meets exactly the same lead behaviour for the same seed (paired comparisons).

The ego is a policy: `act(frames) -> acceleration` from the frames so far (prefix only: causal). Baselines:
  no_brake   cruise at v_set, ignore the lead (lower bound)
  slow       cruise at slow_frac * v_set (safe by construction, slow)
  aeb        cruise; brake hard (aeb_decel) while TTC < aeb_ttc (hand-written emergency braking)
  r3         the demonstrator: rules.R3 on the lead's brake onsets (lag U(0.5, 1.5) s, drop 4 m/s at 3.5 m/s^2),
             cruise otherwise; the demo videos for learning come from this policy
  follow     Krauss-style safe-speed car following with full truth (an expert controller, upper reference)

Per episode: collision (gap <= 0; the episode ends), min gap, min TTC, near miss (TTC < near_ttc), ego brake
onsets, unnecessary brakes (no lead brake onset in the preceding unnecessary_s), hard brakes, mean speed.

  python -m src.exp_roadpp.synth.sumo.closed_loop --episodes 100 --out <dir> [--plot 4]
"""
import argparse
import json
import math
import random
from pathlib import Path

DT = 0.1
LANE, ROAD = "A2B_0", "A2B"
LANE_LEN = 3000.0
CAR = {"cls": "Car", "length": 4.5, "width": 1.8, "height": 1.5}
BRAKE_ON, BRAKE_OFF, ACC_WINDOW, MOV_SPEED = -1.5, -1.0, 5, 0.5    # rules.py / labels.py
MAX_RANGE = 80.0                                                    # observe.MAX_RANGE
R3 = {"lag_s": (0.5, 1.5), "min_speed": 1.5, "speed_drop": 4.0, "decel": 3.5}   # rules.R3

ENV = {
    "duration_s": 60.0, "v_set": 12.0, "gap0_m": (10.0, 25.0), "ego_start_m": 50.0,
    # lead brakes: Poisson rate, first possible at start_s, at least refractory_s apart
    "rate_per_s": 0.08, "start_s": 3.0, "refractory_s": 8.0,
    "drop": (2.0, 4.0), "p_stop": 0.0, "decel": (2.0, 3.5), "hold_s": (1.0, 3.0), "accel_back": 1.5,
    # ego limits and cruise controller
    "ego_a_max": 2.6, "ego_b_max": 8.0, "cruise_gain": 0.5, "cruise_a": 1.0,
    "near_ttc": 1.5, "hard_brake": -4.0, "unnecessary_s": 3.0,
}
# presets: "easy" (default) keeps the lead's brakes within the R3 action (drop <= 4 m/s, decel <= 3.5), so the
# demonstrator is safe; "hard" adds stops and harder brakes (a later level: R3 alone is not enough)
PRESETS = {"easy": {}, "hard": {"drop": (3.0, 6.0), "p_stop": 0.15, "decel": (2.5, 5.0)}}
# (2026-12-24, user) oncoming traffic in the opposite lane (3.5 m to the left), everything else unchanged: cars spawn
# 150-250 m ahead of where a cruising ego would be (world positions independent of the ego: paired across policies),
# drive at their own speed and brake at random like the lead (independent scripts). They can never hit the ego: a
# distractor for the cause search (they approach, slow down, speed up - but not in the ego's lane).
ONC = {"oncoming_rate_per_s": 0.1, "onc_y": 3.5, "onc_spawn_m": (150.0, 250.0), "onc_speed": (10.0, 14.0)}
PRESETS["easy_onc"] = dict(ONC)
PRESETS["hard_onc"] = dict(PRESETS["hard"], **ONC)
# (2026-12-25, user) more cars ahead in the ego's lane, still one lane per direction: a platoon of n_ahead cars in front
# of the lead (gaps U(15, 30) m), each with its own random brake script (same rates as the lead) AND following the car
# in front (Krauss safe speed, as the Follow policy) so the platoon never collides; the lead follows the platoon too, so
# a brake far ahead propagates to the lead (chain). The oncoming lane is kept. "lead" stays the car right in front.
PLT = {"n_ahead": 2, "plt_gap_m": (15.0, 30.0)}
PRESETS["easy_plt"] = dict(ONC, **PLT)
PRESETS["hard_plt"] = dict(PRESETS["hard"], **ONC, **PLT)
# (2026-12-29) cut-ins: cars in an adjacent same-direction lane (2 s visible before their lane change point). A share
# p_cut of them changes into the ego lane in front of a cruising ego (cut_ahead_m ahead, slower than the ego, lateral
# speed cut_lat_v), then drives on with its own brake script, following the car in front; the rest stay in their lane
# (distractors: beside, ahead, slower, but never closing sideways). Now an object that is NOT in my lane can become the
# cause of a collision, so "in my lane" alone no longer separates cause and distractor. As in highway-env, cut-ins are
# placed relative to the ego: each car appears so that at its lane change point its rear is at cut_frac of the current
# ego-lead gap ahead of the ego (speed cut_dv below the ego's); it changes lane only if the gap is >= cut_min_gap_m and
# it would land >= 3 m behind the lead and >= 3 m ahead of the ego (mirror check). Large gaps invite cut-ins. The
# draws (times, fractions, speeds) come from the seed; the positions depend on the ego.
# Oncoming lane kept, no platoon.
CUT = {"cut_rate_per_s": 0.06, "adj_y": -3.5, "p_cut": 0.5, "cut_frac": (0.3, 0.7), "cut_min_gap_m": 8.0,
       "cut_dv": (1.0, 5.0), "cut_lat_v": (0.8, 1.5), "cut_see_s": 2.0}
PRESETS["easy_cut"] = dict(ONC, **CUT)
PRESETS["hard_cut"] = dict(PRESETS["hard"], **ONC, **dict(CUT, cut_frac=(0.2, 0.6), cut_lat_v=(1.0, 2.0)))
# (2026-12-29) perception noise on what the policies (and the learner) see; collisions / metrics use the truth.
# Per frame and object: position jitter (along, across the lane), speed jitter, missed detections. The ego's own speed
# is exact (odometry). Contact with an object is sensed (the hit object is known after a collision).
# (2027-01-01, causal confusion, as de Haan et al. 2019) a nuisance cue that is perfectly correlated with the
# demonstrators' brakes in the learning world and independent of them in the test world: parked cars on the shoulder
# (3.2 m to the right, never in my lane, never hit). cue "brake": one parked car beside the point where the lead is
# cue_after_s into each brake (the lead's path depends on its script only), so it is ahead of me when I brake;
# cue "rand": the same number of parked cars at random places along the route. The rest of the world is exactly the
# oncoming preset (own rng for the cue). Learn in *_cue, evaluate in *_cue and *_cue_rand (eval_as).
CUE = {"cue": "brake", "cue_y": -3.2, "cue_see_m": 40.0, "cue_after_s": 3.0}   # beside the lead 3 s into its brake
PRESETS["easy_cue"] = dict(ONC, **CUE)
PRESETS["hard_cue"] = dict(PRESETS["hard"], **ONC, **CUE)
PRESETS["easy_cue_rand"] = dict(ONC, **dict(CUE, cue="rand"))
PRESETS["hard_cue_rand"] = dict(PRESETS["hard"], **ONC, **dict(CUE, cue="rand"))
# (2027-01-02) the random parked cars farther from the lane (lateral-distance check: does a model use the lateral
# position at all?); the same world otherwise
PRESETS["easy_cue_rand_y8"] = dict(PRESETS["easy_cue_rand"], cue_y=-8.0)
PRESETS["easy_cue_rand_y15"] = dict(PRESETS["easy_cue_rand"], cue_y=-15.0)
# the same worlds without any parked car (the background for the paired difference: extra unnecessary brakes caused
# by the parked cars = unn/min in the world with them - unn/min in the world without them, same seeds)
NOCUE_EVAL = ["easy_nocue", "hard_nocue", "easy_cue_rand", "hard_cue_rand", "easy_cue_rand_y8", "easy_cue_rand_y15"]
PRESETS["easy_cue"]["eval_as"] = ["easy_cue", "hard_cue"] + NOCUE_EVAL
# the control: the same world without the cue (= easy_onc, the same demos / drives), tested in the random-cue world
PRESETS["easy_nocue"] = dict(ONC, eval_as=list(NOCUE_EVAL))
PRESETS["hard_nocue"] = dict(PRESETS["hard_onc"])


def nocue_of(preset):
    """The world without parked cars that `preset` differs from only by them (None: not a cue world)."""
    if not PRESETS.get(preset, {}).get("cue"):
        return None
    return "hard_nocue" if preset.startswith("hard") else "easy_nocue"


# (2027-01-01) highway-env (closed_loop_highway): its own IDM / MOBIL traffic on a multi-lane highway, ego longitudinal
# control only. v_set = highway-env's ego start speed (its traffic drives 20-30 m/s); hard = denser traffic.
HW = {"backend": "highway", "v_set": 25.0, "hw_lanes": 3, "hw_count": 30, "hw_density": 1.0}
PRESETS["easy_hw"] = dict(HW)
PRESETS["hard_hw"] = dict(HW, hw_density=1.6, hw_count=40)


def eval_presets(preset):
    """The presets a model learned in `preset` is evaluated in: itself + its hard version, or its eval_as list."""
    return PRESETS[preset].get("eval_as", [preset, preset.replace("easy", "hard")])


NOISE = {"none": None, "low": {"pos_sd": (0.2, 0.05), "v_sd": 0.1, "p_miss": 0.02},
         "high": {"pos_sd": (0.5, 0.15), "v_sd": 0.3, "p_miss": 0.08}}


def krauss_accel(v, v_front, gap, env, tau=1.0, b=4.5):
    """Acceleration to the Krauss safe speed behind a car (the same model as the Follow policy)."""
    v_safe = v_front + (gap - v_front * tau) / ((v + v_front) / (2 * b) + tau)
    return (max(v_safe, 0.0) - v) / DT


# ------------------------------------------------------------------ the lead's script
def lead_script(seed, env=ENV, salt=17):
    """[(t_start, drop_to, decel, hold_s)] of the lead's brakes, from the seed only."""
    rng = random.Random(seed * 1_000_003 + salt)
    events, t = [], env["start_s"]
    while True:
        t += rng.expovariate(env["rate_per_s"])
        if t >= env["duration_s"] - 2.0:
            return events
        if events and t - events[-1][0] < env["refractory_s"]:
            continue
        stop = rng.random() < env["p_stop"]
        drop = env["v_set"] if stop else rng.uniform(*env["drop"])
        events.append((round(t, 1), max(env["v_set"] - drop, 0.0), rng.uniform(*env["decel"]),
                       rng.uniform(*env["hold_s"])))


class Lead:
    """Speed of the lead per step from its script: brake to the target at decel, hold, speed up again."""

    def __init__(self, events, env=ENV):
        self.events, self.env, self.i, self.phase, self.until = list(events), env, 0, "cruise", None

    def accel(self, t, v):
        e = self.env
        if self.phase == "cruise" and self.i < len(self.events) and t + 1e-6 >= self.events[self.i][0]:
            self.phase = "brake"
        if self.phase == "brake":
            _, target, decel, hold = self.events[self.i]
            if v > target + 1e-6:
                return -min(decel, (v - target) / DT)
            self.phase, self.until = "hold", t + hold
        if self.phase == "hold":
            if t + 1e-6 < self.until:
                return 0.0
            self.phase, self.i = "cruise", self.i + 1
        return min(e["accel_back"], max(e["v_set"] - v, 0.0) / DT)


# ------------------------------------------------------------------ frames (query_world format)
def _veh(pos_front, v, a):
    x = pos_front - CAR["length"] / 2                  # box centre, as query_world gives it
    return {"x": round(x, 3), "y": 0.0, "angle": 90.0, "speed": round(v, 3), "acc": round(a, 3),
            "lane": LANE, "lane_index": 0, "road": ROAD, "signals": 0, "cls": CAR["cls"],
            "length": CAR["length"], "width": CAR["width"], "height": CAR["height"],
            "lane_pos": round(pos_front, 2), "lane_len": LANE_LEN}


def _veh_onc(x_front, v, a, y):
    """An oncoming car (driving towards -x) in the opposite lane."""
    return {"x": round(x_front + CAR["length"] / 2, 3), "y": y, "angle": 270.0, "speed": round(v, 3),
            "acc": round(a, 3), "lane": "B2A_0", "lane_index": 0, "road": "B2A", "signals": 0, "cls": CAR["cls"],
            "length": CAR["length"], "width": CAR["width"], "height": CAR["height"],
            "lane_pos": round(LANE_LEN - x_front, 2), "lane_len": LANE_LEN}


def oncoming_script(seed, env):
    """[(t_spawn, x_front, v_set, brake events)] of the oncoming cars, from the seed only."""
    if not env.get("oncoming_rate_per_s"):
        return []
    rng = random.Random(seed * 7_368_787 + 5)
    out, t = [], 0.0
    while True:
        t += rng.expovariate(env["oncoming_rate_per_s"])
        if t >= env["duration_s"]:
            return out
        v = rng.uniform(*env["onc_speed"])
        x = env["ego_start_m"] + env["v_set"] * t + rng.uniform(*env["onc_spawn_m"])
        e = dict(env, v_set=v, start_s=t + 1.0)
        out.append((round(t, 1), x, v, lead_script(seed * 131 + len(out), e, salt=99)))


def cutin_script(seed, env):
    """[(t_spawn, gap fraction, speed below the ego, lat_v or None (stays), brake events)] of the adjacent-lane cars."""
    if not env.get("cut_rate_per_s"):
        return []
    rng = random.Random(seed * 9_176_431 + 11)
    out, t = [], 0.0
    while True:
        t += rng.expovariate(env["cut_rate_per_s"])
        t_lc = t + env["cut_see_s"]
        if t_lc >= env["duration_s"] - 3.0:
            return out
        frac, dv = rng.uniform(*env["cut_frac"]), rng.uniform(*env["cut_dv"])
        cut = rng.random() < env["p_cut"]
        lat_v = rng.uniform(*env["cut_lat_v"])
        out.append((round(t, 1), frac, dv, lat_v if cut else None, seed * 151 + len(out)))


def cue_script(seed, env, events, pl0):
    """Front x of the parked cars (cue presets): beside the lead's position at each brake start ("brake"), or the same
    number at random places along the route ("rand"). The lead's path is simulated from its script alone."""
    if not env.get("cue"):
        return []
    assert not env.get("n_ahead"), "cue presets: the lead must follow its script only"
    if env["cue"] == "rand":
        rng = random.Random(seed * 4_256_233 + 13)
        return sorted(rng.uniform(pl0 + 20.0, pl0 + env["v_set"] * env["duration_s"]) for _ in events)
    lead, x, v, out, starts = Lead(events, env), pl0, env["v_set"], [], [e[0] + env["cue_after_s"] for e in events]
    for k in range(int(round(env["duration_s"] / DT)) + 1):
        t = round(k * DT, 1)
        if starts and abs(t - starts[0]) < DT / 2:
            out.append(x)
            starts.pop(0)
        v = max(v + lead.accel(t, v) * DT, 0.0)
        x += v * DT
    return out


def overlap(a, b):
    """Boxes of two vehicles overlap (all headings are along +-x here)."""
    return (abs(a["x"] - b["x"]) < (a["length"] + b["length"]) / 2 - 1e-9
            and abs(a["y"] - b["y"]) < (a["width"] + b["width"]) / 2 - 1e-9)


def gap_of(w):
    e, l = w["veh"]["ego"], w["veh"]["lead"]
    return l["lane_pos"] - l["length"] - e["lane_pos"]


def ttc_of(w):
    e, l = w["veh"]["ego"], w["veh"]["lead"]
    closing = e["speed"] - l["speed"]
    return gap_of(w) / closing if closing > 1e-3 else math.inf


def front_of(w, ego="ego"):
    """The nearest vehicle ahead whose box overlaps the ego's lane sideways (perception: no 'lead' label), or None."""
    e, best = w["veh"][ego], None
    for i, o in w["veh"].items():
        if i == ego or o["angle"] != e["angle"] or abs(o["y"] - e["y"]) >= (o["width"] + e["width"]) / 2:
            continue
        g = o["lane_pos"] - o["length"] - e["lane_pos"]      # as gap_of (same-direction vehicles)
        if g > -e["length"] and (best is None or g < best[0]):
            best = (g, i)
    return best


def ttc_all(w):
    """TTC to the nearest vehicle ahead in my lane (truth; any vehicle, not only the lead)."""
    f = front_of(w)
    if f is None:
        return math.inf
    closing = w["veh"]["ego"]["speed"] - w["veh"][f[1]]["speed"]
    return max(f[0], 0.0) / closing if closing > 1e-3 else math.inf


def noisy(w, rng, nz, prev=None):
    """What the ego sees of frame w: jittered positions / speeds of the other vehicles, some missed. Their acceleration
    is not seen: it is the difference of the observed speeds (prev: id -> (t, observed speed), updated here)."""
    if not nz:
        return w
    out = dict(w, veh={"ego": w["veh"]["ego"]})
    prev = {} if prev is None else prev
    for i, o in w["veh"].items():
        if i == "ego" or rng.random() < nz["p_miss"]:
            continue
        dx, dy = rng.gauss(0.0, nz["pos_sd"][0]), rng.gauss(0.0, nz["pos_sd"][1])
        v = max(o["speed"] + rng.gauss(0.0, nz["v_sd"]), 0.0)
        t0, v0 = prev.get(i, (None, None))
        acc = (v - v0) / (w["t"] - t0) if t0 is not None and w["t"] > t0 else 0.0
        prev[i] = (w["t"], v)
        out["veh"][i] = dict(o, x=o["x"] + dx, y=o["y"] + dy, lane_pos=o["lane_pos"] + dx, speed=v, acc=round(acc, 3))
    return out


def progress(n, total, t0, what="jobs", extra=""):
    """One progress line: done / total, elapsed, ETA (linear), wall clock."""
    import time
    el = time.time() - t0
    eta = el / n * (total - n) if n else float("nan")
    return (f"  {n}/{total} {what} ({100 * n / total:.0f}%) elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min "
            f"[{time.strftime('%H:%M')}]{(' ' + extra) if extra else ''}")


# ------------------------------------------------------------------ policies
class Cruise:
    name = "no_brake"

    def __init__(self, env=ENV, frac=1.0, seed=0):
        self.env, self.v_set = env, env["v_set"] * frac

    def cruise(self, v):
        e = self.env
        return max(-e["cruise_a"], min(e["cruise_a"], e["cruise_gain"] * (self.v_set - v)))

    def act(self, frames):
        return self.cruise(frames[-1]["veh"]["ego"]["speed"])


class Slow(Cruise):
    name = "slow"

    def __init__(self, env=ENV, seed=0, frac=0.6):
        super().__init__(env, frac)


class AEB(Cruise):
    name = "aeb"

    def __init__(self, env=ENV, seed=0, ttc_on=2.0, ttc_off=3.0, decel=6.0):
        super().__init__(env)
        self.ttc_on, self.ttc_off, self.decel, self.on = ttc_on, ttc_off, decel, False

    def act(self, frames):
        ttc = ttc_of(frames[-1])
        self.on = ttc < (self.ttc_off if self.on else self.ttc_on)
        return -self.decel if self.on else self.cruise(frames[-1]["veh"]["ego"]["speed"])


class BrakeOnsets:
    """Brake onsets of a vehicle as rules.RuleEngine._brake_onsets sees them (mean acc of the last steps)."""

    def __init__(self):
        self.hist, self.braking = [], False

    def step(self, v):
        self.hist.append(v["acc"])
        del self.hist[:-ACC_WINDOW]
        acc = sum(self.hist) / len(self.hist)
        if self.braking:
            if acc > BRAKE_OFF or v["speed"] < MOV_SPEED:
                self.braking = False
            return False
        if acc < BRAKE_ON and v["speed"] >= MOV_SPEED:
            self.braking = True
            return True
        return False


class Braker(Cruise):
    """Cruise + a brake action (rules.R3's: drop speed_drop m/s at decel, then hold the speed while the lead is
    slower; a new trigger during the hold brakes again) started at scheduled times. Subclasses
    schedule brakes in `trigger(frames, t)`; a learned rule list plugs in the same way."""

    def __init__(self, env=ENV, seed=0):
        super().__init__(env)
        self.rng, self.pending, self.target, self.hold = random.Random(seed * 7_919 + 3), [], None, False

    def trigger(self, frames, t):
        return []

    def act(self, frames):
        w = frames[-1]
        t, v = w["t"], w["veh"]["ego"]["speed"]
        self.pending += self.trigger(frames, t)
        due = [s for s in self.pending if s <= t + 1e-6]
        self.pending = [s for s in self.pending if s > t + 1e-6]
        if due and self.target is None and v >= R3["min_speed"]:
            self.hold = False
            self.target = max(v - R3["speed_drop"], 0.0)
        if self.target is not None:
            if v > self.target + 1e-6:
                return -min(R3["decel"], (v - self.target) / DT)
            self.target, self.hold = None, True
        if self.hold:       # the action's hold: keep the speed while the lead ahead is slower (observed)
            vl = self.front_speed(w)
            if vl is not None and vl < v - 0.1:
                return 0.0
            self.hold = False
        return self.cruise(v)

    def front_speed(self, w):
        lead = w["veh"].get("lead")
        return None if lead is None else lead["speed"]


class TrueR3(Braker):
    name = "r3"

    def __init__(self, env=ENV, seed=0):
        super().__init__(env, seed)
        self.onsets = BrakeOnsets()

    def trigger(self, frames, t):
        w = frames[-1]
        e, l = w["veh"]["ego"], w["veh"]["lead"]
        new = self.onsets.step(l)
        moving = e["speed"] >= MOV_SPEED and e["acc"] > BRAKE_OFF       # rules.is_mov
        if new and moving and 0 < l["lane_pos"] - e["lane_pos"] <= MAX_RANGE:
            return [t + self.rng.uniform(*R3["lag_s"])]
        return []


class Follow(Cruise):
    """Krauss safe speed v_safe = v_l + (g - v_l tau) / ((v + v_l) / (2 b) + tau), with full truth."""
    name = "follow"

    def __init__(self, env=ENV, seed=0, tau=1.0, b=4.5):
        super().__init__(env)
        self.tau, self.b = tau, b

    def act(self, frames):
        w = frames[-1]
        v, vl, g = w["veh"]["ego"]["speed"], w["veh"]["lead"]["speed"], gap_of(w)
        v_safe = vl + (g - vl * self.tau) / ((v + vl) / (2 * self.b) + self.tau)
        target = min(self.v_set, max(v_safe, 0.0))
        a = (target - v) / DT
        return max(-self.env["ego_b_max"], min(self.cruise(v) if target >= self.v_set else a, self.env["ego_a_max"]))


# (2026-12-29) the same controllers WITHOUT the privileged 'lead' label: the car they react to is selected from what is
# seen (the nearest vehicle ahead overlapping my lane). Identical to the originals when the lead is the only such car
# (easy / hard / *_onc / *_plt); they also react to cut-in cars once those overlap my lane.
class AEBp(AEB):
    name = "aeb_p"

    def act(self, frames):
        w = frames[-1]
        f, v = front_of(w), w["veh"]["ego"]["speed"]
        ttc = math.inf
        if f is not None:
            closing = v - w["veh"][f[1]]["speed"]
            ttc = max(f[0], 0.0) / closing if closing > 1e-3 else math.inf
        self.on = ttc < (self.ttc_off if self.on else self.ttc_on)
        return -self.decel if self.on else self.cruise(v)


class R3p(Braker):
    name = "r3_p"

    def __init__(self, env=ENV, seed=0):
        super().__init__(env, seed)
        self.onsets = {}

    def trigger(self, frames, t):
        w = frames[-1]
        e = w["veh"]["ego"]
        new = {i: self.onsets.setdefault(i, BrakeOnsets()).step(o) for i, o in w["veh"].items() if i != "ego"}
        f = front_of(w)
        moving = e["speed"] >= MOV_SPEED and e["acc"] > BRAKE_OFF
        if f is not None and new.get(f[1]) and moving and 0 < f[0] + CAR["length"] <= MAX_RANGE:
            return [t + self.rng.uniform(*R3["lag_s"])]
        return []

    def front_speed(self, w):
        f = front_of(w)
        return None if f is None else w["veh"][f[1]]["speed"]


class Followp(Follow):
    name = "follow_p"

    def act(self, frames):
        w = frames[-1]
        f, v = front_of(w), w["veh"]["ego"]["speed"]
        if f is None:
            return self.cruise(v)
        vl, g = w["veh"][f[1]]["speed"], max(f[0], 0.0)
        v_safe = vl + (g - vl * self.tau) / ((v + vl) / (2 * self.b) + self.tau)
        target = min(self.v_set, max(v_safe, 0.0))
        return max(-self.env["ego_b_max"], min(self.cruise(v) if target >= self.v_set else (target - v) / DT,
                                               self.env["ego_a_max"]))


class FollowOracle(Follow):
    """Upper reference for cut-ins (truth, privileged): Krauss behind the nearest car ahead that overlaps my lane OR
    is moving sideways towards it (its true lateral speed); shows that the cut-in env is solvable."""
    name = "follow_oracle"

    def __init__(self, env=ENV, seed=0, tau=1.0, b=4.5):
        super().__init__(env, seed, tau, b)
        self.prev_y = {}

    def act(self, frames):
        w = frames[-1]
        e, v = w["veh"]["ego"], w["veh"]["ego"]["speed"]
        best = None
        for i, o in w["veh"].items():
            if i == "ego" or o["angle"] != e["angle"]:
                continue
            vy = (o["y"] - self.prev_y.get(i, o["y"])) / DT
            self.prev_y[i] = o["y"]
            inl = abs(o["y"] - e["y"]) < (o["width"] + e["width"]) / 2
            if not inl and not (vy * (e["y"] - o["y"]) > 0.05):
                continue
            g = (o["x"] - o["length"] / 2) - (e["x"] + e["length"] / 2)
            if g > 0 and (best is None or g < best[0]):
                best = (g, o["speed"])
        if best is None:
            return self.cruise(v)
        g, vl = best
        v_safe = vl + (g - vl * self.tau) / ((v + vl) / (2 * self.b) + self.tau)
        target = min(self.v_set, max(v_safe, 0.0))
        return max(-self.env["ego_b_max"], min(self.cruise(v) if target >= self.v_set else (target - v) / DT,
                                               self.env["ego_a_max"]))


POLICIES = {p.name: p for p in (Cruise, Slow, AEB, TrueR3, Follow, AEBp, R3p, Followp, FollowOracle)}


# ------------------------------------------------------------------ one episode
def run_episode(seed, policy, env=ENV, keep_frames=False, noise=None, stop_s=None):
    """noise: a NOISE entry; the policy (and the kept frames, i.e. what a learner sees) get the noisy view.
    stop_s: end the episode at this time (counterfactual forks, closed_loop_fork); the world is the same up to it."""
    if env.get("backend") == "highway":
        from src.exp_roadpp.synth.sumo import closed_loop_highway as HWE
        return HWE.run_episode(seed, policy, env, keep_frames, noise, stop_s)
    rng = random.Random(seed * 2_654_435 + 1)
    nrng = random.Random(seed * 3_141_593 + 7)
    gap0 = rng.uniform(*env["gap0_m"])
    events = lead_script(seed, env)
    lead = Lead(events, env)
    pe, pl = env["ego_start_m"], env["ego_start_m"] + gap0 + CAR["length"]
    ve = vl = env["v_set"]
    ae = al = 0.0
    frames, n = [], int(round(env["duration_s"] / DT))
    ego_on, lead_on = BrakeOnsets(), BrakeOnsets()
    ego_onsets, lead_onsets, hard, collided_t = [], [], 0, None
    onc_plan, onc = oncoming_script(seed, env), {}       # id -> [x_front, v, a, Lead controller]
    plt, x = [], pl                                       # platoon ahead of the lead: [x_front, v, a, Lead], near first
    for i in range(env.get("n_ahead", 0)):
        x += rng.uniform(*env["plt_gap_m"]) + CAR["length"]
        plt.append([x, env["v_set"], 0.0, Lead(lead_script(seed * 7 + i + 1, env, salt=31 + i), env)])
    plt_coll = 0
    cut_plan, cut = cutin_script(seed, env), {}           # id -> [x_front, y, v, a, Lead, lat_v or None, t_lc]
    cut_starts, obs, hit, nprev = [], [], None, {}
    fr_on, front_onsets = {}, []                  # brake onsets of whichever vehicle is truly in front of me
    parked, cue_onsets = cue_script(seed, env, events, pl), []    # front x of the parked cars; my brakes next to one
    for k in range(n + 1):
        t = round(k * DT, 1)
        for i, (ts, x0, v0, ev) in enumerate(onc_plan):
            if f"onc{i}" not in onc and abs(t - ts) < DT / 2:
                onc[f"onc{i}"] = [x0, v0, 0.0, Lead(ev, dict(env, v_set=v0))]
        for i in [i for i, o in onc.items() if o[0] < pe - 100.0]:
            del onc[i]
        w = {"t": t, "dt": DT, "veh": {"ego": _veh(pe, ve, ae), "lead": _veh(pl, vl, al)}, "ped": {}, "tl": None}
        for i, o in onc.items():
            w["veh"][i] = _veh_onc(o[0], o[1], o[2], env.get("onc_y", 3.5))
        for i, c in enumerate(plt):
            w["veh"][f"fw{i + 1}"] = _veh(c[0], c[1], c[2])
        for i, xp in enumerate(parked):
            if pe - 100.0 < xp < pe + 250.0:
                w["veh"][f"park{i}"] = dict(_veh(xp, 0.0, 0.0), y=env["cue_y"], lane="shoulder", lane_index=-1)
        for i, (ts, frac, dv, lv, ss) in enumerate(cut_plan):
            if f"cut{i}" not in cut and abs(t - ts) < DT / 2:
                v0 = max(ve - dv, 2.0)                      # slower than me; at the change point its rear at frac x gap
                x0 = pe + frac * max(pl - CAR["length"] - pe, 0.0) + CAR["length"] - (v0 - ve) * env["cut_see_s"]
                if any(abs(c2[0] - x0) < 2 * CAR["length"] + 5.0 for c2 in cut.values() if c2[1] == env["adj_y"]):
                    continue                                # no room in the adjacent lane: this car does not appear
                e = dict(env, v_set=v0, start_s=ts + env["cut_see_s"] + 3.0)
                cut[f"cut{i}"] = [x0, env["adj_y"], v0, 0.0, Lead(lead_script(ss, e, salt=77), e), lv,
                                  ts + env["cut_see_s"]]
        for i in [i for i, c in cut.items() if c[0] < pe - 100.0]:
            del cut[i]
        for i, c in cut.items():
            if c[5] is not None and abs(t - c[6]) < DT / 2:          # the lane change starts: room before the lead
                ahead_x = [pl] + [c2[0] for c2 in cut.values() if c2 is not c and c2[1] > env["adj_y"] / 2
                                  and c2[0] > c[0] - CAR["length"]]       # in-lane cars at or ahead of its spot
                behind_x = [c2[0] for c2 in cut.values() if c2 is not c and c2[1] > env["adj_y"] / 2 and c2[0] <= c[0]]
                if (c[0] > min(ahead_x) - CAR["length"] - 3.0 or c[0] - CAR["length"] - pe < 3.0     # mirror check
                        or any(c[0] - CAR["length"] - x2 < 3.0 for x2 in behind_x)
                        or pl - CAR["length"] - pe < env["cut_min_gap_m"]):
                    c[5] = None                                     # no room: stays in its lane
                else:
                    cut_starts.append(t)
            w["veh"][i] = dict(_veh(c[0], c[2], c[3]), y=round(c[1], 3))
        plt_coll += bool(plt) and plt[0][0] - CAR["length"] - pl <= 0     # the lead into the platoon
        frames.append(w)
        obs.append(noisy(w, nrng, noise, nprev))
        for i, o in w["veh"].items():
            if i != "ego":
                fr_on.setdefault(i, BrakeOnsets())
                if fr_on[i].step(o):
                    f_ = front_of(w)
                    if f_ is not None and f_[1] == i:
                        front_onsets.append(t)
        if ego_on.step(w["veh"]["ego"]):
            ego_onsets.append(t)
            if any(0.0 < xp - CAR["length"] - pe <= env.get("cue_see_m", 0.0) for xp in parked):
                cue_onsets.append(t)
        if lead_on.step(w["veh"]["lead"]):
            lead_onsets.append(t)
        if gap_of(w) <= 0.0:
            collided_t, hit = t, "lead"
            break
        hit = next((i for i, o in w["veh"].items() if i not in ("ego", "lead") and overlap(w["veh"]["ego"], o)), None)
        if hit is not None:
            collided_t = t
            break
        if k == n or (stop_s is not None and t >= stop_s - 1e-9):
            break
        ae = max(-env["ego_b_max"], min(env["ego_a_max"], policy.act(obs)))
        ae = max(ae, -ve / DT)                              # no reversing
        hard += ae <= env["hard_brake"]
        al = lead.accel(t, vl)
        if plt:                                             # the lead follows the platoon
            al = max(-env["ego_b_max"], min(al, krauss_accel(vl, plt[0][1], plt[0][0] - CAR["length"] - pl, env)))
        for i in range(len(plt) - 1, -1, -1):               # front car first
            c = plt[i]
            c[2] = c[3].accel(t, c[1])
            if i + 1 < len(plt):
                f = plt[i + 1]
                c[2] = max(-env["ego_b_max"], min(c[2], krauss_accel(c[1], f[1], f[0] - CAR["length"] - c[0], env)))
        for i, c in enumerate(plt):
            c[1] = max(c[1] + c[2] * DT, 0.0)
            c[0] += c[1] * DT
            front = plt[i + 1][0] if i + 1 < len(plt) else None
            plt_coll += front is not None and front - CAR["length"] - c[0] <= 0
        ve, vl = max(ve + ae * DT, 0.0), max(vl + al * DT, 0.0)
        pe, pl = pe + ve * DT, pl + vl * DT                 # Euler, as SUMO's default
        for o in onc.values():
            o[2] = o[3].accel(t, o[1])
            o[1] = max(o[1] + o[2] * DT, 0.0)
            o[0] -= o[1] * DT
        for i, c in cut.items():                            # cut-in cars: own script; once changing, follow the car ahead
            c[3] = c[4].accel(t, c[2])
            if c[5] is not None and t + 1e-6 >= c[6]:
                fr = [(x2, v2) for x2, v2 in [(pl, vl)] + [(c2[0], c2[2]) for i2, c2 in cut.items()
                      if i2 != i and c2[5] is not None and t + 1e-6 >= c2[6]] if x2 > c[0]]
                if fr:
                    x2, v2 = min(fr)
                    c[3] = max(-env.get("cut_b_max", 4.5), min(c[3], krauss_accel(c[2], v2, x2 - CAR["length"] - c[0], env)))
                c[1] = min(c[1] + c[5] * DT, 0.0) if c[1] < 0 else max(c[1] - c[5] * DT, 0.0)
            c[2] = max(c[2] + c[3] * DT, 0.0)
            c[0] += c[2] * DT
    gaps = [gap_of(w) for w in frames]
    ttcs = [ttc_all(w) for w in frames]
    causes = sorted(lead_onsets + cut_starts + front_onsets)
    unnec = [t for t in ego_onsets if not any(0.0 <= t - s <= env["unnecessary_s"] for s in causes)]
    dur = frames[-1]["t"]
    res = {"seed": seed, "policy": policy.name, "gap0": round(gap0, 2), "collided": collided_t is not None,
           "t_collision": collided_t, "min_gap": round(min(gaps), 2), "min_ttc": round(min(ttcs), 2),
           "near_miss": min(ttcs) < env["near_ttc"], "ego_brakes": ego_onsets, "lead_brakes": lead_onsets,
           "unnecessary": len(unnec), "hard_brake_steps": hard,
           "cue_unnecessary": sum(t in cue_onsets for t in unnec),
           "mean_speed": round((frames[-1]["veh"]["ego"]["lane_pos"] - env["ego_start_m"]) / max(dur, DT), 3),
           "duration": dur, "platoon_collisions": plt_coll, "hit": hit, "cut_starts": cut_starts,
           "hit_cut": bool(hit and hit.startswith("cut")), "lead_events": [list(map(lambda x: round(x, 2), e)) for e in events]}
    if keep_frames:
        res["frames"] = obs              # what the ego saw (= the truth without noise)
    return res


def summarize(results, policies):
    out = {}
    for p in policies:
        rs = [r for r in results if r["policy"] == p]
        m = len(rs)
        out[p] = {"n": m, "collision": sum(r["collided"] for r in rs) / m,
                  "near_miss": sum(r["near_miss"] or r["collided"] for r in rs) / m,
                  "brakes_per_min": sum(len(r["ego_brakes"]) for r in rs) / sum(r["duration"] for r in rs) * 60,
                  "unnecessary_per_min": sum(r["unnecessary"] for r in rs) / sum(r["duration"] for r in rs) * 60,
                  "hard_brake_s_per_min": sum(r["hard_brake_steps"] for r in rs) * DT
                  / sum(r["duration"] for r in rs) * 60,
                  "mean_speed": sum(r["mean_speed"] for r in rs) / m,
                  # (2026-12-29) speed over the collision-free episodes (a crash keeps the pre-crash speed otherwise);
                  # cut-in exposure depends on the policy (gap-relative cut-ins): per minute and collisions per cut-in
                  "mean_speed_ok": (sum(r["mean_speed"] for r in rs if not r["collided"])
                                    / max(sum(not r["collided"] for r in rs), 1)),
                  "cutins_per_min": sum(len(r.get("cut_starts", [])) for r in rs) / sum(r["duration"] for r in rs) * 60,
                  # (2027-01-01) unnecessary brakes with a parked car (the nuisance cue) 0-40 m ahead
                  "cue_unnec_per_min": sum(r.get("cue_unnecessary", 0) for r in rs) / sum(r["duration"] for r in rs) * 60,
                  "coll_per_cutin": (sum(r.get("hit_cut", False) for r in rs)
                                     / max(sum(len(r.get("cut_starts", [])) for r in rs), 1))}
    return out


# ------------------------------------------------------------------ plots
COLORS = {"ego": "#257de0", "lead": "#f47230"}          # dataviz reference palette, slots 1-2


def plot_episode(eps, path):
    """One column per policy for the same seed: speeds, gap, ego acceleration; lead brake onsets dashed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(eps), figsize=(3.2 * len(eps), 6.4), sharex=True, squeeze=False)
    for j, r in enumerate(eps):
        fr = r["frames"]
        t = [w["t"] for w in fr]
        ax = axes[0][j]
        ax.plot(t, [w["veh"]["lead"]["speed"] for w in fr], color=COLORS["lead"], lw=1.5, label="lead")
        ax.plot(t, [w["veh"]["ego"]["speed"] for w in fr], color=COLORS["ego"], lw=1.5, label="ego")
        ax.set_title(f"{r['policy']}" + ("  COLLISION" if r["collided"] else ""), fontsize=9,
                     color="#dc3c3d" if r["collided"] else "#191919")
        axes[1][j].plot(t, [gap_of(w) for w in fr], color="#191919", lw=1.2)
        axes[1][j].axhline(0, color="#999999", lw=0.8)
        axes[2][j].plot(t, [w["veh"]["ego"]["acc"] for w in fr], color=COLORS["ego"], lw=1.2)
        for s in r["lead_brakes"]:
            for i in range(3):
                axes[i][j].axvline(s, color=COLORS["lead"], lw=0.8, ls="--", alpha=0.7)
        for s in r["ego_brakes"]:
            axes[2][j].plot([s], [0], marker="v", color=COLORS["ego"], ms=6)
        if r["collided"]:
            for i in range(3):
                axes[i][j].axvline(r["t_collision"], color="#dc3c3d", lw=1.2)
        for i in range(3):
            axes[i][j].grid(alpha=0.25, lw=0.5)
            axes[i][j].spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("speed [m/s]")
    axes[1][0].set_ylabel("gap [m]")
    axes[2][0].set_ylabel("ego acc [m/s²]")
    for j in range(len(eps)):
        axes[2][j].set_xlabel("t [s]")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"seed {eps[0]['seed']}: dashed = lead brake onset, ▼ = ego brake onset", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_summary(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summ)
    keys = [("collision", "collision rate"), ("near_miss", "near miss or collision"),
            ("unnecessary_per_min", "unnecessary brakes / min"), ("mean_speed", "mean speed [m/s]")]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 2.8))
    for ax, (k, lab) in zip(axes, keys):
        vals = [summ[p][k] for p in names]
        ax.barh(names, vals, color="#257de0", height=0.6)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color="#191919")
        ax.set_title(lab, fontsize=9)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", type=int, default=0, help="episode plots for the first N seeds")
    ap.add_argument("--preset", default="easy", choices=list(PRESETS))
    args = ap.parse_args()
    env = dict(ENV, **PRESETS[args.preset])
    pols = args.policies.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for s in range(args.seed0, args.seed0 + args.episodes):
        eps = [run_episode(s, POLICIES[p](env=env, seed=s), env=env, keep_frames=s < args.seed0 + args.plot)
               for p in pols]
        if s < args.seed0 + args.plot:
            plot_episode(eps, out / f"episode_{s:04d}.png")
        for r in eps:
            r.pop("frames", None)
        results += eps
    summ = summarize(results, pols)
    (out / "episodes.json").write_text(json.dumps(results))
    (out / "summary.json").write_text(json.dumps({"env": env, "preset": args.preset, "summary": summ}, indent=1))
    plot_summary(summ, out / "summary.png")
    print(f"{'policy':10s} {'coll':>6s} {'near':>6s} {'brk/min':>8s} {'unnec/min':>9s} {'hard s/min':>10s} {'v':>6s}")
    for p, m in summ.items():
        print(f"{p:10s} {m['collision']:6.2f} {m['near_miss']:6.2f} {m['brakes_per_min']:8.2f} "
              f"{m['unnecessary_per_min']:9.2f} {m['hard_brake_s_per_min']:10.2f} {m['mean_speed']:6.2f}")


if __name__ == "__main__":
    main()
