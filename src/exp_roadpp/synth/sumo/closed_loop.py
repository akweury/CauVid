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


def gap_of(w):
    e, l = w["veh"]["ego"], w["veh"]["lead"]
    return l["lane_pos"] - l["length"] - e["lane_pos"]


def ttc_of(w):
    e, l = w["veh"]["ego"], w["veh"]["lead"]
    closing = e["speed"] - l["speed"]
    return gap_of(w) / closing if closing > 1e-3 else math.inf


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
            lead = w["veh"].get("lead")
            if lead is not None and lead["speed"] < v - 0.1:
                return 0.0
            self.hold = False
        return self.cruise(v)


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


POLICIES = {p.name: p for p in (Cruise, Slow, AEB, TrueR3, Follow)}


# ------------------------------------------------------------------ one episode
def run_episode(seed, policy, env=ENV, keep_frames=False):
    rng = random.Random(seed * 2_654_435 + 1)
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
        plt_coll += bool(plt) and plt[0][0] - CAR["length"] - pl <= 0     # the lead into the platoon
        frames.append(w)
        if ego_on.step(w["veh"]["ego"]):
            ego_onsets.append(t)
        if lead_on.step(w["veh"]["lead"]):
            lead_onsets.append(t)
        if gap_of(w) <= 0.0:
            collided_t = t
            break
        if k == n:
            break
        ae = max(-env["ego_b_max"], min(env["ego_a_max"], policy.act(frames)))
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
    gaps = [gap_of(w) for w in frames]
    ttcs = [ttc_of(w) for w in frames]
    unnec = [t for t in ego_onsets if not any(0.0 <= t - s <= env["unnecessary_s"] for s in lead_onsets)]
    dur = frames[-1]["t"]
    res = {"seed": seed, "policy": policy.name, "gap0": round(gap0, 2), "collided": collided_t is not None,
           "t_collision": collided_t, "min_gap": round(min(gaps), 2), "min_ttc": round(min(ttcs), 2),
           "near_miss": min(ttcs) < env["near_ttc"], "ego_brakes": ego_onsets, "lead_brakes": lead_onsets,
           "unnecessary": len(unnec), "hard_brake_steps": hard,
           "mean_speed": round((frames[-1]["veh"]["ego"]["lane_pos"] - env["ego_start_m"]) / max(dur, DT), 3),
           "duration": dur, "platoon_collisions": plt_coll, "lead_events": [list(map(lambda x: round(x, 2), e)) for e in events]}
    if keep_frames:
        res["frames"] = frames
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
                  "mean_speed": sum(r["mean_speed"] for r in rs) / m}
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
