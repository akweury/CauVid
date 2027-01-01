"""highway-env as an environment we did not build (2027-01-01): the same closed-loop interface as closed_loop.py.

highway-env (Leurent 2018, github.com/Farama-Foundation/HighwayEnv) simulates a multi-lane highway with IDM car
following and MOBIL lane changes, so slower cars ahead and cut-ins arise from its own traffic model, not from scripts
of ours. The ego is its continuous-action vehicle with longitudinal control only (steering 0: it keeps its lane on the
straight road); every 0.1 s a policy returns an acceleration, exactly as in closed_loop.run_episode. Each step is
converted into our frame format (box centre x / y, heading angle in degrees with 90 = along the road, speed, acc,
length / width), so the rule learner, the learned baselines, the grid and the counterfactual fork tests run unchanged.
Collision = highway-env's own crash flag of the ego (box overlap of its rotated rectangles).

Not installed in the cauvid-pipeline image: `pip install highway-env==1.12.2 gymnasium==1.0.0` (the grid script does
this inside the container when a highway preset is run).
"""
import math
import random

import numpy as np

from src.exp_roadpp.synth.sumo import closed_loop as C

VIEW_BACK, VIEW_AHEAD = 60.0, 120.0     # vehicles put into a frame (metres behind / ahead of the ego)


def make_env(env, seed):
    import gymnasium as gym
    import highway_env  # noqa: F401  (registers the envs)
    cfg = {"action": {"type": "ContinuousAction", "longitudinal": True, "lateral": False,
                      "acceleration_range": [-env["ego_b_max"], env["ego_a_max"]]},
           "simulation_frequency": int(round(1 / C.DT)), "policy_frequency": int(round(1 / C.DT)),
           "lanes_count": env["hw_lanes"], "vehicles_count": env["hw_count"], "vehicles_density": env["hw_density"],
           "duration": env["duration_s"] + 1.0, "offscreen_rendering": True, "ego_spacing": env.get("hw_ego_spacing", 2)}
    e = gym.make("highway-v0", config=cfg)
    e.reset(seed=int(seed) % (2 ** 31 - 1))
    return e


def _frame(u, t, ids, x0):
    """Our frame (closed_loop format) of the highway-env road u at time t; ids: python id -> our name."""
    ego = u.vehicle
    w = {"t": t, "dt": C.DT, "veh": {}, "ped": {}, "tl": None}
    for v in u.road.vehicles:
        dx = v.position[0] - ego.position[0]
        if v is not ego and not (-VIEW_BACK <= dx <= VIEW_AHEAD):
            continue
        name = "ego" if v is ego else ids.setdefault(id(v), f"v{len(ids)}")
        li = v.lane_index[2] if v.lane_index else -1
        ang = 90.0 - math.degrees(v.heading)     # our convention: 90 = +x (sin / cos of it = heading vector)
        a = float(v.action.get("acceleration", 0.0)) if isinstance(v.action, dict) else 0.0
        w["veh"][name] = {"x": round(float(v.position[0]), 3), "y": round(float(v.position[1]), 3), "angle": round(ang, 3),
                          "speed": round(float(v.speed), 3), "acc": round(a, 3), "lane": f"hw_{li}", "lane_index": li,
                          "road": "hw", "signals": 0, "cls": "Car", "length": float(v.LENGTH), "width": float(v.WIDTH),
                          "height": 1.5, "lane_pos": round(float(v.position[0]) - x0 + v.LENGTH / 2, 3),
                          "lane_len": 1e6}
    return w


def _front(w):
    """The nearest vehicle ahead whose box overlaps my lane sideways (as closed_loop.front_of, any heading ~ along)."""
    e, best = w["veh"]["ego"], None
    for i, o in w["veh"].items():
        if i == "ego" or abs(o["y"] - e["y"]) >= (o["width"] + e["width"]) / 2:
            continue
        g = (o["x"] - o["length"] / 2) - (e["x"] + e["length"] / 2)
        if g > -e["length"] and (best is None or g < best[0]):
            best = (g, i)
    return best


def _ttc(w):
    f = _front(w)
    if f is None:
        return math.inf
    closing = w["veh"]["ego"]["speed"] - w["veh"][f[1]]["speed"]
    return max(f[0], 0.0) / closing if closing > 1e-3 else math.inf


def run_episode(seed, policy, env, keep_frames=False, noise=None, stop_s=None):
    """As closed_loop.run_episode, on highway-env."""
    he = make_env(env, seed)
    u = he.unwrapped
    nrng = random.Random(seed * 3_141_593 + 7)
    lo, hi = -env["ego_b_max"], env["ego_a_max"]
    ids, frames, obs, nprev = {}, [], [], {}
    x0 = float(u.vehicle.position[0])
    ego_on, fr_on = C.BrakeOnsets(), {}
    ego_onsets, front_onsets, cut_starts, hard = [], [], [], 0
    collided_t, hit, prev_front, lane_of = None, None, None, {}
    n = int(round(env["duration_s"] / C.DT))
    for k in range(n + 1):
        t = round(k * C.DT, 1)
        w = _frame(u, t, ids, x0)
        frames.append(w)
        obs.append(C.noisy(w, nrng, noise, nprev))
        f = _front(w)
        # cut-in: a car becomes the one in front of me right after it was in another lane (its own lane change)
        if f is not None and f[1] != prev_front and lane_of.get(f[1], w["veh"][f[1]]["lane_index"]) != \
                w["veh"]["ego"]["lane_index"] and f[0] < 40.0:
            cut_starts.append(t)
        prev_front = f[1] if f is not None else None
        lane_of = {i: o["lane_index"] for i, o in w["veh"].items()}
        for i, o in w["veh"].items():
            if i != "ego" and fr_on.setdefault(i, C.BrakeOnsets()).step(o) and f is not None and f[1] == i:
                front_onsets.append(t)
        if ego_on.step(w["veh"]["ego"]):
            ego_onsets.append(t)
        if u.vehicle.crashed:
            collided_t = t
            e = w["veh"]["ego"]
            cand = [(abs(o["x"] - e["x"]) + abs(o["y"] - e["y"]), i) for i, o in w["veh"].items() if i != "ego"]
            hit = min(cand)[1] if cand else None
            break
        if k == n or (stop_s is not None and t >= stop_s - 1e-9):
            break
        ve = w["veh"]["ego"]["speed"]
        ae = max(lo, min(hi, policy.act(obs)))
        ae = max(ae, -ve / C.DT)                          # no reversing
        hard += ae <= env["hard_brake"]
        # as highway-env's step without its observation / reward (pandas, ~40% of the time; we build our own frame)
        u.time += 1.0 / u.config["policy_frequency"]
        u._simulate(np.array([2.0 * (ae - lo) / (hi - lo) - 1.0], dtype=np.float32))
    he.close()
    ttcs = [_ttc(w) for w in frames]
    causes = sorted(front_onsets + cut_starts)
    unnec = [t for t in ego_onsets if not any(0.0 <= t - s <= env["unnecessary_s"] for s in causes)]
    dur = frames[-1]["t"]
    res = {"seed": seed, "policy": policy.name, "gap0": float("nan"), "collided": collided_t is not None,
           "t_collision": collided_t, "min_gap": float("nan"), "min_ttc": round(min(ttcs), 2),
           "near_miss": min(ttcs) < env["near_ttc"], "ego_brakes": ego_onsets, "lead_brakes": front_onsets,
           "unnecessary": len(unnec), "hard_brake_steps": hard, "cue_unnecessary": 0,
           "mean_speed": round((frames[-1]["veh"]["ego"]["x"] - frames[0]["veh"]["ego"]["x"]) / max(dur, C.DT), 3),
           "duration": dur, "platoon_collisions": 0, "hit": hit, "cut_starts": cut_starts,
           "hit_cut": bool(hit is not None and cut_starts and collided_t - cut_starts[-1] <= 5.0), "lead_events": []}
    if keep_frames:
        res["frames"] = obs
    return res
