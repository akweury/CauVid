"""World predicates: the invented predicates as input atoms, from the SUMO world state (truth) (2026-12-02, the
user: add the predicates that `pred_invent` found as atoms and retrain the rules: is the rules' gap to the AtomFormer
a matter of the atoms' abstraction level, or of the rule search?).

Per agent and frame, threshold predicates of the quantities `pred_invent` selected across heads (its v8 run
20261202-141358: own speed and acceleration (10 heads), the distance to the junction (Car:Jun 0.40 -> 0.71 with the
former), the yaw rate (turns), the vehicle ahead in the lane (gap, time to collision)); the cuts are ladders around
pred_invent's cut points, so a rule can pick its threshold. Two copies: "wp:" for every agent but the ego, "wpe:" for
the ego (its own row reads them as own atoms; another agent's row sees them among the others, apart from the
others' "wp:" atoms, as av:* are). Inputs only (`step05.is_input_atom`): no head is learned on them.

Truth, not perception: step 2 of the plan replaces them by predictions from the boxes. The video tensor's frame t is
the clip's world frame t (both start at the clip's first frame). Agents: tube_uid "<video>-<SUMO id>" (vehicles,
persons); the ego has tube_uid None; other agents (traffic lights) get none.
"""
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

VERSION = "w2"      # w2 (2026-12-04): + junction_reach (time to the junction)
FPS = 10
# (name, quantity, op, cut)
PREDICATES = [
    ("speed_lt_0p5", "speed", "<", 0.5), ("speed_lt_2", "speed", "<", 2.0), ("speed_lt_4", "speed", "<", 4.0),
    ("speed_lt_8", "speed", "<", 8.0),
    ("acc_lt_m2", "acc", "<", -2.0), ("acc_lt_m0p5", "acc", "<", -0.5), ("acc_gt_0p5", "acc", ">", 0.5),
    ("dspeed1s_lt_m1", "dspeed_1s", "<", -1.0), ("dspeed1s_gt_1", "dspeed_1s", ">", 1.0),
    ("to_junction_lt_5", "to_junction", "<", 5.0), ("to_junction_lt_15", "to_junction", "<", 15.0),
    ("to_junction_lt_30", "to_junction", "<", 30.0), ("to_junction_lt_60", "to_junction", "<", 60.0),
    ("junction_reach_lt_2", "junction_reach", "<", 2.0), ("junction_reach_lt_4", "junction_reach", "<", 4.0),
    ("junction_reach_lt_6", "junction_reach", "<", 6.0),
    ("in_junction", "in_junction", ">", 0.5), ("after_junction", "after_junction", ">", 0.5),
    ("turning_right", "yaw_rate_1s", ">", 5.0), ("turning_left", "yaw_rate_1s", "<", -5.0),
    ("lead_gap_lt_10", "lead_gap", "<", 10.0), ("lead_gap_lt_25", "lead_gap", "<", 25.0),
    ("lead_ttc_lt_2", "lead_ttc", "<", 2.0), ("lead_ttc_lt_4", "lead_ttc", "<", 4.0),
    ("lead_closing", "lead_rel_speed", "<", -1.0),
]
NAMES = [p[0] for p in PREDICATES]
QUANT = sorted({p[1] for p in PREDICATES})


def tag():
    return f"_wp{VERSION}"


def vocabulary():
    """Signatures of the world predicate atoms (after every other atom family): "wp:<name>" for the agents but the
    ego, then "wpe:<name>" for the ego."""
    return ([["pred", "world", "world_label", n, "agent_class_label", "wp"] for n in NAMES]
            + [["pred", "world", "world_label", n, "agent_class_label", "wpe"] for n in NAMES])


def num_atoms():
    return 2 * len(NAMES)


def _to_junction(road, lane_len, lane_pos):
    """(distance before the junction C on an incoming edge or nan, in the junction, after it)."""
    if road.startswith(":C"):
        return float("nan"), 1.0, 0.0
    if road.endswith("2C"):
        return lane_len - lane_pos, 0.0, 0.0
    if road.startswith("C2"):
        return float("nan"), 0.0, 1.0
    return float("nan"), 0.0, 0.0


def frame_quantities(frames):
    """{agent id: (T, len(QUANT)) float tensor} of a clip's world frames (nan = n/a); vehicles and persons."""
    T = len(frames)
    ids = set()
    for fr in frames:
        ids.update(fr["veh"]); ids.update(fr["ped"])
    qi = {q: i for i, q in enumerate(QUANT)}
    out = {a: torch.full((T, len(QUANT)), float("nan")) for a in ids}
    for t, fr in enumerate(frames):
        lanes = defaultdict(list)
        for vid, v in fr["veh"].items():
            lanes[v["lane"]].append((v["lane_pos"], vid))
        lead = {}
        for members in lanes.values():
            members.sort()
            for (pos, vid), (pos2, nxt) in zip(members, members[1:]):
                lead[vid] = (pos2 - pos, nxt)
        for aid, a in list(fr["veh"].items()) + list(fr["ped"].items()):
            row = out[aid][t]
            row[qi["speed"]] = a["speed"]
            prev = frames[t - FPS]["veh"].get(aid) or frames[t - FPS]["ped"].get(aid) if t >= FPS else None
            if prev is not None:
                row[qi["dspeed_1s"]] = a["speed"] - prev["speed"]
                row[qi["yaw_rate_1s"]] = ((a["angle"] - prev["angle"] + 180.0) % 360.0) - 180.0
            if aid in fr["veh"]:
                row[qi["acc"]] = a["acc"]
                tj, inj, aft = _to_junction(a["road"], a["lane_len"], a["lane_pos"])
                row[qi["to_junction"]], row[qi["in_junction"]], row[qi["after_junction"]] = tj, inj, aft
                # time to the junction at the current speed (2026-12-04, brake_random v2b: the junction slow-down
                # begins 30-60 m before the stop line and the speed adds to the distance: a time, not a distance;
                # observable as the looming of the junction's landmarks, tau = size / growth rate)
                row[qi["junction_reach"]] = tj / max(a["speed"], 0.5)
                if aid in lead:
                    gap, nxt = lead[aid]
                    o = fr["veh"][nxt]
                    row[qi["lead_gap"]] = gap
                    row[qi["lead_rel_speed"]] = o["speed"] - a["speed"]
                    closing = a["speed"] - o["speed"]
                    row[qi["lead_ttc"]] = gap / closing if closing > 0.1 else 30.0
    return out


def predicate_bits(q):
    """(T, len(NAMES)) bool of (T, len(QUANT)) quantities (nan: false)."""
    cols = []
    for _name, quant, op, cut in PREDICATES:
        x = q[:, QUANT.index(quant)]
        cols.append(~torch.isnan(x) & ((x < cut) if op == "<" else (x > cut)))
    return torch.stack(cols, dim=1)


def world_atoms(world_dir, video_id, agent_ids, T, N):
    """(T, N, 2 * len(NAMES)) bool world predicate atoms of one video: agent_ids {tube_uid: n} of
    `step05.video_agent_ids`; "wp:" columns for the agents, "wpe:" columns for the ego."""
    out = torch.zeros((T, N, num_atoms()), dtype=torch.bool)
    path = Path(world_dir) / f"{video_id}.json.gz"
    if not path.exists():
        return out
    with gzip.open(path, "rt") as fh:
        frames = json.load(fh)
    Q = frame_quantities(frames[:T])
    K = len(NAMES)
    for tube, n in agent_ids.items():
        aid = "ego" if tube is None else str(tube)[len(video_id) + 1:]
        if aid not in Q:
            continue
        bits = predicate_bits(Q[aid])
        Tq = min(T, bits.shape[0])
        if tube is None:
            out[:Tq, n, K:] = bits[:Tq]
        else:
            out[:Tq, n, :K] = bits[:Tq]
    return out
