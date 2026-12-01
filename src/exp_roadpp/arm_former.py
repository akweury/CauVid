"""On which arm of the junction is each vehicle? A Transformer over the agents of a frame (2026-11-28, the user):
for junctions without a traffic light, the arm a car is on (relative to the ego) may tell what it will do; no rule
decides it, a trained network does. Single-junction SUMO maps (sumo_maps_v*) only.

Target per vehicle and frame (SUMO world state, not shown to the model), relative to the ego's arm (the arm it
approaches on; while the ego is inside the junction the arm it came from; frames after it left are skipped):
  own (the ego's arm), opp (the opposite arm, |angle| > 135 deg), left, right (by the arms' angles in the map spec),
  jun (on an internal lane ":C...": in the junction). Other roads (none on these maps) are ignored.

Tokens of frame t (inputs only from the current atoms and GT boxes, as the other models):
  every agent with a box at t (the vehicles, traffic lights, pedestrians; at most MAX_TOKENS, the largest boxes) and
  the ego: its box at t and the change of its box over the last HIST frames (every HIST_STEP), present flags, its
  label atoms at t and any in the last RECENT frames, the flags ego / traffic light.
Variants: "token" (no attention: each agent alone) and "scene" (--af_layers Transformer layers over the frame's
tokens). Cross entropy on the labelled vehicles; the epoch with the best val accuracy is kept; accuracy, balanced
accuracy and the confusion matrix on val / test, also split by a traffic light in view.

    ./run_roadpp_docker.sh --gpu 3 --arm_former -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
Writes <output_dir>/sync/<date-time>_arm_former/arm_former.md / .json and <output_dir>/rule_lab/arm_former_<variant>.pt
(the weights).
"""
import functools
import gzip
import json
import math
import re
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from src.exp_roadpp import config, step05, utils_data, utils_pipe
from src.exp_roadpp.synth.sumo import scenario

CLASSES = ("own", "opp", "left", "right", "jun")
# The heads (2026-11-29, the user: predict the atoms the hand rules take from the simulator): the arm (CLASSES); inc,
# the vehicle is on an incoming edge ("<arm>2C": before the junction, it will enter); stop, its speed < STOP_MS.
HEADS = {"arm": CLASSES, "inc": ("no", "yes"), "stop": ("no", "yes"),
         # (2026-11-29, the user: can the model tell distances and arrival times?) dist: m from the vehicle's front to
         # the stop line (vehicles on an incoming edge); tta: s until the vehicle enters the junction (the simulator's
         # actual entry, waiting included; not entering before the video's end: ">10s" if >= 10 s of video are left,
         # else unknown)
         "dist": ("<10m", "10-25m", "25-50m", ">50m"), "tta": ("<2s", "2-5s", "5-10s", ">10s"),
         # (2026-11-30, the user: distance_to_stop_line as a two-bin head) near: the vehicle's front within NEAR_M of
         # the stop line (vehicles on an incoming edge); the hand rules' distance_to_stop_line:<20m
         "near": (">=20m", "<20m"),
         # (2026-12-01, the user) general predicates for every head: the current world state only (no future), none
         # the same as a ROAD++ label (Stop, Brake, IncatLft / IncatRht / HazLit, Jun, MovLft / MovRht, the traffic
         # light colours are labels already). `general_labels`, `ego_labels`.
         "out": ("no", "yes"),                                   # on an outgoing edge "C2<arm>" (left the junction)
         "lane": ("only", "rightmost", "middle", "leftmost"),    # its lane on its edge (not in the junction)
         "speed": ("slow", "mid", "fast"),                       # moving vehicles (speed >= STOP_MS), SPEED_EDGES
         "accel": ("no", "yes"),                                 # acceleration > ACC_MS2
         "ahead": ("no", "yes"),                                 # incoming: a vehicle ahead on its lane, any distance
         "lead20": ("no", "yes"),                                # incoming: a vehicle ahead on its lane within LEAD_M
         "lead_stop": ("no", "yes"),                             # incoming: the nearest vehicle ahead is stopped
         "first": ("no", "yes"),                                 # incoming: the closest to the stop line of its road
         "conflict": ("no", "yes"),                              # incoming: another arm's vehicle about to enter
         "ped_front": ("no", "yes"),                             # incoming: a pedestrian on the crossing ahead
         "ego_before": ("no", "yes"),                            # the ego token: the ego still before the junction
         "ego_dist": ("<10m", "10-25m", "25-50m", ">50m")}       # the ego token: the ego's distance to its stop line
EGO_HEADS = ("ego_before", "ego_dist")    # labelled on the ego token only (every other head: the other vehicles)
# where a head is defined (`head_rows`: a prediction counts only there, else unknown, as its label): inc, the vehicle
# predicted on an incoming lane; moving, predicted not stopped; road, predicted not in the junction
HEAD_DOMAIN = {**{h: "inc" for h in ("dist", "tta", "near", "ahead", "lead20", "lead_stop", "first", "conflict",
                                     "ped_front")},
               "speed": "moving", "lane": "road"}
NEAR_M = 20.0                         # m, `HEADS["near"]` (= hand_rules.NEAR_M)
SPEED_EDGES = (3.0, 8.0)              # m/s, `HEADS["speed"]`
ACC_MS2 = 1.0                         # m/s^2, `HEADS["accel"]` (the instantaneous SUMO acceleration)
# `HEADS["conflict"]`: a vehicle on another incoming edge within CONFLICT_M of its stop line at >= CONFLICT_MS
# (2026-12-01, sumo_maps_v8, 20 videos: 38 % of the incoming vehicles; any distance / any vehicle in the junction ~97 %)
CONFLICT_M, CONFLICT_MS = 10.0, 3.0
PED_M = 6.0         # m, `HEADS["ped_front"]`: a pedestrian on a crossing this close to the vehicle's stop line (17 %)
DIST_EDGES = (10.0, 25.0, 50.0)       # m
TTA_EDGES = (2.0, 5.0, 10.0)          # s
FPS = 10.0
IGNORE = -100
HIST, HIST_STEP = 20, 2       # frames of box history, every HIST_STEP
RECENT = 20                   # frames of the "recent" atoms
MAX_TOKENS = 48
ARM_RE = re.compile(r"^(?:([A-Za-z]+)2C|C2([A-Za-z]+))$")


@functools.lru_cache(maxsize=4)
def load_world(dataset, vid):
    """The world states of a video (meta/world/<vid>.json.gz), cached: the junction, arm and truth literals of a
    video read it once."""
    with gzip.open(Path(dataset) / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
        return json.load(fh)


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def arm_of(road):
    """The arm of an edge "<arm>2C" / "C2<arm>", "jun" for an internal lane, else None."""
    if road.startswith(":"):
        return "jun"
    m = ARM_RE.match(road)
    return (m.group(1) or m.group(2)) if m else None


def arm_class(road, ego_arm, angles):
    """CLASSES index of a vehicle on road, relative to the ego's arm; IGNORE if unknown."""
    arm = arm_of(road)
    if arm is None or (arm != "jun" and arm not in angles):
        return IGNORE
    if arm == "jun":
        return CLASSES.index("jun")
    if arm == ego_arm:
        return CLASSES.index("own")
    d = _wrap(angles[arm] - angles[ego_arm])      # arm angles from +x, ccw: the left arm is at -90 of the ego's
    if abs(d) > 135.0:
        return CLASSES.index("opp")
    return CLASSES.index("left" if d < 0 else "right")


def map_spec(dataset, vid, index):
    """The video's map spec (maps.json; the default four-way junction without an index)."""
    if index is None:
        return scenario.DEFAULT_SPEC
    entry = index["maps"].get(index.get("videos", {}).get(vid)) or {}
    return entry.get("spec", entry)


def map_angles(dataset, vid, index):
    """{arm: angle} of the video's map (`map_spec`)."""
    return {a: float(v["angle"]) for a, v in map_spec(dataset, vid, index).get("arms", {}).items()}


def map_lanes(dataset, vid, index):
    """{arm: road lanes per direction} of the video's map (`map_spec`; lane 0 of an edge is its sidewalk, the road
    lanes are 1 .. lanes, 1 the rightmost)."""
    return {a: int(v["lanes"]) for a, v in map_spec(dataset, vid, index).get("arms", {}).items() if "lanes" in v}


def atom_key(a):
    """The identity of a label atom across datasets (`unique_atoms.json` entry): (kind, label, agent class); the ids
    and the order of the vocabulary differ between datasets (2026-12-01: sumo_maps_v8 118 atoms, roadpp full 190)."""
    return a[1], a[5], a[-1]


def atom_alignment(model_atoms, data_atoms):
    """(len(model_atoms),) long: the column of each of the model's label atoms in the data's vocabulary (`atom_key`),
    -1 where the data has none (2026-12-01, the user: sim2real, models trained on SUMO run on roadpp)."""
    pos = {atom_key(a): i for i, a in enumerate(data_atoms)}
    return torch.tensor([pos.get(atom_key(a), -1) for a in model_atoms], dtype=torch.long)


def align_atoms(X, idx):
    """X (..., data atoms) bool in the model's atom order (`atom_alignment`; False where the data has none); X itself
    for idx None."""
    if idx is None:
        return X
    return X[..., idx.clamp(min=0)] & (idx >= 0)


class VideoTokens:
    """The per-video arrays the tokens of any frame are built from (`frame`)."""

    def __init__(self, vid, video_atoms, boxes, num_atoms, X=None, atom_idx=None):
        """atom_idx: `atom_alignment` (the data's label atoms in the model's order), None: the same vocabulary. The
        boxes (has) from the data's own atoms, the features from the aligned ones."""
        X = step05.build_video_tensor(video_atoms, num_atoms) if X is None else X
        self.T = X.shape[0]
        agent_ids = step05.video_agent_ids(video_atoms)
        self.vb, classes, self.has = step05._agent_boxes(boxes, vid, video_atoms, X)
        self.classes = classes
        self.X = align_atoms(X, atom_idx)                                    # (T, N, model atoms)
        self.ego_n = agent_ids.get(None)
        self.sumo_id = {n: (uid.split("-", 1)[1] if uid and "-" in uid else uid) for uid, n in agent_ids.items()}
        self.is_tl = torch.tensor([c in ("TL", "OthTL") for c in classes], dtype=torch.bool)
        self.cum = torch.cat([torch.zeros((1,) + self.X.shape[1:]), self.X.float().cumsum(0)])   # (T + 1, N, A)

    def frame(self, t, cap=MAX_TOKENS):
        """(agent indices [n], features (n, D)) of frame t: the agents with a box (at most cap - 1, the largest; no
        cap: None) and the ego last."""
        toks = torch.nonzero(self.has[t]).flatten()
        if cap is not None and len(toks) > cap - 1:
            hts = self.vb[t, toks, 3] - self.vb[t, toks, 1]
            toks = toks[torch.argsort(hts, descending=True)[:cap - 1]]
        toks = toks.tolist() + ([self.ego_n] if self.ego_n is not None else [])
        idx = torch.tensor(toks, dtype=torch.long)
        vb, has = self.vb, self.has
        cur = vb[t, idx].nan_to_num(0.0)                                  # (n, 4); the ego: zeros
        hist, pres = [], [has[t, idx]]
        for k in range(HIST_STEP, HIST + 1, HIST_STEP):
            tk = max(t - k, 0)
            ok = has[tk, idx] & has[t, idx]
            hist.append(torch.where(ok[:, None], vb[tk, idx].nan_to_num(0.0) - cur, torch.zeros_like(cur)))
            pres.append(ok)
        now = self.X[t, idx].float()
        recent = ((self.cum[t + 1, idx] - self.cum[max(t - RECENT, 0), idx]) > 0).float()
        flags = torch.stack([idx == (self.ego_n if self.ego_n is not None else -1), self.is_tl[idx]], dim=1).float()
        return toks, torch.cat([cur] + hist + [torch.stack(pres, 1).float(), now, recent, flags], dim=1)


def ego_arms(world, T):
    """[T] the ego's arm per frame index t (world state t - 1): the arm it approaches on, kept inside the junction;
    None before it is known and after it left the junction."""
    out, ego_arm = [None] * T, None
    for t in range(1, T):
        ego = world[min(t - 1, len(world) - 1)]["veh"].get("ego")
        if ego is None:
            ego_arm = None
            continue
        a = arm_of(ego["road"])
        if a not in (None, "jun") and ego["road"].endswith("2C"):
            ego_arm = a                                                   # approaching on this arm
        elif a != "jun":
            ego_arm = None                                                # left the junction (or unknown)
        out[t] = ego_arm
    return out


def _bin(x, edges):
    return sum(x >= e for e in edges)


def entry_frames(world):
    """{vehicle id: sorted world indices where it enters the junction (an internal lane, not one in the state before)}."""
    out, prev = {}, {}
    for i, w in enumerate(world):
        for sid, v in w["veh"].items():
            inside = v["road"].startswith(":")
            if inside and not prev.get(sid, False):
                out.setdefault(sid, []).append(i)
        prev = {sid: v["road"].startswith(":") for sid, v in w["veh"].items()}
    return out


def _leader(world_t, v):
    """The nearest vehicle ahead of v on its lane (None if none)."""
    best = None
    for u in world_t["veh"].values():
        if u is not v and u["lane"] == v["lane"] and u["lane_pos"] > v["lane_pos"] \
                and (best is None or u["lane_pos"] < best["lane_pos"]):
            best = u
    return best


def general_labels(world_t, sid, lanes):
    """{head: class index} of the general heads (`HEADS`, "out" .. "ped_front") of the vehicle sid in world state
    world_t; a head missing where it is not defined (lanes: `map_lanes`). Current state only."""
    v = world_t["veh"].get(sid)
    if v is None:
        return {}
    road = v["road"]
    inside, inc = road.startswith(":"), road.endswith("2C")
    out = {"out": int(road.startswith("C2")), "accel": int(v.get("acc", 0.0) > ACC_MS2)}
    if v["speed"] >= STOP_MS:
        out["speed"] = _bin(v["speed"], SPEED_EDGES)
    arm = arm_of(road)
    if not inside and arm in lanes and "lane_index" in v and 1 <= v["lane_index"] <= lanes[arm]:
        k, li = lanes[arm], v["lane_index"]
        out["lane"] = 0 if k == 1 else 1 if li == 1 else 3 if li == k else 2
    if not inc:
        return out
    if "lane_len" in v:
        out["dist"] = _bin(max(v["lane_len"] - v["lane_pos"], 0.0), DIST_EDGES)
    lead = _leader(world_t, v)
    out["ahead"] = int(lead is not None)
    out["lead20"] = int(lead is not None and lead["lane_pos"] - lead["length"] - v["lane_pos"] <= LEAD_M)
    out["lead_stop"] = int(lead is not None and lead["speed"] < STOP_MS)
    out["first"] = int(closest_on_road(world_t, sid))
    out["conflict"] = int(any(
        uid != sid and u["road"].endswith("2C") and u["road"] != road and u["speed"] >= CONFLICT_MS
        and u.get("lane_len", 0.0) - u.get("lane_pos", 0.0) <= CONFLICT_M for uid, u in world_t["veh"].items()))
    # the point of its stop line: the front (x, y is the centre) moved along the heading by the distance left
    hx, hy = math.sin(math.radians(v["angle"])), math.cos(math.radians(v["angle"]))
    d = v["length"] / 2 + max(v.get("lane_len", v["lane_pos"]) - v["lane_pos"], 0.0)
    sx, sy = v["x"] + hx * d, v["y"] + hy * d
    out["ped_front"] = int(any(
        p["road"].startswith(":") and "_c" in p["road"] and math.hypot(p["x"] - sx, p["y"] - sy) <= PED_M for p in world_t["ped"].values()))
    return out


def ego_labels(world_t):
    """{head: class index} of the ego heads (`EGO_HEADS`) in world state world_t ({} without an ego)."""
    ego = world_t["veh"].get("ego")
    if ego is None:
        return {}
    out = {"ego_before": int(ego["road"].endswith("2C"))}
    if ego["road"].endswith("2C") and "lane_len" in ego:
        out["ego_dist"] = _bin(max(ego["lane_len"] - ego["lane_pos"], 0.0), DIST_EDGES)
    return out


_HEAD_COL = {h: i for i, h in enumerate(HEADS)}


def frame_labels(vt, toks, world, t, ego_arm, angles, entries=None, lanes=None):
    """(n, len(HEADS)) labels of the tokens' vehicles at frame index t (world state t - 1): the CLASSES index of the
    arm, inc and stop (0 / 1), the dist and tta bins (vehicles on an incoming edge; entries: `entry_frames`, needed
    for tta), the general heads (`general_labels`; lanes: `map_lanes`, needed for "lane"), the ego heads on the ego's
    token (`ego_labels`); IGNORE for traffic lights, pedestrians, unknown."""
    wi = min(max(t - 1, 0), len(world) - 1)
    world_t = world[wi]
    labels = torch.full((len(toks), len(HEADS)), IGNORE, dtype=torch.long)
    for j, n in enumerate(toks):
        if n == vt.ego_n:
            for h, c in ego_labels(world_t).items():
                labels[j, _HEAD_COL[h]] = c
            continue
        sid = vt.sumo_id.get(n)
        v = world_t["veh"].get(sid) if sid is not None else None
        if v is None or vt.is_tl[n]:
            continue
        for h, c in general_labels(world_t, sid, lanes or {}).items():
            labels[j, _HEAD_COL[h]] = c
        labels[j, 0] = arm_class(v["road"], ego_arm, angles)
        labels[j, 1] = int(v["road"].endswith("2C"))
        labels[j, 2] = int(v["speed"] < STOP_MS)
        if v["road"].endswith("2C"):
            if "lane_len" in v:
                labels[j, 3] = _bin(max(v["lane_len"] - v["lane_pos"], 0.0), DIST_EDGES)
                labels[j, 5] = int(max(v["lane_len"] - v["lane_pos"], 0.0) < NEAR_M)
            if entries is not None:
                nxt = [e for e in entries.get(sid, []) if e > wi]
                if nxt:
                    labels[j, 4] = _bin((nxt[0] - wi) / FPS, TTA_EDGES)
                elif (len(world) - 1 - wi) / FPS >= TTA_EDGES[-1]:
                    labels[j, 4] = len(TTA_EDGES)                    # no entry in the >= 10 s left: > 10 s
    return labels


# (2026-12-01, the user: a neural baseline of Car:Jun to compare the rules with, trained on SUMO, run on roadpp) the
# task "jun" (--af_task jun): one head, jun_ev, will the vehicle enter the junction later in the video, as
# hand_rules --hr_eventual True --hr_sim False counts it: 1 a Jun label onset after t, 0 in view to the video's end
# without one, unknown if it leaves the view first or t is in the last END_SKIP frames (hand_rules: no predictions
# there) or it is in the junction at t. From the label atoms only: the same target on roadpp.
HEADS_JUN = {"jun_ev": ("no", "yes")}
JUN_MODEL = "arm_former_jun_{}.pt"          # in rule_lab, the variant (token / scene)
END_SKIP = 50


def jun_targets(vt, jun_idx):
    """(T, N) long `HEADS_JUN` targets of the vehicles of vt (jun_idx: the Jun label atoms, in vt.X's order)."""
    T, N = vt.X.shape[:2]
    J = vt.X[:, :, jun_idx].any(dim=2) if jun_idx else torch.zeros((T, N), dtype=torch.bool)
    onset = J.clone()
    onset[1:] &= ~J[:-1]
    onset[0] = False
    later = torch.cat([onset.flip(0).cumsum(0).flip(0)[1:], torch.zeros((1, N), dtype=torch.long)]) > 0   # f > t
    any_box = torch.nonzero(vt.has.any(dim=1)).flatten()
    last = int(any_box[-1]) if len(any_box) else T - 1
    to_end = vt.has[last]                                                # in view at the video's last frame
    y = torch.full((T, N), IGNORE, dtype=torch.long)
    y = torch.where(later, torch.tensor(1), torch.where(to_end[None, :], torch.tensor(0), y))
    y[J] = IGNORE
    y[max(last - END_SKIP + 1, 0):] = IGNORE
    veh = torch.tensor([c not in ("Ped", "TL", "OthTL", None) for c in vt.classes], dtype=torch.bool)
    y[:, ~veh] = IGNORE
    if vt.ego_n is not None:
        y[:, vt.ego_n] = IGNORE
    return y


def video_samples(vid, video_atoms, boxes, world, angles, num_atoms, step, lanes=None, jun_idx=None):
    """[(features (n, D) half, labels (n, len(HEADS)) long, traffic light in view)] of the frames every step of one
    video; jun_idx given: the task "jun" (labels (n, 1), `jun_targets`, every frame with a target, no world needed)."""
    vt = VideoTokens(vid, video_atoms, boxes, num_atoms)
    if vt.T < 2:
        return []
    if jun_idx is not None:
        Y, out = jun_targets(vt, jun_idx), []
        for t in range(step, vt.T, step):
            if not vt.has[t].any():
                continue
            toks, feat = vt.frame(t)
            labels = Y[t, torch.tensor(toks)][:, None]
            if (labels != IGNORE).any():
                out.append((feat.half(), labels, bool(vt.is_tl[torch.tensor(toks)].any())))
        return out
    arms = ego_arms(world, vt.T)
    entries = entry_frames(world)
    out = []
    for t in range(step, vt.T, step):
        if arms[t] is None:
            continue
        toks, feat = vt.frame(t)
        labels = frame_labels(vt, toks, world, t, arms[t], angles, entries, lanes)
        if (labels[:, 0] != IGNORE).any():
            out.append((feat.half(), labels, bool(vt.is_tl[torch.tensor(toks)].any())))
    return out


def load_model(model_file, device="cpu", heads=None):
    """An ArmFormer from its saved weights (`arm_former_<variant>.pt`; the sizes read from the weights; heads: the
    head dict, default HEADS, e.g. HEADS_JUN)."""
    state = torch.load(model_file, map_location="cpu")
    dim, dim_in = state["inp.0.weight"].shape
    layers = len({k.split(".")[2] for k in state if k.startswith("enc.layers.")})
    n_out = state["out.1.weight"].shape[0]                        # older models: the first heads of HEADS only
    sizes, total = [], 0
    for v in (heads or HEADS).values():
        if total + len(v) > n_out:
            break
        sizes.append(len(v))
        total += len(v)
    model = ArmFormer(dim_in, dim, layers, heads_out=sizes)
    model.load_state_dict(state)
    return model.to(device).eval()


LEAD_M = 20.0    # m: a leader at most this far ahead (free gap) holds the vehicle back (`lead_waiting`)
ENTER_NEVER, ENTER_UNKNOWN = -1, -2   # `ArmPredictor.enter_rows`: does not enter / not recorded


def lead_waiting(world_t, sid, lead_m=LEAD_M):
    """Has the vehicle sid a leader on its own lane within lead_m m (free gap), i.e. a vehicle ahead of it that has
    not entered the junction yet (the same incoming lane)? None if unknown: not in the world state or not on an
    incoming edge ("<arm>2C"). The ego counts as a leader."""
    v = world_t["veh"].get(sid)
    if v is None or not v["road"].endswith("2C"):
        return None
    for uid, u in world_t["veh"].items():
        if uid == sid or u["lane"] != v["lane"] or u["lane_pos"] <= v["lane_pos"]:
            continue
        if u["lane_pos"] - u["length"] - v["lane_pos"] <= lead_m:
            return True
    return False


def ahead_car(world_t, sid):
    """Is there any vehicle between the vehicle sid and the stop line, on its own incoming lane (no distance limit,
    2026-11-30, the user: literally no car between it and the junction)? None if unknown (`lead_waiting`)."""
    return lead_waiting(world_t, sid, lead_m=float("inf"))


def closest_on_road(world_t, sid):
    """Is the vehicle sid the closest to the stop line of all vehicles on its incoming road (any lane, the ego
    included; 2026-11-30, the user: of several cars on one arm only the closest will be predicted to enter)? None if
    unknown (not in the world state, not on an incoming edge)."""
    v = world_t["veh"].get(sid)
    if v is None or not v["road"].endswith("2C"):
        return None
    d = v["lane_len"] - v["lane_pos"]
    return not any(uid != sid and u["road"] == v["road"] and u["lane_len"] - u["lane_pos"] < d
                   for uid, u in world_t["veh"].items())


STOP_MS, BRAKE_MS2 = 0.3, -1.5   # m/s, m/s^2: as the Stop / Brake labels switch on (`synth/sumo/labels.py`)


def slow_approach(world_t, sid):
    """Is the vehicle sid stopped (speed < STOP_MS) or braking (acceleration < BRAKE_MS2) before the junction (on an
    incoming edge "<arm>2C")? None if unknown: not in the world state or not on an incoming edge. Instantaneous
    values (the labels add hysteresis and debouncing)."""
    v = world_t["veh"].get(sid)
    if v is None or not v["road"].endswith("2C"):
        return None
    return v["speed"] < STOP_MS or v.get("acc", 0.0) < BRAKE_MS2


def stop_approach(world_t, sid):
    """Is the vehicle sid stopped (speed < STOP_MS) before the junction (on an incoming edge)? None if unknown."""
    v = world_t["veh"].get(sid)
    if v is None or not v["road"].endswith("2C"):
        return None
    return v["speed"] < STOP_MS


def incoming(world_t, sid):
    """Is the vehicle sid on an incoming edge ("<arm>2C": it will enter the junction, the only way on)? None if it is
    not in the world state."""
    v = world_t["veh"].get(sid)
    return None if v is None else v["road"].endswith("2C")


def dist_dm(world_t, sid):
    """Decimetres from the vehicle's front to the stop line (on an incoming edge "<arm>2C"); None if unknown (not in
    the world state, not on an incoming edge)."""
    v = world_t["veh"].get(sid)
    if v is None or not v["road"].endswith("2C") or "lane_len" not in v:
        return None
    return int(round(max(v["lane_len"] - v["lane_pos"], 0.0) * 10))


EGO_TL = {"r": 0, "R": 0, "y": 1, "Y": 1, "u": 1, "g": 2, "G": 2}     # red / amber / green


def ego_tl(world_t, _sid=None):
    """The ego's own signal (its next traffic light, `simulate.ego_signal`): 0 red, 1 amber, 2 green, 3 none (no
    signal ahead, also inside the junction); None if there is no ego."""
    if "ego" not in world_t["veh"]:
        return None
    tl = world_t.get("tl")
    return EGO_TL.get(tl["state"][:1], 3) if tl and tl.get("state") else 3


def ego_before(world_t, _sid=None):
    """Is the ego still before the junction, on its incoming edge "<arm>2C" (2026-11-30, the user: once the ego is in
    the junction, nothing is predicted)? None if there is no ego."""
    ego = world_t["veh"].get("ego")
    return None if ego is None else ego["road"].endswith("2C")


def ego_moving(world_t, _sid=None):
    """Is the ego moving (speed >= STOP_MS)? None if there is no ego."""
    ego = world_t["veh"].get("ego")
    return None if ego is None else ego["speed"] >= STOP_MS


OPP_MOVING_M = 50.0     # m before the stop line: an opposite-arm vehicle this close counts (`opp_moving`)


def opp_moving(world_t, ego_arm, angles):
    """Is a vehicle on the opposite arm's incoming lanes within OPP_MOVING_M m of the stop line moving (speed >=
    STOP_MS)? None if the ego's arm is unknown."""
    if ego_arm is None:
        return None
    for sid, v in world_t["veh"].items():
        if sid == "ego" or not v["road"].endswith("2C"):
            continue
        if arm_class(v["road"], ego_arm, angles) == CLASSES.index("opp") and v["speed"] >= STOP_MS \
                and v.get("lane_len", 0.0) - v.get("lane_pos", 0.0) <= OPP_MOVING_M:
            return True
    return False


VP_Y = 0.45          # image y of the vanishing point of the ego's road (`same_lane_box`)


def closer_box(arm, bY, bX):
    """Is vehicle Y closer to the stop line than vehicle X, both on the arm's incoming road, from their boxes (x1, y1,
    x2, y2 normalised)? own: Y farther from the camera (bottom higher); opp: Y nearer (bottom lower); left / right: Y
    nearer the image's middle."""
    if arm == "own":
        return bY[3] < bX[3]
    if arm == "opp":
        return bY[3] > bX[3]
    cY, cX = (bY[0] + bY[2]) / 2, (bX[0] + bX[2]) / 2
    return cY > cX if arm == "left" else cY < cX


def same_lane_box(arm, bY, bX):
    """Are X and Y on the same lane, from their boxes? own: Y's bottom centre on the ray from the vanishing point
    (0.5, VP_Y) through X's (within half Y's width); opp: the boxes overlap horizontally; left / right: True (the
    side roads' lanes cannot be told apart in the image, 2026-11-30 prototype: same road)."""
    if arm == "own":
        if bX[3] - VP_Y <= 1e-3:
            return False
        xr = 0.5 + ((bX[0] + bX[2]) / 2 - 0.5) * (bY[3] - VP_Y) / (bX[3] - VP_Y)
        return abs((bY[0] + bY[2]) / 2 - xr) <= 0.5 * max(bY[2] - bY[0], 1e-3)
    if arm == "opp":
        return min(bX[2], bY[2]) > max(bX[0], bY[0])
    return True


def between_symbolic(j, arm, inc, vb):
    """Rule (2026-11-30, the user: the symbolic predicted vehicle_between_car_and_stop_line): vehicle j has another
    vehicle k ahead of it on its lane iff inc[k] & arm[k] == arm[j] & same_lane_box & closer_box, over the vehicles of
    the frame (arm: CLASSES names, inc: bools, vb: boxes). Only the vehicles with a box: an occluded leader is missed.
    None if j is not on an incoming road (unknown)."""
    if not inc[j] or arm[j] == "jun":
        return None
    for k in range(len(arm)):
        if k != j and inc[k] and arm[k] == arm[j] and closer_box(arm[j], vb[k], vb[j]) \
                and same_lane_box(arm[j], vb[k], vb[j]):
            return True
    return False


class ArmPredictor:
    """Per-row arm classes for `hand_rules` (the literals arm:<class> predicted, armgt:<class> the simulator's)."""

    def __init__(self, dataset, model_file=None, device="cpu", atom_idx=None, jun_model_file=None):
        """atom_idx: `atom_alignment` for a model trained on another dataset (sim2real), None: the same one;
        jun_model_file: the neural Car:Jun baseline (`JUN_MODEL`, `jun_prob_rows`)."""
        self.jun_model = load_model(jun_model_file, device, HEADS_JUN) if jun_model_file else None
        self.dataset = Path(dataset)
        self.device = device
        self.atom_idx = atom_idx
        self.model = load_model(model_file, device) if model_file else None
        index_file = self.dataset / "meta" / "maps.json"
        self.index = json.loads(index_file.read_text()) if index_file.exists() else None

    def rows(self, vid, video_atoms, boxes, X, n, t, need_pred=True, need_gt=True):
        """(rows, 6) long [predicted arm, simulator arm, predicted inc, predicted stop, predicted between, predicted
        near (`HEADS["near"]`: within NEAR_M of the stop line; -1 for a model without the head)] of agent n[i]
        at frame t[i]: CLASSES index / 0 or 1; -1 where unknown (no box at t, not a vehicle; simulator: also the ego's
        arm unknown; inc / stop: an arm-only model). between: `between_symbolic` on the predicted arm / inc of the
        frame's vehicles."""
        out = torch.full((len(n), 6), -1, dtype=torch.long)
        vt = VideoTokens(vid, video_atoms, boxes, X.shape[2], X, self.atom_idx)
        world = arms = angles = None
        if need_gt:
            world = load_world(str(self.dataset), vid)
            arms = ego_arms(world, vt.T)
            angles = map_angles(self.dataset, vid, self.index)
        for tt in torch.unique(t).tolist():
            sel = torch.nonzero(t == tt).flatten()
            if not vt.has[tt].any():
                continue
            toks, feat = vt.frame(tt, cap=None)
            if need_pred and feat.shape[1] != self.model.inp[0].in_features:
                raise ValueError(f"arm model expects {self.model.inp[0].in_features} inputs, got {feat.shape[1]} "
                                 "(pass X with the label atoms only)")
            pos = {a: j for j, a in enumerate(toks)}
            js = torch.tensor([pos.get(int(a), -1) for a in n[sel]])
            ok = (js >= 0) & ~vt.is_tl[n[sel]]
            if not ok.any():
                continue
            if need_pred:
                with torch.no_grad():
                    logits = self.model(feat[None].to(self.device),
                                        torch.zeros((1, len(toks)), dtype=torch.bool, device=self.device))[0]
                heads = split_heads(self.model, logits)
                for col, x in zip((0, 2, 3), heads):
                    out[sel[ok], col] = x.argmax(-1).cpu()[js[ok]]
                if len(heads) > list(HEADS).index("near"):
                    out[sel[ok], 5] = heads[list(HEADS).index("near")].argmax(-1).cpu()[js[ok]]
                if len(heads) > 1:                                   # the symbolic between over the frame's vehicles
                    veh = [j for j, a in enumerate(toks) if a != vt.ego_n and not vt.is_tl[a]]
                    p_arm, p_inc = heads[0].argmax(-1).cpu(), heads[1].argmax(-1).cpu()
                    arm_v = [CLASSES[int(p_arm[j])] for j in veh]
                    inc_v = [bool(p_inc[j] == 1) for j in veh]
                    vb_v = [vt.vb[tt, toks[j]].tolist() for j in veh]
                    pos_v = {j: i for i, j in enumerate(veh)}
                    for r, j in zip(sel[ok].tolist(), js[ok].tolist()):
                        if j in pos_v:
                            b = between_symbolic(pos_v[j], arm_v, inc_v, vb_v)
                            if b is not None:
                                out[r, 4] = int(b)
            if need_gt and arms[tt] is not None:
                lab = frame_labels(vt, toks, world, tt, arms[tt], angles)[js[ok], 0]   # the arm
                out[sel[ok], 1] = torch.where(lab == IGNORE, torch.tensor(-1), lab)
        return out

    def head_rows(self, vid, video_atoms, boxes, X, n, t, heads):
        """{head: (rows,) long} the model's class of each head of heads (`HEADS` names) for agent n[i] at frame t[i];
        an ego head (`EGO_HEADS`): the ego token's class at t[i]; -1 where unknown (no box at t, not a vehicle, the
        model without the head, outside the head's domain `HEAD_DOMAIN` by the model's own inc / stop / arm)."""
        missing = [h for h in heads if h not in list(HEADS)[:len(self.model.heads_out)]]
        if missing:
            raise ValueError(f"the arm_former model has no head {missing} (retrain --arm_former)")
        names = list(HEADS)[:len(self.model.heads_out)]
        out = {h: torch.full((len(n),), -1, dtype=torch.long) for h in heads}
        vt = VideoTokens(vid, video_atoms, boxes, X.shape[2], X, self.atom_idx)
        for tt in torch.unique(t).tolist():
            sel = torch.nonzero(t == tt).flatten()
            if not vt.has[tt].any():
                continue
            toks, feat = vt.frame(tt, cap=None)
            pos = {a: j for j, a in enumerate(toks)}
            js = torch.tensor([pos.get(int(a), -1) for a in n[sel]])
            ok = (js >= 0) & ~vt.is_tl[n[sel]]
            with torch.no_grad():
                logits = self.model(feat[None].to(self.device),
                                    torch.zeros((1, len(toks)), dtype=torch.bool, device=self.device))[0]
            pred = {h: x.argmax(-1).cpu() for h, x in zip(names, split_heads(self.model, logits))}
            dom = {"inc": pred["inc"] == 1, "moving": pred["stop"] == 0,
                   "road": pred["arm"] != CLASSES.index("jun")} if "stop" in pred else {}
            for h in list(pred):
                if h in HEAD_DOMAIN and HEAD_DOMAIN[h] in dom:
                    pred[h] = torch.where(dom[HEAD_DOMAIN[h]], pred[h], torch.tensor(-1))
            for h in heads:
                if h not in pred:
                    continue
                if h in EGO_HEADS:
                    if vt.ego_n is not None:
                        out[h][sel] = pred[h][pos[vt.ego_n]]
                elif ok.any():
                    out[h][sel[ok]] = pred[h][js[ok]]
        return out

    def jun_prob_rows(self, vid, video_atoms, boxes, X, n, t):
        """(rows,) float the jun_ev probability (`HEADS_JUN`, the model self.jun_model) of agent n[i] at frame t[i];
        NaN unknown (no box at t)."""
        out = torch.full((len(n),), float("nan"))
        vt = VideoTokens(vid, video_atoms, boxes, X.shape[2], X, self.atom_idx)
        for tt in torch.unique(t).tolist():
            sel = torch.nonzero(t == tt).flatten()
            if not vt.has[tt].any():
                continue
            toks, feat = vt.frame(tt, cap=None)
            pos = {a: j for j, a in enumerate(toks)}
            js = torch.tensor([pos.get(int(a), -1) for a in n[sel]])
            ok = js >= 0
            if not ok.any():
                continue
            with torch.no_grad():
                p = self.jun_model(feat[None].to(self.device),
                                   torch.zeros((1, len(toks)), dtype=torch.bool, device=self.device))[0]
            out[sel[ok]] = p.softmax(-1)[:, 1].cpu()[js[ok]]
        return out

    def head_truth_rows(self, vid, video_atoms, n, t, heads):
        """{head: (rows,) long} the simulator's class of each general / ego head of heads (`general_labels`,
        `ego_labels`) for agent n[i] at frame t[i] (world state t - 1); -1 where not defined."""
        world = load_world(str(self.dataset), vid)
        lanes = map_lanes(self.dataset, vid, self.index)
        agent_ids = step05.video_agent_ids(video_atoms)
        sumo_id = {a: (uid.split("-", 1)[1] if uid and "-" in uid else uid) for uid, a in agent_ids.items()}
        out = {h: torch.full((len(n),), -1, dtype=torch.long) for h in heads}
        for i, (a, tt) in enumerate(zip(n.tolist(), t.tolist())):
            w = world[min(max(tt - 1, 0), len(world) - 1)]
            lab = dict(ego_labels(w))
            if sumo_id.get(a) is not None:
                lab.update(general_labels(w, sumo_id[a], lanes))
            for h in heads:
                if h in lab:
                    out[h][i] = lab[h]
        return out

    def junction_tl(self, vid):
        """Is the video's junction signalised (maps.json "control" == "traffic_light")? None without a map index."""
        if self.index is None:
            return None
        entry = self.index["maps"].get(self.index.get("videos", {}).get(vid)) or {}
        control = entry.get("spec", entry).get("control")
        return None if control is None else control == "traffic_light"

    def enter_rows(self, vid, video_atoms, n, t):
        """(rows,) long, the simulator's truth whether agent n[i] enters the junction at or after frame t[i]
        (2026-11-30, the user: a prediction is checked against the simulator, visible or not): the first frame
        (1-based, world state frame - 1) at or after t[i] with the vehicle on an internal junction edge (road ":...");
        ENTER_NEVER: it does not (already past the junction, or it leaves the simulation without); ENTER_UNKNOWN: still
        before the junction at the last recorded state (the clip and its margin end first), or not a vehicle of the
        simulation."""
        world = load_world(str(self.dataset), vid)
        agent_ids = step05.video_agent_ids(video_atoms)
        sumo_id = {a: (uid.split("-", 1)[1] if uid and "-" in uid else uid) for uid, a in agent_ids.items()}
        first_in, present = {}, {}
        for k, w in enumerate(world):
            for sid, v in w["veh"].items():
                present[sid] = k
                if v["road"].startswith(":") and sid not in first_in:
                    first_in[sid] = k
        last = world[-1]["veh"] if world else {}
        out = torch.full((len(n),), ENTER_UNKNOWN, dtype=torch.long)
        for i, (a, tt) in enumerate(zip(n.tolist(), t.tolist())):
            sid = sumo_id.get(a)
            if sid is None or sid not in present:
                continue
            k = first_in.get(sid)
            if k is not None and k >= tt - 1:
                out[i] = k + 1
            elif k is not None or sid not in last or not last[sid]["road"].endswith("2C"):
                out[i] = ENTER_NEVER                 # entered before t, or gone / elsewhere without entering
        return out

    def truth_rows(self, vid, video_atoms, n, t):
        """(rows, 11) long [`lead_waiting`, `slow_approach`, `stop_approach`, `incoming`, `dist_dm`, `ego_tl`,
        `ego_moving`, `opp_moving`, `ahead_car`, `junction_tl`, `ego_before`, `closest_on_road`] of agent n[i] at
        frame t[i] (world state
        t - 1): 1 / 0 (dist: decimetres; ego_tl: 0 red, 1 amber, 2 green, 3 none), -1 unknown."""
        world = load_world(str(self.dataset), vid)
        agent_ids = step05.video_agent_ids(video_atoms)
        sumo_id = {a: (uid.split("-", 1)[1] if uid and "-" in uid else uid) for uid, a in agent_ids.items()}
        out = torch.full((len(n), 12), -1, dtype=torch.long)
        jtl = self.junction_tl(vid)
        if jtl is not None:
            out[:, 9] = int(jtl)
        arms = ego_arms(world, len(world) + 1)
        angles = map_angles(self.dataset, vid, self.index)
        for i, (a, tt) in enumerate(zip(n.tolist(), t.tolist())):
            if a not in sumo_id or sumo_id[a] is None:
                continue
            w = world[min(max(tt - 1, 0), len(world) - 1)]
            r = opp_moving(w, arms[min(max(tt, 0), len(arms) - 1)], angles)
            if r is not None:
                out[i, 7] = int(r)
            for j, fn in enumerate((lead_waiting, slow_approach, stop_approach, incoming, dist_dm, ego_tl, ego_moving)):
                r = fn(w, sumo_id[a])
                if r is not None:
                    out[i, j] = int(r)
            r = ahead_car(w, sumo_id[a])
            if r is not None:
                out[i, 8] = int(r)
            r = ego_before(w)
            if r is not None:
                out[i, 10] = int(r)
            r = closest_on_road(w, sumo_id[a])
            if r is not None:
                out[i, 11] = int(r)
        return out



def load_split(split, atom_dir, dataset, num_atoms, max_videos, step, index, jun_idx=None):
    af, bf = atom_dir / f"{split}_atoms_compressed.json", atom_dir / f"{split}_boxes.pt"
    if not af.exists() or not bf.exists():
        print(f"[ArmFormer] no {split} split ({af})")
        return None
    atoms = utils_data.load_json(af)
    boxes = torch.load(bf, map_location="cpu")
    samples = []
    for vid in tqdm(sorted(atoms)[:max_videos or None], desc=f"{split}: frames"):
        world = None
        if jun_idx is None:                                  # the task jun: labels only, no world (roadpp has none)
            with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
                world = json.load(fh)
        samples += video_samples(vid, atoms[vid], boxes, world, map_angles(dataset, vid, index), num_atoms, step,
                                 map_lanes(dataset, vid, index), jun_idx)
    return samples


def batches(samples, size, shuffle, gen=None):
    order = torch.randperm(len(samples), generator=gen) if shuffle else torch.arange(len(samples))
    for i in range(0, len(samples), size):
        part = [samples[j] for j in order[i:i + size].tolist()]
        n = max(s[0].shape[0] for s in part)
        D = part[0][0].shape[1]
        F = torch.zeros((len(part), n, D))
        Y = torch.full((len(part), n, part[0][1].shape[1]), IGNORE, dtype=torch.long)
        pad = torch.ones((len(part), n), dtype=torch.bool)
        for b, (f, y, _tl) in enumerate(part):
            F[b, :len(y)], Y[b, :len(y)], pad[b, :len(y)] = f.float(), y, False
        tl = torch.tensor([s[2] for s in part])
        yield F, Y, pad, tl


class ArmFormer(nn.Module):
    """Logits (B, n, sum(heads_out)): the heads of HEADS one after the other (`split_heads`)."""

    def __init__(self, dim_in, dim=128, layers=3, heads=4, dropout=0.1, heads_out=None):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(dim_in, dim), nn.GELU(), nn.Linear(dim, dim))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False) if layers else None
        self.heads_out = list(heads_out or [len(v) for v in HEADS.values()])
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, sum(self.heads_out)))

    def forward(self, F, pad):
        h = self.inp(F)
        if self.enc is not None:
            h = self.enc(h, src_key_padding_mask=pad)
        return self.out(h)


def split_heads(model, logits):
    """[(B, n, classes)] per head of the model's logits."""
    return list(torch.split(logits, model.heads_out, dim=-1))


def evaluate(model, samples, device, size=256, heads=None):
    """{"all" / "tl" / "no_tl": {acc, bal_acc, n, recall, confusion (rows: true, row shares)}} of the arm head, and
    under "heads" the same per head of the model ({head: {"all" / "tl" / "no_tl": ...}})."""
    model.eval()
    HD = heads or HEADS
    names = list(HD)[:len(model.heads_out)]
    conf = {h: {k: torch.zeros((len(HD[h]), len(HD[h])), dtype=torch.long) for k in ("all", "tl", "no_tl")}
            for h in names}
    with torch.no_grad():
        for F, Y, pad, tl in batches(samples, size, False):
            preds = [x.argmax(-1).cpu() for x in split_heads(model, model(F.to(device), pad.to(device)))]
            for hi, (h, pred) in enumerate(zip(names, preds)):
                y = Y[..., hi]
                lab = y != IGNORE
                tok_tl = tl[:, None].expand_as(y)
                k_ = len(HD[h])
                for key, m in (("all", lab), ("tl", lab & tok_tl), ("no_tl", lab & ~tok_tl)):
                    conf[h][key] += torch.bincount(y[m] * k_ + pred[m], minlength=k_ ** 2).view(k_, k_)
    heads = {}
    for h in names:
        heads[h] = {}
        for key, c in conf[h].items():
            n = int(c.sum())
            rec = c.diag().float() / c.sum(1).clamp(min=1)
            present = c.sum(1) > 0
            heads[h][key] = {"n": n, "acc": round(float(c.diag().sum()) / max(n, 1), 3),
                             "bal_acc": round(float(rec[present].mean()) if present.any() else 0.0, 3),
                             "recall": {k: round(float(r), 3) for k, r, p in zip(HD[h], rec, present) if p},
                             "confusion": [[round(float(x), 3) for x in row / max(int(row.sum()), 1)] for row in c]}
    return {**heads.get("arm", heads[names[0]]), "heads": heads}


def train(samples, val, dim_in, layers, args, device, heads=None):
    torch.manual_seed(args.af_seed)
    gen = torch.Generator().manual_seed(args.af_seed)
    model = ArmFormer(dim_in, args.af_dim, layers, heads_out=[len(v) for v in (heads or HEADS).values()]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.af_lr, weight_decay=0.01)
    best, best_state, log = -1.0, None, []
    for ep in range(args.af_epochs):
        model.train()
        tot, num = 0.0, 0
        for F, Y, pad, _tl in batches(samples, args.af_batch, True, gen):
            F, Y, pad = F.to(device), Y.to(device), pad.to(device)
            # a head without a label in the batch adds nothing (cross entropy over no rows would be NaN)
            loss = sum(nn.functional.cross_entropy(x.flatten(0, 1), Y[..., hi].flatten(), ignore_index=IGNORE)
                       for hi, x in enumerate(split_heads(model, model(F, pad))) if (Y[..., hi] != IGNORE).any())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, num = tot + float(loss), num + 1
        evh = evaluate(model, val, device, heads=heads)["heads"]
        score = sum(e["all"]["bal_acc"] for e in evh.values()) / len(evh)      # mean balanced accuracy of the heads
        log.append({"epoch": ep + 1, "loss": round(tot / max(num, 1), 4), "val_mean_bal_acc": round(score, 4),
                    **{f"val_{h}_bal_acc": e["all"]["bal_acc"] for h, e in evh.items()}})
        print(f"[ArmFormer] layers {layers} epoch {ep + 1}: {log[-1]}")
        if score > best:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, log


def to_md(res):
    lines = ["# Arm of each vehicle (relative to the ego), Transformer over the frame's agents", "",
             "| split | frames | labelled vehicles | " + " | ".join(CLASSES) + " |",
             "|---|---|---|" + "---|" * len(CLASSES)]
    for sp, s in res["splits"].items():
        lines.append(f"| {sp} | {s['frames']} | {s['vehicles']} | " + " | ".join(f"{s['share'][k]:.3f}" for k in CLASSES)
                     + " |")
    for var, v in res["variants"].items():
        lines += ["", f"## {var} ({v['layers']} attention layers)", "",
                  "| split | subset | n | acc | balanced acc |", "|---|---|---|---|---|"]
        for sp, ev in v["eval"].items():
            for key in ("all", "tl", "no_tl"):
                lines.append(f"| {sp} | {key} | {ev[key]['n']} | {ev[key]['acc']} | {ev[key]['bal_acc']} |")
        lines += ["", "Heads (balanced accuracy all / TL in view / no TL; recall per class, all):", "",
                  "| split | head | all | TL | no TL | recall |", "|---|---|---|---|---|---|"]
        for sp, ev in v["eval"].items():
            for h, e in ev["heads"].items():
                lines.append(f"| {sp} | {h} | {e['all']['bal_acc']} | {e['tl']['bal_acc']} | {e['no_tl']['bal_acc']} | "
                             + ", ".join(f"{k} {r}" for k, r in e["all"]["recall"].items()) + " |")
        evh = (v["eval"].get("test") or v["eval"].get("val") or next(iter(v["eval"].values())))["heads"]
        for h in ("dist", "tta", "near", "lane", "speed", "ego_dist"):
            if h not in evh:
                continue
            lines += ["", f"{h} confusion, all (rows: true, shares):", "",
                      "| true \\ pred | " + " | ".join(HEADS[h]) + " |", "|---|" + "---|" * len(HEADS[h])]
            for k, row in zip(HEADS[h], evh[h]["all"]["confusion"]):
                lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
        ev = (v["eval"].get("test") or v["eval"].get("val") or next(iter(v["eval"].values())))["no_tl"]
        lines += ["", "Arm confusion, no traffic light in view (rows: true, shares):", "",
                  "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for k, row in zip(CLASSES, ev["confusion"]):
            lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--af_train_videos", type=int, default=500, help="train videos (the first; 0: all)")
    parser.add_argument("--af_eval_videos", type=int, default=200, help="val / test videos (the first; 0: all)")
    parser.add_argument("--af_step", type=int, default=5, help="every this many frames")
    parser.add_argument("--af_epochs", type=int, default=10)
    parser.add_argument("--af_layers", type=int, default=3, help="attention layers of the scene variant")
    parser.add_argument("--af_dim", type=int, default=128)
    parser.add_argument("--af_lr", type=float, default=3e-4)
    parser.add_argument("--af_batch", type=int, default=128, help="frames per batch")
    parser.add_argument("--af_seed", type=int, default=0)
    parser.add_argument("--af_task", type=str, default="predicates", choices=("predicates", "jun"),
                        help="predicates: the HEADS (arm_former_<variant>.pt); jun: the neural Car:Jun baseline, the "
                             "head HEADS_JUN (arm_former_jun_<variant>.pt, the predicate model untouched)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    device = cfg["device"]
    num_atoms = len(utils_data.load_json(cfg["unique_atoms_file"]))
    dataset = Path(args.dataset_path)
    index_file = dataset / "meta" / "maps.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else None
    atom_dir = args.output_dir / "step_dataset_output" / "atoms"
    jun_idx = None
    if args.af_task == "jun":
        jun_idx = [i for i, a in enumerate(utils_data.load_json(cfg["unique_atoms_file"])) if a[5] == "Jun"]
    data = {}
    for sp, cap in (("train", args.af_train_videos), ("val", args.af_eval_videos), ("test", args.af_eval_videos)):
        s = load_split(sp, atom_dir, dataset, num_atoms, cap, args.af_step, index, jun_idx)
        if s:
            data[sp] = s
    if args.af_task == "jun":
        return main_jun(args, data, device)
    res = {"splits": {}, "variants": {}, "args": {k: v for k, v in vars(args).items() if k.startswith("af_")}}
    for sp, s in data.items():
        y = torch.cat([x[1][:, 0] for x in s])
        y = y[y != IGNORE]
        cnt = torch.bincount(y, minlength=len(CLASSES)).float()
        res["splits"][sp] = {"frames": len(s), "vehicles": int(len(y)),
                             "share": {k: float(c / max(len(y), 1)) for k, c in zip(CLASSES, cnt)}}
    print(f"[ArmFormer] {res['splits']}")
    dim_in = data["train"][0][0].shape[1]
    out = args.output_dir / "rule_lab"
    out.mkdir(parents=True, exist_ok=True)
    for var, layers in (("token", 0), ("scene", args.af_layers)):
        model, log = train(data["train"], data["val"], dim_in, layers, args, device)
        res["variants"][var] = {"layers": layers, "log": log,
                                "eval": {sp: evaluate(model, data[sp], device) for sp in data if sp != "train"}}
        torch.save(model.state_dict(), out / f"arm_former_{var}.pt")
        print(f"[ArmFormer] {var}: " + json.dumps({sp: e["all"] for sp, e in res["variants"][var]["eval"].items()}))
    rep = config.sync_dir(args, "arm_former")                    # the report (the weights stay in rule_lab)
    (rep / "arm_former.json").write_text(json.dumps(res, indent=1))
    (rep / "arm_former.md").write_text(to_md(res))
    print(f"[ArmFormer] wrote {rep / 'arm_former.md'} (weights: {out})")


def prob_curve(model, samples, device, size=256):
    """[(threshold, precision, recall, predicted share)] of the jun_ev head's probability on the labelled tokens
    (per token; hand_rules counts per prediction and onset, `nn_jun` literals)."""
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for F, Y, pad, _tl in batches(samples, size, False):
            p = model(F.to(device), pad.to(device)).softmax(-1)[..., 1].cpu()
            m = Y[..., 0] != IGNORE
            ps.append(p[m])
            ys.append(Y[..., 0][m] == 1)
    p, y = torch.cat(ps), torch.cat(ys)
    out = []
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        pr = p >= th
        out.append((th, float((pr & y).sum()) / max(int(pr.sum()), 1), float((pr & y).sum()) / max(int(y.sum()), 1),
                    float(pr.float().mean())))
    return out


def main_jun(args, data, device):
    """--af_task jun: train the token / scene variants on HEADS_JUN, save JUN_MODEL, report."""
    res = {"task": "jun", "splits": {}, "variants": {}, "args": {k: v for k, v in vars(args).items()
                                                                if k.startswith("af_")}}
    for sp, s in data.items():
        y = torch.cat([x[1][:, 0] for x in s])
        y = y[y != IGNORE]
        res["splits"][sp] = {"frames": len(s), "tokens": int(len(y)), "positive": float(y.float().mean())}
    print(f"[ArmFormer jun] {res['splits']}")
    dim_in = data["train"][0][0].shape[1]
    out = args.output_dir / "rule_lab"
    out.mkdir(parents=True, exist_ok=True)
    for var, layers in (("token", 0), ("scene", args.af_layers)):
        model, log = train(data["train"], data["val"], dim_in, layers, args, device, heads=HEADS_JUN)
        res["variants"][var] = {"layers": layers, "log": log,
                                "eval": {sp: evaluate(model, data[sp], device, heads=HEADS_JUN)["heads"]["jun_ev"]
                                         for sp in data if sp != "train"},
                                "curve": {sp: prob_curve(model, data[sp], device) for sp in data if sp != "train"}}
        torch.save(model.state_dict(), out / JUN_MODEL.format(var))
    md = ["# Neural Car:Jun baseline (arm_former, head jun_ev: enters the junction later in the video)", "",
          "| split | frames | labelled tokens | positive share |", "|---|---|---|---|"]
    md += [f"| {sp} | {s['frames']} | {s['tokens']} | {s['positive']:.3f} |" for sp, s in res["splits"].items()]
    for var, v in res["variants"].items():
        md += ["", f"## {var} ({v['layers']} attention layers)", "",
               "| split | balanced acc | recall no / yes |", "|---|---|---|"]
        md += [f"| {sp} | {e['all']['bal_acc']} | {e['all']['recall']} |" for sp, e in v["eval"].items()]
        for sp, c in v["curve"].items():
            md += ["", f"{sp}, per token (probability >= threshold):", "",
                   "| threshold | precision | recall | predicted share |", "|---|---|---|---|"]
            md += [f"| {th} | {p:.3f} | {r:.3f} | {sh:.3f} |" for th, p, r, sh in c]
    rep_dir = config.sync_dir(args, "arm_former_jun")
    (rep_dir / "arm_former_jun.json").write_text(json.dumps(res, indent=1))
    (rep_dir / "arm_former_jun.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[ArmFormer jun] wrote {rep_dir / 'arm_former_jun.md'} (weights: {out / JUN_MODEL.format('<variant>')})")


if __name__ == "__main__":
    main()
