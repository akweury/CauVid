"""Oracle perception quantities for the box grammar (2026-12-03, the user: the box predicates recover none of the world
predicates' gain; is the scene too complex, or do the boxes lack spatial information that pixels hold (depth maps)?).

Each family is what a perception module could read from the pixels, taken here from the SUMO truth: an upper bound of
that module. Added to box_invent's grammar (`--bi_oracle`), they tell which module the missing spatial information
needs (step: concept F1 per family; then the atoms in the rules and the AtomFormer, `box_preds`).

  depth  a monocular depth map: each box's depth (forward distance from the camera, m) and lateral offset (m), its
         depth change over 1 s; the ego's metric lead: the nearest vehicle box in a 1.8 m half-width corridor, its
         gap (depth of its rear), closing speed and time to collision
  lane   a lane segmentation: whether a box is in the ego's lane (same SUMO lane, or in the junction: in the 1.6 m
         corridor and heading within 45 deg); the ego's lane lead (nearest visible vehicle in the lane): box height,
         looming and the scale-based time to collision 2 / looming, and the queue of visible vehicles in the lane
  stop   a stop-line / road-marking detector: distance to the stop line when the ego is on an incoming edge and within
         60 m (visible), its change over 1 s, whether the ego is inside the junction
  depth + lane together add the lane lead's gap, closing speed and time to collision.
Only boxes the camera shows count (`VideoBoxes.box`); frame t of the video is world frame t (`world_preds`).
"""
import gzip
import json
import math
from pathlib import Path

FAMILIES = ("depth", "lane", "stop")
NAMES = {
    "depth": ["o_self_depth", "o_self_lat", "o_self_ddepth", "o_dlead_gap", "o_dlead_closing", "o_dlead_ttc"],
    "lane": ["o_self_in_lane", "o_llead_h", "o_llead_loom", "o_llead_ttc_img", "o_lane_queue"],
    "stop": ["o_stop_dist", "o_stop_closing", "o_in_junction"],
}
LANE_DEPTH = ["o_llead_gap", "o_llead_closing", "o_llead_ttc"]
FPS = 10
CORR_M = 1.8               # half-width of the ego's metric corridor (depth family)
LANE_CORR_M = 1.6          # in the junction: lane = this corridor and a similar heading
LANE_ANGLE = 45.0
LANE_RANGE = 60.0          # m: queue of the lane
STOP_RANGE = 60.0          # m: the stop line is visible
TTC_CAP = 30.0
NAN = float("nan")


def parse(text):
    """The families of a --bi_oracle text ("depth,lane,stop" or "all"), in FAMILIES order."""
    got = {s.strip() for s in (text or "").split(",") if s.strip()}
    if "all" in got:
        got = set(FAMILIES)
    bad = got - set(FAMILIES)
    if bad:
        raise ValueError(f"--bi_oracle: unknown families {sorted(bad)} (known: {FAMILIES}, all)")
    return [f for f in FAMILIES if f in got]


def names(fams):
    out = [n for f in FAMILIES if f in fams for n in NAMES[f]]
    return out + (LANE_DEPTH if "depth" in fams and "lane" in fams else [])


def load_world(world_dir, video_id):
    path = Path(world_dir) / f"{video_id}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def _heading(angle):
    a = math.radians(angle)
    return math.sin(a), math.cos(a)


def _cam(ego):
    """(x, y, fx, fy) of the ego's front camera (as `observe.Camera`: 1.5 m behind the front bumper)."""
    fx, fy = _heading(ego["angle"])
    front = ego.get("length", 4.5) / 2 - 1.5
    return ego["x"] + fx * front, ego["y"] + fy * front, fx, fy


def to_cam(cam, x, y):
    """(forward, left) of a world point in the camera frame (m)."""
    cx, cy, fx, fy = cam
    dx, dy = x - cx, y - cy
    return dx * fx + dy * fy, -dx * fy + dy * fx


def _ttc(gap, closing):
    if gap != gap or closing != closing:
        return NAN
    return min(gap / closing, TTC_CAP) if closing > 0.1 else TTC_CAP


def _angle_diff(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _stop_dist(ego):
    road = ego.get("road", "")
    if road.endswith("2C") and not road.startswith(":"):
        d = ego["lane_len"] - ego["lane_pos"]
        return d if d <= STOP_RANGE else NAN
    return NAN


class VideoOracle:
    """Oracle quantities of one video. frames: its world frames (list, None: all nan); vb: its `VideoBoxes` (which
    boxes the camera shows); prefix: the tube uid prefix "<video>-" before the SUMO id."""

    def __init__(self, frames, vb, video_id, fams):
        self.frames = frames or []
        self.vb = vb
        self.prefix = f"{video_id}-"
        self.fams = list(fams)
        self.names = names(self.fams)
        self._ego = {}

    def sumo_id(self, uid):
        return str(uid)[len(self.prefix):] if uid is not None and str(uid).startswith(self.prefix) else None

    def _agent(self, t, sid):
        if not 0 <= t < len(self.frames) or sid is None:
            return None
        fr = self.frames[t]
        return fr["veh"].get(sid) or fr["ped"].get(sid)

    def _depth(self, t, sid):
        """(forward depth of the agent's centre, lateral) in the ego camera of frame t, or None."""
        fr = self.frames[t] if 0 <= t < len(self.frames) else None
        a = self._agent(t, sid)
        if fr is None or a is None or "ego" not in fr["veh"]:
            return None
        return to_cam(_cam(fr["veh"]["ego"]), a["x"], a["y"])

    def _gap(self, t, sid):
        """Depth of the agent's rear (what a depth map shows of a vehicle ahead), or nan."""
        d = self._depth(t, sid)
        a = self._agent(t, sid)
        return NAN if d is None else d[0] - a.get("length", 0.0) / 2

    def _in_lane(self, t, sid):
        fr = self.frames[t]
        ego, a = fr["veh"].get("ego"), fr["veh"].get(sid)
        if ego is None or a is None:
            return False
        if a["lane"] == ego["lane"]:
            return True
        if ego["road"].startswith(":") or a["road"].startswith(":"):
            d = self._depth(t, sid)
            return d is not None and d[0] > 0 and abs(d[1]) < LANE_CORR_M and \
                _angle_diff(a["angle"], ego["angle"]) < LANE_ANGLE
        return False

    def _visible_vehicles(self, t):
        """[(sumo id, uid)] of the vehicles (four- and two-wheelers) with a box at t."""
        out = []
        for uid in self.vb.at.get(t, []):
            if self.vb.group.get(uid) in ("veh", "cyc"):
                sid = self.sumo_id(uid)
                if sid is not None and 0 <= t < len(self.frames) and sid in self.frames[t]["veh"]:
                    out.append((sid, uid))
        return out

    def _closing(self, t, sid):
        g1, g0 = self._gap(t, sid), self._gap(t - FPS, sid)
        return (g0 - g1) if g1 == g1 and g0 == g0 else NAN

    def ego_q(self, t):
        """The ego-level quantities (the same for every row of frame t)."""
        if t in self._ego:
            return self._ego[t]
        q = {}
        fr = self.frames[t] if 0 <= t < len(self.frames) else None
        ego = fr["veh"].get("ego") if fr else None
        vis = self._visible_vehicles(t) if ego else []
        if "depth" in self.fams:
            best = None
            for sid, _uid in vis:
                f, l = self._depth(t, sid)
                if f > 0 and abs(l) < CORR_M and (best is None or f < best[0]):
                    best = (f, sid)
            gap = self._gap(t, best[1]) if best else NAN
            clo = self._closing(t, best[1]) if best else NAN
            q.update(o_dlead_gap=gap, o_dlead_closing=clo, o_dlead_ttc=_ttc(gap, clo) if best else NAN)
        if "lane" in self.fams:
            lane = []
            for sid, uid in vis:
                f, _l = self._depth(t, sid)
                if 0 < f < LANE_RANGE and self._in_lane(t, sid):
                    lane.append((f, sid, uid))
            lane.sort()
            if lane:
                _f, sid, uid = lane[0]
                h = self.vb._geo(self.vb.box(uid, t))[1]
                lo = self.vb.loom(uid, t, FPS)
                q.update(o_llead_h=h, o_llead_loom=lo,
                         o_llead_ttc_img=(min(2.0 / lo, TTC_CAP) if lo > 2.0 / TTC_CAP else TTC_CAP) if lo == lo
                         else NAN, o_lane_queue=float(len(lane)))
                if "depth" in self.fams:
                    gap, clo = self._gap(t, sid), self._closing(t, sid)
                    q.update(o_llead_gap=gap, o_llead_closing=clo, o_llead_ttc=_ttc(gap, clo))
            else:
                q.update(o_lane_queue=0.0 if ego else NAN)
        if "stop" in self.fams and ego:
            s1 = _stop_dist(ego)
            e0 = self.frames[t - FPS]["veh"].get("ego") if t >= FPS else None
            s0 = _stop_dist(e0) if e0 else NAN
            q.update(o_stop_dist=s1, o_stop_closing=(s0 - s1) if s0 == s0 and s1 == s1 else NAN,
                     o_in_junction=1.0 if ego["road"].startswith(":") else 0.0)
        if len(self._ego) > 512:
            self._ego.clear()
        self._ego[t] = q
        return q

    def quantities(self, uid, t):
        """The oracle quantities (in `names(fams)` order) of agent uid (None: the ego) at frame t; nan: n/a."""
        q = dict(self.ego_q(t))
        sid = self.sumo_id(uid)
        if sid is not None and self.vb.box(uid, t) is not None:
            if "depth" in self.fams:
                d, d0 = self._depth(t, sid), self._depth(t - FPS, sid)
                if d is not None:
                    q.update(o_self_depth=d[0], o_self_lat=d[1],
                             o_self_ddepth=(d[0] - d0[0]) if d0 is not None else NAN)
            if "lane" in self.fams and 0 <= t < len(self.frames):
                q["o_self_in_lane"] = 1.0 if self._in_lane(t, sid) else 0.0
        return [q.get(n, NAN) for n in self.names]
