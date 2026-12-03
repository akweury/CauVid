"""Depth (Z axis) for the box grammar, from three sources with the same derived quantities (2026-12-03, the user: add
depth and other Z-axis sources as input quantities, start simple on L0; everything learned on SUMO must transfer to
ROAD++, so the inputs are tagged A (identical on both), B (a pixel model on ROAD++), C (SUMO truth: teacher / upper
bound only)).

Sources of (Z, X) per box (Z: m ahead of the camera, X: m to the left):
  geo     (A) ground-plane geometry (`geo3d`): the box bottom touches the road; Z = F_Y * CAM_H / (y2 - horizon), the
          horizon fitted per video from the Car boxes (`geo3d.calibrate`; 0.5 with too few cars)
  size    (A) class height prior: Z = F_Y * H_class / box height (nominal heights; on ROAD++ the same table)
  oracle  (C) the SUMO truth: depth of the nearest footprint corner, lateral offset of the centre (`geo3d`'s truth)
  X = (0.5 - box centre x) * Z / F_X for every source.
Quantities per source s (prefix "z<s>_"), for agent rows (self_*) and per frame (the ego's view):
  self_z, self_x, self_dz (change over 1 s)
  ped_path_*  pedestrians in the ego's path (|X| < PATH_M, 0 < Z < PATH_Z): nearest Z, its closing speed (-dZ / s),
              time to reach it (Z / closing), count
  ped_near_z  nearest pedestrian ahead within |X| < NEAR_M; ped_toward: fastest lateral approach to the path (m/s)
              of the pedestrians within Z < PATH_Z and |X| < NEAR_M
  veh_path_*  vehicles in the ego's corridor (|X| < CORR_M): nearest Z, closing speed, time to collision
Pedestrian concepts (teacher, SUMO truth, ego rows; `ped_concepts`): a pedestrian in the ego's path within 10 / 20 /
40 m, one the ego reaches within 4 s at its speed, one on a junction crossing (":" road) within 30 m ahead.
Frame t of the video is world frame t (`world_preds`).
"""
import numpy as np
import torch

from src.exp_roadpp import geo3d
from src.exp_roadpp.synth.sumo import observe, traffic

SOURCES = ("geo", "size", "oracle")
HEIGHT = {**{c: v[4] for c, v in traffic.VEHICLE_CLASSES.items()}, "EmVeh": 2.5, "Ped": traffic.PED_SIZE[2]}
Q = ["self_z", "self_x", "self_dz", "ped_path_z", "ped_path_closing", "ped_path_ttc", "ped_path_n", "ped_near_z",
     "ped_toward", "veh_path_z", "veh_path_closing", "veh_path_ttc"]
PED_CONCEPTS = ["ped_path_lt_10", "ped_path_lt_20", "ped_path_lt_40", "ped_reach_lt_4", "ped_xing_ahead"]
PATH_M, PATH_Z, NEAR_M, CORR_M = 2.5, 40.0, 8.0, 1.8
TTC_CAP = 30.0
FPS = 10
NAN = float("nan")


def parse(text):
    got = {s.strip() for s in (text or "").split(",") if s.strip()}
    if "all" in got:
        got = set(SOURCES)
    bad = got - set(SOURCES)
    if bad:
        raise ValueError(f"--bi_depth: unknown sources {sorted(bad)} (known: {SOURCES}, all)")
    return [s for s in SOURCES if s in got]


def names(sources):
    return [f"z{s}_{q}" for s in SOURCES if s in sources for q in Q]


def _ttc(z, closing):
    if z != z or closing != closing:
        return NAN
    return min(z / closing, TTC_CAP) if closing > 0.1 else TTC_CAP


def horizon(vb):
    """The video's horizon (`geo3d.calibrate` on its Car boxes) of a `box_invent.VideoBoxes`."""
    boxes, cls = [], []
    for uid, (lab, _fr, bx) in vb.tubes.items():
        for b in bx:
            boxes.append(b)
            cls.append(lab)
    if not boxes:
        return 0.5
    b = torch.from_numpy(np.asarray(boxes, dtype=np.float64))[None]
    yh, _r, _n = geo3d.calibrate(b, torch.ones(b.shape[:2], dtype=torch.bool), cls)
    return yh


class VideoDepth:
    """(Z, X) per box and the derived quantities of one video. vb: its `VideoBoxes`; frames: its world frames (the
    oracle source only); video_id: the tube uid prefix."""

    def __init__(self, vb, sources, frames=None, video_id=""):
        self.vb, self.sources = vb, list(sources)
        self.frames = frames or []
        self.prefix = f"{video_id}-"
        self.names = names(self.sources)
        self.horizon = horizon(vb) if "geo" in self.sources else 0.5
        self._zx, self._frame = {}, {}

    def _sid(self, uid):
        s = str(uid)
        return s[len(self.prefix):] if s.startswith(self.prefix) else None

    def zx(self, src, uid, t):
        key = (src, uid, t)
        if key in self._zx:
            return self._zx[key]
        out = (NAN, NAN)
        b = self.vb.box(uid, t)
        if b is not None:
            cx, h, y2 = (b[0] + b[2]) / 2, b[3] - b[1], b[3]
            z = NAN
            if src == "geo":
                d = y2 - self.horizon
                z = geo3d.F_Y * geo3d.CAM_H / d if d > 1e-3 else NAN
                z = z if z == z and z <= geo3d.MAX_Z else NAN
            elif src == "size":
                lab = self.vb.tubes[uid][0]
                z = geo3d.F_Y * HEIGHT[lab] / h if lab in HEIGHT and h > 1e-3 else NAN
            elif src == "oracle":
                out = self._truth(uid, t)
                self._zx[key] = out
                return out
            out = (z, (0.5 - cx) * z / geo3d.F_X) if z == z else (NAN, NAN)
        if len(self._zx) > 200000:
            self._zx.clear()
        self._zx[key] = out
        return out

    def _truth(self, uid, t):
        if not 0 <= t < len(self.frames):
            return NAN, NAN
        fr, sid = self.frames[t], self._sid(uid)
        ego = fr["veh"].get("ego")
        if ego is None or sid is None:
            return NAN, NAN
        cam = observe.Camera(ego)
        a = fr["veh"].get(sid)
        if a is not None:
            corners = observe.footprint(a["x"], a["y"], a["angle"], a["length"], a["width"])
        elif sid in fr["ped"]:
            a = fr["ped"][sid]
            pl, pw, _ph = traffic.PED_SIZE
            corners = observe.footprint(a["x"], a["y"], a["angle"], pl, pw)
        else:
            return NAN, NAN
        return min(cam.to_cam(x, y)[0] for x, y in corners), cam.to_cam(a["x"], a["y"])[1]

    def _dz(self, src, uid, t):
        z1, z0 = self.zx(src, uid, t)[0], self.zx(src, uid, t - FPS)[0]
        return z1 - z0 if z1 == z1 and z0 == z0 else NAN

    def frame_q(self, src, t):
        key = (src, t)
        if key in self._frame:
            return self._frame[key]
        peds, vehs = [], []
        for uid in self.vb.at.get(t, []):
            g = self.vb.group.get(uid)
            if g is None:
                continue
            z, x = self.zx(src, uid, t)
            if z != z or z <= 0:
                continue
            (peds if g == "ped" else vehs).append((z, x, uid))
        q = {}
        path = sorted(p for p in peds if abs(p[1]) < PATH_M and p[0] < PATH_Z)
        if path:
            z, _x, uid = path[0]
            dz = self._dz(src, uid, t)
            q.update(ped_path_z=z, ped_path_closing=-dz if dz == dz else NAN,
                     ped_path_ttc=_ttc(z, -dz) if dz == dz else NAN)
        q["ped_path_n"] = float(len(path))
        near = [p for p in peds if abs(p[1]) < NEAR_M]
        if near:
            q["ped_near_z"] = min(p[0] for p in near)
        toward = []
        for z, x, uid in near:
            if z < PATH_Z:
                x0 = self.zx(src, uid, t - FPS)[1]
                if x0 == x0:
                    toward.append(abs(x0) - abs(x))
        if toward:
            q["ped_toward"] = max(toward)
        corr = sorted(v for v in vehs if abs(v[1]) < CORR_M)
        if corr:
            z, _x, uid = corr[0]
            dz = self._dz(src, uid, t)
            q.update(veh_path_z=z, veh_path_closing=-dz if dz == dz else NAN,
                     veh_path_ttc=_ttc(z, -dz) if dz == dz else NAN)
        if len(self._frame) > 2048:
            self._frame.clear()
        self._frame[key] = q
        return q

    def quantities(self, uid, t):
        """The depth quantities (in `names(sources)` order) of agent uid (None: the ego) at frame t; nan: n/a."""
        out = []
        for src in self.sources:
            q = dict(self.frame_q(src, t))
            if uid is not None and uid in self.vb.tubes:
                z, x = self.zx(src, uid, t)
                q.update(self_z=z, self_x=x, self_dz=self._dz(src, uid, t))
            out += [q.get(n, NAN) for n in Q]
        return out


def ped_concepts(frames, T):
    """(T, len(PED_CONCEPTS)) bool pedestrian concepts of the ego (SUMO truth, every pedestrian, seen or not)."""
    out = torch.zeros((T, len(PED_CONCEPTS)), dtype=torch.bool)
    for t in range(min(T, len(frames or []))):
        fr = frames[t]
        ego = fr["veh"].get("ego")
        if ego is None:
            continue
        cam = observe.Camera(ego)
        v = max(ego.get("speed", 0.0), 0.0)
        for p in fr["ped"].values():
            f, l = cam.to_cam(p["x"], p["y"])
            if f <= 0:
                continue
            if abs(l) < PATH_M:
                out[t, 0] |= f < 10
                out[t, 1] |= f < 20
                out[t, 2] |= f < 40
                out[t, 3] |= v > 0.5 and f / v < 4.0
            if str(p.get("road", "")).startswith(":") and f < 30 and abs(l) < 10:
                out[t, 4] = True
    return out
