"""Photo-like camera images of the SUMO videos (2026-12-06; the user: render real images, so that the depth network
(Depth Anything 3) and the optical flow (`ego_flow`) run on SUMO exactly as on ROAD++, instead of the simulator's
truth). No re-simulation: the map (net.xml: lanes, crossings, walking areas) and the recorded world states (every
vehicle / pedestrian: position, heading, size; the ego's signal) are drawn through the ego's front camera
(`observe.Camera`: the Waymo front camera, 50 deg horizontal field of view, 2 m above the road).

  ground     a top-view texture per map (TEX_RES m per pixel): asphalt with grain, lane lines (dashed between lanes
             of one direction, solid at the edges, yellow in the middle), stop lines, zebra crossings, pavements,
             grass; every pixel below the horizon samples it by its ray / ground-plane intersection (cv2.remap),
             with haze in the distance
  objects    3D boxes painted far to near (back faces culled, clipped at the near plane, lambert shading):
             buildings with windows along the roads (fixed per map), vehicles (body, cabin, wheels; a colour per id),
             pedestrians (legs, torso, head), cyclists, the ego's signal head on a mast with its lamp lit
  sky        a gradient above the horizon
The images: <dataset>/frames/<vid>/%05d.jpg, the frame index k of the world states (gt frame k + 1), W_OUT x H_OUT
(half the Waymo size; the boxes are normalised, so they fit). Optionally the true depth (--depth_gt, every
DEPTH_EVERY-th frame at a quarter of the size) to calibrate the depth network: <dataset>/meta/depth_gt/<vid>.npz.

    ./run_roadpp_docker.sh --gpu none --sumo_photo -- --dataset <dir> --sample 6        # a few frames to look at
    ./run_roadpp_docker.sh --gpu none --sumo_photo -- --dataset <dir> --all --workers 32 --depth_gt
"""
import argparse
import gzip
import json
import math
import zlib
from pathlib import Path

import numpy as np

from src.exp_roadpp.synth.sumo import observe, traffic

W_OUT, H_OUT = 960, 640
FX_OUT = observe.FX * W_OUT / observe.W_IMG
CAM_H = observe.CAM_HEIGHT
TEX_RES = 0.1                   # m per texture pixel
TEX_MARGIN = 80.0               # m of land around the network
MAX_DIST = 160.0                # m: the ground beyond is haze
NEAR = 0.4                      # m: the near clipping plane
HAZE = 140.0                    # m: haze scale
SUN = np.array([0.45, -0.35, 0.82])
SUN = SUN / np.linalg.norm(SUN)
DEPTH_EVERY = 5
COL = {"asphalt": (70, 72, 75), "paving": (170, 168, 160), "grass": (82, 110, 62), "white": (225, 225, 222),
       "yellow": (60, 180, 215), "sky_top": (205, 150, 95), "sky_low": (235, 220, 205), "haze": (200, 200, 198)}
CAR_PALETTE = [(40, 40, 160), (200, 200, 200), (30, 30, 30), (150, 150, 150), (30, 90, 30), (160, 120, 60),
               (220, 220, 220), (60, 60, 100), (20, 120, 200), (120, 30, 30)]          # BGR
FACADES = [(140, 160, 180), (120, 130, 150), (170, 175, 180), (90, 110, 140), (150, 140, 120), (110, 100, 90)]


# ---------------------------------------------------------------- the map: ground texture and buildings
def _offset(shape, d):
    out = []
    for i, (x, y) in enumerate(shape):
        a, b = shape[max(0, i - 1)], shape[min(len(shape) - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1.0
        out.append((x - dy / n * d, y + dx / n * d))
    return out


def _resample(shape, step):
    """Points every `step` m along a polyline, with the unit direction at each."""
    pts = []
    for (x0, y0), (x1, y1) in zip(shape[:-1], shape[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-6:
            continue
        n = max(1, int(seg / step))
        for i in range(n):
            a = i / n
            pts.append((x0 + a * (x1 - x0), y0 + a * (y1 - y0), (x1 - x0) / seg, (y1 - y0) / seg))
    return pts


class MapScene:
    """The static part of one map: the ground texture (BGR uint8, TEX_RES m per pixel, origin x0 / y1 top left)
    and the buildings (boxes with windows)."""

    def __init__(self, net_file, seed=0):
        import cv2
        import sumolib
        net = sumolib.net.readNet(str(net_file), withInternal=True, withPedestrianConnections=True)
        (bx0, by0), (bx1, by1) = net.getBBoxXY()
        self.x0, self.y1 = bx0 - TEX_MARGIN, by1 + TEX_MARGIN
        w = int((bx1 - bx0 + 2 * TEX_MARGIN) / TEX_RES)
        h = int((by1 - by0 + 2 * TEX_MARGIN) / TEX_RES)
        rng = np.random.default_rng(zlib.crc32(str(net_file).encode()) + seed)
        tex = np.empty((h, w, 3), np.uint8)
        tex[:] = COL["grass"]
        noise = cv2.resize(rng.normal(0, 9, (h // 4 + 1, w // 4 + 1)).astype(np.float32), (w, h))
        for ch, a in enumerate((0.8, 1.0, 0.7)):
            tex[..., ch] = np.clip(tex[..., ch] + noise * a, 0, 255).astype(np.uint8)
        del noise
        paved = np.zeros((h, w), np.uint8)
        P = lambda pts: np.array([[(x - self.x0) / TEX_RES, (self.y1 - y) / TEX_RES] for x, y in pts], np.int32)
        poly = lambda shape, wd: _offset(shape, wd / 2) + _offset(shape, -wd / 2)[::-1]
        edges = net.getEdges(withInternal=True)
        for kind in ("paving", "asphalt"):
            for e in edges:
                func = e.getFunction()
                for ln in e.getLanes():
                    shape = ln.getShape()
                    if func == "walkingarea":
                        if kind == "paving":
                            cv2.fillPoly(tex, [P(shape)], COL["paving"])
                            cv2.fillPoly(paved, [P(shape)], 1)
                        continue
                    if func == "crossing":
                        continue
                    ped_only = ln.allows("pedestrian") and not ln.allows("passenger")
                    if (kind == "paving") != ped_only:
                        continue
                    cv2.fillPoly(tex, [P(poly(shape, ln.getWidth()))], COL[kind])
                    cv2.fillPoly(paved, [P(poly(shape, ln.getWidth() + (0.6 if kind == "asphalt" else 0)))], 1)
        # grain: asphalt and paving get speckles and patches (features for the optical flow)
        g = rng.normal(0, 7, (h, w)).astype(np.float32)
        g += cv2.resize(rng.normal(0, 6, (h // 40 + 1, w // 40 + 1)).astype(np.float32), (w, h))
        g[paved == 0] = 0
        for ch in range(3):
            tex[..., ch] = np.clip(tex[..., ch] + g, 0, 255).astype(np.uint8)
        del g
        # markings
        lw = max(1, int(round(0.15 / TEX_RES)))
        for e in edges:
            func = e.getFunction()
            if func == "crossing":
                for ln in e.getLanes():
                    wd = ln.getWidth()
                    for x, y, dx, dy in _resample(ln.getShape(), 1.0):
                        rx, ry = -dy, dx
                        c = [(x - dx * 0.25 + rx * wd / 2, y - dy * 0.25 + ry * wd / 2),
                             (x + dx * 0.25 + rx * wd / 2, y + dy * 0.25 + ry * wd / 2),
                             (x + dx * 0.25 - rx * wd / 2, y + dy * 0.25 - ry * wd / 2),
                             (x - dx * 0.25 - rx * wd / 2, y - dy * 0.25 - ry * wd / 2)]
                        cv2.fillPoly(tex, [P(c)], COL["white"])
                continue
            if func != "":
                continue
            lanes = [ln for ln in e.getLanes() if ln.allows("passenger")]
            if not lanes:
                continue
            lanes.sort(key=lambda ln: ln.getIndex())
            for i, ln in enumerate(lanes):
                shape, wd = ln.getShape(), ln.getWidth()
                left = _offset(shape, wd / 2)
                if i < len(lanes) - 1:            # dashed between lanes of one direction
                    pts = _resample(left, 1.0)
                    for j in range(0, len(pts) - 3, 9):
                        cv2.line(tex, tuple(P([pts[j][:2]])[0]), tuple(P([pts[j + 3][:2]])[0]), COL["white"], lw)
                else:                              # the middle of the road
                    cv2.polylines(tex, [P(left)], False, COL["yellow"], lw)
                if i == 0:
                    cv2.polylines(tex, [P(_offset(shape, -wd / 2))], False, COL["white"], lw)
                if e.getToNode().getType() != "dead_end":     # a stop line before the junction
                    (xa, ya), (xb, yb) = shape[-2], shape[-1]
                    n_ = math.hypot(xb - xa, yb - ya) or 1.0
                    dx, dy = (xb - xa) / n_, (yb - ya) / n_
                    rx, ry = -dy, dx
                    sx, sy = xb - dx * 0.4, yb - dy * 0.4
                    c = [(sx + rx * wd / 2, sy + ry * wd / 2), (sx - rx * wd / 2, sy - ry * wd / 2)]
                    cv2.line(tex, tuple(P([c[0]])[0]), tuple(P([c[1]])[0]), COL["white"], max(1, int(0.4 / TEX_RES)))
        self.tex = cv2.GaussianBlur(tex, (3, 3), 0)
        self.paved = paved
        self.buildings = self._buildings(net, rng)

    def _free(self, corners):
        """True if no paved texture pixel lies in the footprint (and it is on the texture)."""
        import cv2
        h, w = self.paved.shape
        pts = np.array([[(x - self.x0) / TEX_RES, (self.y1 - y) / TEX_RES] for x, y in corners], np.int32)
        if (pts < 0).any() or (pts[:, 0] >= w).any() or (pts[:, 1] >= h).any():
            return False
        (c0, r0), (c1, r1) = pts.min(0), pts.max(0) + 1
        m = np.zeros((r1 - r0, c1 - c0), np.uint8)
        cv2.fillPoly(m, [pts - [c0, r0]], 1)
        return not (m & self.paved[r0:r1, c0:c1]).any()

    def _buildings(self, net, rng):
        """Boxes beside the normal edges: every ~20 m on both sides, outside the pavements; random size, facade."""
        out = []
        for e in net.getEdges(withInternal=False):
            if e.getFunction() != "":
                continue
            lanes = e.getLanes()
            half = sum(ln.getWidth() for ln in lanes) / 2
            shape = e.getShape()
            for x, y, dx, dy in _resample(shape, 20.0):
                for side in (1, -1):
                    if rng.random() < 0.25:
                        continue
                    rx, ry = dy * side, -dx * side            # side = 1: right of the edge's direction
                    L, D, Hh = rng.uniform(10, 18), rng.uniform(8, 14), rng.uniform(5, 22)
                    off = half + rng.uniform(7, 12) + D / 2
                    cx, cy = x + rx * off, y + ry * off
                    corners = [(cx + dx * a + rx * b, cy + dy * a + ry * b)
                               for a, b in ((L / 2, D / 2), (L / 2, -D / 2), (-L / 2, -D / 2), (-L / 2, D / 2))]
                    if self._free(corners):
                        out.append({"corners": corners, "z0": 0.0, "z1": Hh,
                                    "color": FACADES[int(rng.integers(len(FACADES)))], "windows": True})
        return out


# ---------------------------------------------------------------- one frame
class Painter:
    """Draws boxes through the camera into an image (and optionally a depth image)."""

    def __init__(self, cam, img, depth=None):
        self.cam, self.img, self.depth = cam, img, depth
        self.cx, self.cy = W_OUT / 2, H_OUT / 2

    def cam3(self, x, y, z):
        f, l = self.cam.to_cam(x, y)
        return np.array([f, l, z - CAM_H])

    def face(self, pts3, color, shade=1.0):
        """One planar polygon (world points (x, y, z)), clipped at the near plane."""
        import cv2
        P = [self.cam3(*p) for p in pts3]
        out = []
        for i in range(len(P)):                       # Sutherland-Hodgman against f >= NEAR
            a, b = P[i], P[(i + 1) % len(P)]
            ina, inb = a[0] >= NEAR, b[0] >= NEAR
            if ina:
                out.append(a)
            if ina != inb:
                t = (NEAR - a[0]) / (b[0] - a[0])
                out.append(a + t * (b - a))
        if len(out) < 3:
            return
        uv = np.array([[self.cx - FX_OUT * p[1] / p[0], self.cy - FX_OUT * p[2] / p[0]] for p in out])
        if (uv[:, 0].max() < 0 or uv[:, 0].min() > W_OUT or uv[:, 1].max() < 0 or uv[:, 1].min() > H_OUT
                or np.abs(uv).max() > 1e5):
            return
        c = tuple(int(np.clip(v * shade, 0, 255)) for v in color)
        pts = np.round(uv).astype(np.int32)
        cv2.fillPoly(self.img, [pts], c, lineType=cv2.LINE_AA)
        if self.depth is not None:
            cv2.fillPoly(self.depth, [np.round(uv / 4).astype(np.int32)], float(np.mean([p[0] for p in out])))

    def box(self, corners, z0, z1, color, windows=False):
        """A box over a footprint (4 corners, counter-clockwise or not); faces away from the camera culled."""
        cx = sum(c[0] for c in corners) / 4
        cy = sum(c[1] for c in corners) / 4
        faces = []
        for i in range(4):
            (xa, ya), (xb, yb) = corners[i], corners[(i + 1) % 4]
            mx, my = (xa + xb) / 2, (ya + yb) / 2
            nx, ny = mx - cx, my - cy                  # outward normal (from the centre)
            vx, vy = self.cam.x - mx, self.cam.y - my
            if nx * vx + ny * vy <= 0:
                continue
            n = np.array([nx, ny, 0.0]) / (math.hypot(nx, ny) or 1.0)
            d = math.hypot(mx - self.cam.x, my - self.cam.y)
            faces.append((d, [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], 0.55 + 0.45 * max(0.0, n @ SUN),
                          (xa, ya, xb, yb, n)))
        if z1 > CAM_H:
            pass                                       # the top is not seen from below
        else:
            faces.append((0.0, [(x, y, z1) for x, y in corners], 0.55 + 0.45 * SUN[2], None))
        for _d, pts, shade, side in sorted(faces, key=lambda f: -f[0]):
            self.face(pts, color, shade)
            if windows and side is not None:
                self._windows(side, z0, z1, shade)

    def _windows(self, side, z0, z1, shade):
        xa, ya, xb, yb, n = side
        L = math.hypot(xb - xa, yb - ya)
        if L < 3:
            return
        ux, uy = (xb - xa) / L, (yb - ya) / L
        ox, oy = n[0] * 0.05, n[1] * 0.05
        for zb in np.arange(z0 + 1.0, z1 - 1.6, 3.0):
            for a in np.arange(1.0, L - 1.4, 2.6):
                p0 = (xa + ux * a + ox, ya + uy * a + oy)
                p1 = (xa + ux * (a + 1.3) + ox, ya + uy * (a + 1.3) + oy)
                self.face([(p0[0], p0[1], zb), (p1[0], p1[1], zb), (p1[0], p1[1], zb + 1.5),
                           (p0[0], p0[1], zb + 1.5)], (60, 50, 40), shade)


class Renderer:
    """Frames of one video: the ground by inverse perspective from the map texture, then the objects."""

    def __init__(self, scene):
        self.scene = scene
        v, u = np.mgrid[0:H_OUT, 0:W_OUT].astype(np.float32)
        below = v > H_OUT / 2 + 0.5
        f = np.where(below, FX_OUT * CAM_H / np.maximum(v - H_OUT / 2, 0.5), np.inf).astype(np.float32)
        self.f = np.minimum(f, MAX_DIST)
        self.l = ((W_OUT / 2 - u) * self.f / FX_OUT).astype(np.float32)
        self.below = below & (f <= MAX_DIST)
        t = np.clip((H_OUT / 2 - v) / (H_OUT / 2), 0, 1)[..., None]
        self.sky = ((1 - t) * np.array(COL["sky_low"]) + t * np.array(COL["sky_top"])).astype(np.uint8)
        self.haze = (1 - np.exp(-self.f / HAZE))[..., None]

    def frame(self, fr, depth=False):
        import cv2
        sc = self.scene
        ego = fr["veh"]["ego"]
        cam = observe.Camera(ego)
        X = cam.x + self.f * cam.fx + self.l * cam.lx
        Y = cam.y + self.f * cam.fy + self.l * cam.ly
        mx = ((X - sc.x0) / TEX_RES).astype(np.float32)
        my = ((sc.y1 - Y) / TEX_RES).astype(np.float32)
        ground = cv2.remap(sc.tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=COL["grass"])
        g = (1 - self.haze) * ground + self.haze * np.array(COL["haze"])
        img = np.where(self.below[..., None], g, self.sky).astype(np.uint8)
        dimg = None
        if depth:
            dimg = cv2.resize(np.where(self.below, self.f, MAX_DIST * 2), (W_OUT // 4, H_OUT // 4),
                              interpolation=cv2.INTER_NEAREST).astype(np.float32)
        pa = Painter(cam, img, dimg)
        objs = []
        for b in sc.buildings:
            objs.append((b["corners"], b["z0"], b["z1"], b["color"], "building"))
        for vid, v in fr["veh"].items():
            if vid == "ego":
                continue
            objs.append((vid, v, None, None, "vehicle"))
        for pid, p in fr["ped"].items():
            objs.append((pid, p, None, None, "ped"))
        tl = fr.get("tl")

        def dist(o):
            if o[4] == "building":
                xs, ys = zip(*o[0])
                f, l = cam.to_cam(sum(xs) / 4, sum(ys) / 4)
            else:
                f, l = cam.to_cam(o[1]["x"], o[1]["y"])
            return math.hypot(f, l), f
        items = []
        for o in objs:
            d, f = dist(o)
            if f < -20 or d > MAX_DIST + 40:
                continue
            items.append((d, o))
        for _d, o in sorted(items, key=lambda x: -x[0]):
            if o[4] == "building":
                pa.box(o[0], o[1], o[2], o[3], windows=True)
            elif o[4] == "vehicle":
                self._vehicle(pa, o[0], o[1])
            else:
                self._ped(pa, o[0], o[1])
        if tl and "far_x" in tl:
            self._signal(pa, tl, ego)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        return img, dimg

    @staticmethod
    def _vehicle(pa, vid, v):
        L, W, Hh = v["length"], v["width"], v["height"]
        col = CAR_PALETTE[zlib.crc32(vid.encode()) % len(CAR_PALETTE)]
        fp = lambda l_, w_, dl=0.0: observe.footprint(v["x"] + observe.heading(v["angle"])[0] * dl,
                                                    v["y"] + observe.heading(v["angle"])[1] * dl, v["angle"], l_, w_)
        if v["cls"] in ("Cyc", "Mobike"):
            pa.box(fp(L, 0.25), 0.3, 0.9, (40, 40, 40))
            pa.box(fp(0.5, 0.45), 0.9, 1.75, col)
            return
        pa.box(fp(L * 0.9, W * 0.95), 0.0, 0.35, (25, 25, 25))                      # wheels / under body
        if v["cls"] == "Car":
            pa.box(fp(L, W), 0.3, Hh * 0.6, col)
            pa.box(fp(L * 0.55, W * 0.9, -0.2), Hh * 0.6, Hh, (60, 55, 50))         # cabin (glass)
        else:
            pa.box(fp(L, W), 0.3, Hh, col)
            pa.box(fp(L * 0.15, W * 1.01, L * 0.42), Hh * 0.45, Hh * 0.85, (60, 55, 50))   # windscreen band

    @staticmethod
    def _ped(pa, pid, p):
        col = CAR_PALETTE[zlib.crc32(pid.encode()) % len(CAR_PALETTE)]
        fp = lambda l_, w_: observe.footprint(p["x"], p["y"], p["angle"], l_, w_)
        pa.box(fp(0.3, 0.4), 0.0, 0.85, (50, 45, 40))
        pa.box(fp(0.3, 0.45), 0.85, 1.45, col)
        pa.box(fp(0.22, 0.2), 1.45, 1.75, (140, 170, 210))

    @staticmethod
    def _signal(pa, tl, ego):
        st = (tl.get("state") or "")[:1]
        lamp = {"r": (40, 40, 230), "R": (40, 40, 230), "y": (40, 200, 240), "Y": (40, 200, 240), "u": (40, 200, 240),
                "g": (90, 220, 60), "G": (90, 220, 60)}.get(st, (60, 60, 60))
        x, y = tl["far_x"], tl["far_y"]
        hx, hy = observe.heading(ego["angle"])
        rx, ry = hy, -hx
        sl, sw, sh = traffic.TL_SIZE
        zb = traffic.TL_BOTTOM
        px, py = x + rx * 6.0, y + ry * 6.0                                         # the pole, 6 m to the right
        pa.box(observe.footprint(px, py, ego["angle"], 0.3, 0.3), 0.0, zb + sh + 0.3, (90, 90, 90))
        mid = observe.footprint((x + px) / 2, (y + py) / 2, ego["angle"] + 90, 6.0, 0.15)
        pa.box(mid, zb + sh + 0.1, zb + sh + 0.3, (90, 90, 90))                     # the mast arm
        pa.box(observe.footprint(x, y, ego["angle"], sl, sw), zb, zb + sh, (30, 30, 30))
        z = {"r": 0.8, "R": 0.8, "y": 0.5, "Y": 0.5, "u": 0.5}.get(st, 0.2)
        fx_, fy_ = x - hx * (sl / 2 + 0.03), y - hy * (sl / 2 + 0.03)              # the lamp on the face to the ego
        pa.face([(fx_ + rx * 0.12, fy_ + ry * 0.12, zb + z * sh - 0.12),
                 (fx_ - rx * 0.12, fy_ - ry * 0.12, zb + z * sh - 0.12),
                 (fx_ - rx * 0.12, fy_ - ry * 0.12, zb + z * sh + 0.12),
                 (fx_ + rx * 0.12, fy_ + ry * 0.12, zb + z * sh + 0.12)], lamp, 1.0)


# ---------------------------------------------------------------- videos
_SCENES = {}


def scene_of(dataset, vid):
    from src.exp_roadpp.synth.sumo import render
    net_file, _name = render.network_of(Path(dataset), vid)
    key = str(net_file)
    if key not in _SCENES:
        _SCENES.clear()                                # one map at a time per worker (videos sorted by map)
        _SCENES[key] = MapScene(net_file)
    return _SCENES[key]


def render_video(job):
    """Every frame of one video -> <dataset>/frames/<vid>/%05d.jpg (+ the true depth); skips finished videos."""
    import cv2
    dataset, vid, depth_gt, quality = job
    dataset = Path(dataset)
    out = dataset / "frames" / vid
    with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
        world = json.load(fh)
    numf = json.loads((dataset / "gt" / f"{vid}_gt.json").read_text())["data"]["numf"]
    T = min(len(world), numf)
    if out.is_dir() and len(list(out.glob("*.jpg"))) >= T:
        return vid, 0
    out.mkdir(parents=True, exist_ok=True)
    rd = Renderer(scene_of(dataset, vid))
    depths = []
    for k in range(T):
        want_d = depth_gt and k % DEPTH_EVERY == 0
        img, d = rd.frame(world[k], depth=want_d)
        cv2.imwrite(str(out / f"{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if want_d:
            depths.append(d.astype(np.float16))
    if depth_gt and depths:
        (dataset / "meta" / "depth_gt").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dataset / "meta" / "depth_gt" / f"{vid}.npz", depth=np.stack(depths),
                            frames=np.arange(0, T, DEPTH_EVERY)[:len(depths)])
    return vid, T


def main():
    import cv2
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sample", type=int, default=0, help="render this many frames of a few videos to look at")
    ap.add_argument("--all", action="store_true", help="every frame of every video -> frames/<vid>/%%05d.jpg")
    ap.add_argument("--videos", type=int, default=0, help="at most this many videos (--all; 0: all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--depth_gt", action="store_true", help="also the true depth (meta/depth_gt/<vid>.npz)")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--out", type=str, default="", help="--sample: the output folder (default <dataset>/render_photo)")
    args, _rest = ap.parse_known_args()
    cv2.setNumThreads(1)
    dataset = Path(args.dataset)
    vids = sorted(p.name[:-len("_gt.json")] for p in (dataset / "gt").glob("*_gt.json"))
    idx = dataset / "meta" / "maps.json"
    if idx.exists():                                   # by map: a worker builds each map scene once
        mp = json.loads(idx.read_text())["videos"]
        vids.sort(key=lambda v: (mp.get(v, ""), v))
    if args.sample:
        out = Path(args.out) if args.out else dataset / "render_photo"
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        for vid in [vids[i] for i in rng.choice(len(vids), min(args.sample, len(vids)), replace=False)]:
            with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
                world = json.load(fh)
            rd = Renderer(scene_of(dataset, vid))
            for k in (len(world) // 4, len(world) // 2, 3 * len(world) // 4):
                img, d = rd.frame(world[k], depth=True)
                cv2.imwrite(str(out / f"{vid}_f{k:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                dv = np.clip(d / 60.0, 0, 1)
                cv2.imwrite(str(out / f"{vid}_f{k:05d}_depth.png"), (255 * (1 - dv)).astype(np.uint8))
            print(f"[photo] {vid}: 3 frames -> {out}", flush=True)
        return
    if args.all:
        jobs = [(str(dataset), v, args.depth_gt, args.quality) for v in vids[:args.videos or None]]
        n = 0
        with ProcessPoolExecutor(args.workers) as ex:
            for i, (vid, T) in enumerate(ex.map(render_video, jobs, chunksize=4)):
                n += T
                if i % 50 == 0:
                    print(f"[photo] {i + 1}/{len(jobs)} videos, {n} frames rendered", flush=True)
        print(f"[photo] done: {len(jobs)} videos, {n} new frames -> {dataset}/frames", flush=True)


if __name__ == "__main__":
    main()
