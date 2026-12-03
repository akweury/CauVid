"""Predicate invention from observable raw material (2026-12-03, the user: the world predicates are privileged SUMO
state, partly the labels' own definitions; invent from what a real dataset has too: boxes, their size, motion and
position, the classes, and their relations; train on SUMO, assume it transfers to ROAD++; use SUMO's truth as a
teacher: which box compositions come closest to the hidden concepts; and invent with the gestalt principles).

Raw material: the box file of step_dataset (per tube: ROAD++ class, frames, normalized x1 y1 x2 y2), the same format
for SUMO and ROAD++, and the ego flow cache (`ego_flow`, camera optical flow) where it exists. The ego has no box (it
is the camera). Quantities favour scale-free / image-relative forms (rates, ratios, offsets in own widths).

v2 (after the first quick run: no head predicate, concepts barely above the trivial F1): + ego motion (the camera
moves, so box motion = own motion + ego motion), + ego-compensated motion, + each agent's own lead (along its motion),
+ gestalt quantities, concepts fitted per row type (ego / vehicle / pedestrian) against the trivial F1, head
predicates at recall >= 0.7 and as ANDs of two.

Grammar (`QUANTITIES`), per at-risk row (agent a at frame t; 10 fps; "loom" = d ln(box area) / dt, > 0 approaching):
  self    a's box: position (cx, bottom, |offset from the centre| in own widths), aspect, looming and lateral /
          vertical speed (own widths / s) over 0.5, 1, 2 s, looming acceleration, aspect change, moving toward the
          centre line, track age, max looming of the last 3 s
  comp    a's motion minus the ego's: looming minus the scene's median looming; lateral image speed corrected by
          the flow yaw (else by the traffic light's drift)
  ego     the camera's motion: median looming of all boxes; the largest traffic light box (count, height,
          looming and drift over 2 s: a static object, so its motion is the ego's); flow speed and yaw
  scene   per class group veh / ped / cyc (a left out): count, count in the ego corridor (|cx - 0.5| < 0.15), the
          nearest (tallest) corridor agent's height, looming and lateral speed, max looming, max speed toward the
          centre line
  pair    per group, a's nearest other agent: distance in a's widths, vertical offset in a's heights, size ratio,
          IoU, closing speed
  lead    a's own lead vehicle: along a's image motion if it moves, else in depth (nearer if a approaches, farther
          otherwise) within its lane width; distance, size ratio, relative looming, closing speed, queue length
          (leads followed up to 5); for the ego, the tallest corridor vehicle
  gestalt groups per frame by proximity (centres closer than 1.5 x the larger height), similarity (same kind, size
          ratio within 2) and common fate (lateral image speed within 0.03 / s, looming within 0.15 / s): a's group
          size, its other members' mean looming and lateral speed, a's deviation from its near same-kind agents
          (the one that differs), near agents of the same class, share of near ones moving, share of group mates
          that started moving in the last second; scene: the corridor lead's group size and relative looming, the
          share of moving vehicles going the majority way, the number of groups
A predicate = "q < c" or "q > c" (c at the 5..95 % quantiles of the val rows); false where q is undefined.

Per head on the val videos: predicates (single, or an AND of two) with recall on the hit rows >= --bi_recall and
coverage of the non-hit rows <= --bi_coverage, by lift, near copies dropped, <= --bi_keep. Checked on test: recall,
coverage, out-of-fold AP of a logistic regression on the AtomFormer's logit plus the predicate(s) minus the logit.
Concept teacher (SUMO, --bi_concepts): per row type (ego rows: the ego's concepts; vehicle / pedestrian rows: the
agent's) and per world concept (`world_preds`), the best box predicate or AND / OR of two by F1 on val; test F1 vs
the trivial F1 (always true: 2p / (1 + p)) and a depth-3 tree on every quantity (how much the boxes hold).

    ./run_roadpp_docker.sh --gpu 3 --box_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor
Writes <output_dir>/sync/<time>_box_invent/box_invent.md / .json / predicates.json (the spec for step 2: new atoms).
"""
import math
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

# The project modules are imported in main(): step05 imports `box_preds`, which imports this module's grammar, so a
# top-level import of step05 / rule_lab here would be circular.

VERSION = "b2"
FPS = 10
GROUPS = {"veh": ("Car", "Bus", "MedVeh", "LarVeh", "EmVeh"), "ped": ("Ped",), "cyc": ("Cyc", "Mobike")}
TL_LABELS = ("TL", "OthTL")
KIND = {"veh": "vehicle", "cyc": "vehicle", "ped": "pedestrian"}      # gestalt kinds (two-wheelers are vehicles)
CORRIDOR = 0.15
KS = (5, 10, 20)
NEAR = 1.5                 # gestalt proximity: centres closer than NEAR x the larger height
SAME_VX, SAME_LOOM = 0.03, 0.15
MOVING = 0.1               # |compensated looming| or |lateral speed in own widths / s| above this: moving
STARTED = 0.2              # rise of that motion over 1 s: started moving
NAN = float("nan")

SELF_Q = (["self_cx", "self_bottom", "self_abs_off", "self_aspect"]
          + [f"self_loom_{k}" for k in KS] + [f"self_vx_{k}" for k in KS] + [f"self_vy_{k}" for k in KS]
          + ["self_loom_acc", "self_daspect_10", "self_toward_center", "self_age", "self_max_loom_30"])
COMP_Q = ["comp_loom", "comp_vx"]
EGO_Q = ["ego_scene_loom", "ego_tl_count", "ego_tl_h", "ego_tl_loom", "ego_tl_vx", "ego_tl_vy", "ego_flow_speed",
         "ego_flow_yaw"]
SCENE_Q = [f"{g}_{q}" for g in GROUPS for q in ("count", "corr_count", "corr_h", "corr_loom", "corr_vx",
                                                 "max_loom", "max_toward")]
PAIR_Q = [f"near_{g}_{q}" for g in GROUPS for q in ("dist", "dy", "size", "iou", "closing")]
LEAD_Q = ["lead_dist", "lead_size", "lead_loom_rel", "lead_closing", "lead_queue"]
GST_Q = ["gst_group_size", "gst_group_loom", "gst_group_vx", "gst_dev_loom", "gst_dev_vx", "gst_same_near",
         "gst_near_moving", "gst_group_started", "gst_corr_group_size", "gst_corr_group_loom", "gst_flow_frac",
         "gst_n_groups"]
QUANTITIES = SELF_Q + COMP_Q + EGO_Q + SCENE_Q + PAIR_Q + LEAD_Q + GST_Q


def _nanmean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


# ---------------------------------------------------------------- box quantities (pure, numpy)
class VideoBoxes:
    """The boxes of one video: {uid: {"label", "frames" (K,), "boxes" (K, 4)}} -> quantities per (agent, frame).
    flow: {"yaw": (grid, values), "speed": (grid, values)} of the ego flow, or None."""

    def __init__(self, tubes, flow=None):
        self.tubes = {}
        self.at = defaultdict(list)                       # frame -> uids
        for uid, tb in tubes.items():
            fr = np.asarray(tb["frames"]).astype(np.int64)
            bx = np.asarray(tb["boxes"], dtype=np.float64)
            o = np.argsort(fr)
            self.tubes[uid] = (str(tb["label"]), fr[o], bx[o])
            for f in fr:
                self.at[int(f)].append(uid)
        self.group = {uid: next((g for g, ls in GROUPS.items() if lab in ls), None)
                      for uid, (lab, _f, _b) in self.tubes.items()}
        self.is_tl = {uid: lab in TL_LABELS for uid, (lab, _f, _b) in self.tubes.items()}
        self.flow = flow
        self._frames = {}

    # ---- single boxes
    def box(self, uid, t):
        if uid not in self.tubes:
            return None
        _lab, fr, bx = self.tubes[uid]
        i = np.searchsorted(fr, t)
        return bx[i] if i < len(fr) and fr[i] == t else None

    @staticmethod
    def _geo(b):
        w, h = max(b[2] - b[0], 1e-4), max(b[3] - b[1], 1e-4)
        return w, h, (b[0] + b[2]) / 2, b[3]

    def loom(self, uid, t, k):
        b0, b1 = self.box(uid, t - k), self.box(uid, t)
        if b0 is None or b1 is None:
            return NAN
        w0, h0, _, _ = self._geo(b0)
        w1, h1, _, _ = self._geo(b1)
        return math.log((w1 * h1) / (w0 * h0)) / (k / FPS)

    def img_vel(self, uid, t, k):
        """(centre x, bottom y) speed in image fractions / s."""
        b0, b1 = self.box(uid, t - k), self.box(uid, t)
        if b0 is None or b1 is None:
            return NAN, NAN
        _w0, _h0, cx0, y0 = self._geo(b0)
        _w1, _h1, cx1, y1 = self._geo(b1)
        return (cx1 - cx0) / (k / FPS), (y1 - y0) / (k / FPS)

    def vel(self, uid, t, k):
        """(lateral speed in own widths / s, vertical speed of the bottom in own heights / s)."""
        b1 = self.box(uid, t)
        vx, vy = self.img_vel(uid, t, k)
        if b1 is None or vx != vx:
            return NAN, NAN
        w1, h1, _, _ = self._geo(b1)
        return vx / w1, vy / h1

    def _flow_at(self, name, t):
        if not self.flow or name not in self.flow:
            return NAN
        grid, vals = self.flow[name]
        i = np.searchsorted(grid, t, side="right") - 1
        return float(vals[i]) if 0 <= i < len(vals) and t - grid[i] <= 4 else NAN

    # ---- one frame: geometry, motion, ego motion, gestalt groups (cached)
    def frame(self, t):
        if t in self._frames:
            return self._frames[t]
        uids = [u for u in self.at.get(t, []) if self.group[u] is not None]
        geo = {u: self._geo(self.box(u, t)) for u in uids}
        loom = {u: self.loom(u, t, 10) for u in uids}
        ivx = {u: self.img_vel(u, t, 10)[0] for u in uids}
        scene_loom = float(np.nanmedian([loom[u] for u in uids])) if any(loom[u] == loom[u] for u in uids) else NAN
        tls = [u for u in self.at.get(t, []) if self.is_tl[u]]
        tl = max(tls, key=lambda u: self._geo(self.box(u, t))[1]) if tls else None
        tl_v = self.img_vel(tl, t, 20) if tl else (NAN, NAN)
        ego = {"ego_scene_loom": scene_loom, "ego_tl_count": float(len(tls)),
               "ego_tl_h": self._geo(self.box(tl, t))[1] if tl else NAN,
               "ego_tl_loom": self.loom(tl, t, 20) if tl else NAN, "ego_tl_vx": tl_v[0], "ego_tl_vy": tl_v[1],
               "ego_flow_speed": self._flow_at("speed", t), "ego_flow_yaw": self._flow_at("yaw", t)}
        # gestalt: union-find over proximity + similarity + common fate
        parent = {u: u for u in uids}

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u
        near = defaultdict(list)                           # proximity + same kind (for deviations)
        for i, a in enumerate(uids):
            wa, ha, cxa, ya = geo[a]
            for b in uids[i + 1:]:
                if KIND[self.group[a]] != KIND[self.group[b]]:
                    continue
                wb, hb, cxb, yb = geo[b]
                if math.hypot(cxa - cxb, ya - yb) >= NEAR * max(ha, hb):
                    continue
                near[a].append(b)
                near[b].append(a)
                if not 0.5 <= ha / hb <= 2.0:
                    continue
                if (abs(ivx[a] - ivx[b]) < SAME_VX and abs(loom[a] - loom[b]) < SAME_LOOM):   # nan: no link
                    parent[find(a)] = find(b)
        comp = {u: find(u) for u in uids}
        members = defaultdict(list)
        for u in uids:
            members[comp[u]].append(u)
        out = {"uids": uids, "geo": geo, "loom": loom, "ivx": ivx, "ego": ego, "comp": comp, "members": members,
               "near": near}
        if len(self._frames) > 512:
            self._frames.clear()
        self._frames[t] = out
        return out

    def _motion(self, u, t, scene_loom):
        """Own motion magnitude: |looming - the scene's| + |lateral speed| in own widths / s."""
        lo = self.loom(u, t, 10)
        vx, _ = self.vel(u, t, 10)
        if lo != lo or vx != vx:
            return NAN
        return abs(lo - (scene_loom if scene_loom == scene_loom else 0.0)) + abs(vx)

    # ---- quantity blocks
    def self_q(self, uid, t):
        b = self.box(uid, t)
        if b is None:
            return [NAN] * len(SELF_Q)
        w, h, cx, y2 = self._geo(b)
        q = [cx, y2, abs(cx - 0.5) / w, w / h]
        q += [self.loom(uid, t, k) for k in KS]
        v = [self.vel(uid, t, k) for k in KS]
        q += [x for x, _ in v] + [y for _, y in v]
        q.append(self.loom(uid, t, 5) - self.loom(uid, t - 10, 5))
        b10 = self.box(uid, t - 10)
        if b10 is not None:
            w0, h0, cx0, _ = self._geo(b10)
            q += [math.log((w / h) / (w0 / h0)), (abs(cx0 - 0.5) - abs(cx - 0.5)) / w]
        else:
            q += [NAN, NAN]
        q.append((t - self.tubes[uid][1][0]) / FPS)
        looms = [x for x in (self.loom(uid, t - j, 5) for j in range(0, 31, 5)) if x == x]
        q.append(max(looms) if looms else NAN)
        return q

    def comp_q(self, uid, t, F):
        if self.box(uid, t) is None:
            return [NAN, NAN]
        e = F["ego"]
        lo = self.loom(uid, t, 10)
        vx, _ = self.img_vel(uid, t, 10)
        shift = -e["ego_flow_yaw"] if e["ego_flow_yaw"] == e["ego_flow_yaw"] else e["ego_tl_vx"]
        return [lo - e["ego_scene_loom"], vx - shift if shift == shift else NAN]

    def scene_q(self, t, F, exclude=None):
        out = []
        for g in GROUPS:
            uids = [u for u in F["uids"] if self.group[u] == g and u != exclude]
            geo = F["geo"]
            corr = [u for u in uids if abs(geo[u][2] - 0.5) < CORRIDOR]
            nr = max(corr, key=lambda u: geo[u][1]) if corr else None
            looms = [x for x in (self.loom(u, t, 5) for u in uids) if x == x]
            toward = []
            for u in uids:
                b10 = self.box(u, t - 10)
                if b10 is not None:
                    toward.append((abs(self._geo(b10)[2] - 0.5) - abs(geo[u][2] - 0.5)) / geo[u][0])
            out += [len(uids), len(corr), geo[nr][1] if nr else NAN, self.loom(nr, t, 5) if nr else NAN,
                    self.vel(nr, t, 10)[0] if nr else NAN, max(looms) if looms else NAN,
                    max(toward) if toward else NAN]
        return out

    def pair_q(self, uid, t, F):
        b = self.box(uid, t)
        if b is None:
            return [NAN] * len(PAIR_Q)
        w, h, cx, y2 = self._geo(b)
        out = []
        for g in GROUPS:
            others = [u for u in F["uids"] if self.group[u] == g and u != uid]
            if not others:
                out += [NAN] * 5
                continue
            dist = {u: math.hypot(F["geo"][u][2] - cx, F["geo"][u][3] - y2) / w for u in others}
            u = min(others, key=dist.get)
            bo = self.box(u, t)
            _wo, ho, _cxo, yo = F["geo"][u]
            ix = max(0.0, min(b[2], bo[2]) - max(b[0], bo[0]))
            iy = max(0.0, min(b[3], bo[3]) - max(b[1], bo[1]))
            inter = ix * iy
            iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (bo[2] - bo[0]) * (bo[3] - bo[1]) - inter + 1e-9)
            b_s, b_o = self.box(uid, t - 10), self.box(u, t - 10)
            if b_s is not None and b_o is not None:
                ws, _hs, cxs, ys = self._geo(b_s)
                _w, _h, cxo0, yo0 = self._geo(b_o)
                closing = math.hypot(cxo0 - cxs, yo0 - ys) / ws - dist[u]
            else:
                closing = NAN
            out += [dist[u], (yo - y2) / h, ho / h, iou, closing]
        return out

    def lead_of(self, uid, t, F):
        """a's own lead vehicle at t (None if none): along its image motion if it moves, else in depth."""
        if uid not in F["geo"]:
            return None
        w, h, cx, y2 = F["geo"][uid]
        cands = [u for u in F["uids"] if u != uid and KIND[self.group[u]] == "vehicle"]
        if not cands:
            return None
        vx, vy = self.img_vel(uid, t, 10)
        if vx == vx and math.hypot(vx, vy) / w > 0.3:
            n = math.hypot(vx, vy)
            ux, uy = vx / n, vy / n
            best = None
            for u in cands:
                rx, ry = (F["geo"][u][2] - cx) / w, (F["geo"][u][3] - y2) / w
                proj, perp = rx * ux + ry * uy, abs(rx * uy - ry * ux)
                if proj > 0 and perp < 1.0 and (best is None or proj < best[0]):
                    best = (proj, u)
            return best[1] if best else None
        approaching = F["loom"].get(uid, NAN) - F["ego"]["ego_scene_loom"] > 0.05
        best = None
        for u in cands:
            wo, _ho, cxo, yo = F["geo"][u]
            if abs(cxo - cx) >= 0.75 * max(w, wo) or (yo > y2) != approaching:
                continue
            if best is None or abs(yo - y2) < best[0]:
                best = (abs(yo - y2), u)
        return best[1] if best else None

    def _ego_lead(self, F):
        corr = [u for u in F["uids"] if KIND[self.group[u]] == "vehicle" and abs(F["geo"][u][2] - 0.5) < CORRIDOR]
        return max(corr, key=lambda u: F["geo"][u][1]) if corr else None

    def lead_q(self, uid, t, F):
        lead = self.lead_of(uid, t, F) if uid is not None else self._ego_lead(F)
        if lead is None:
            return [NAN] * len(LEAD_Q)
        queue, cur, seen = 1, lead, {uid, lead}
        for _ in range(4):
            nxt = self.lead_of(cur, t, F)
            if nxt is None or nxt in seen:
                break
            seen.add(nxt)
            queue, cur = queue + 1, nxt
        wo, ho, cxo, yo = F["geo"][lead]
        lo = F["loom"][lead]
        if uid is None:                                  # the ego: image distance from the bottom, absolute size
            return [1 - yo, ho, lo - F["ego"]["ego_scene_loom"], lo, float(queue)]
        w, h, cx, y2 = F["geo"][uid]
        dist = math.hypot(cxo - cx, yo - y2) / w
        b_s, b_o = self.box(uid, t - 10), self.box(lead, t - 10)
        closing = NAN
        if b_s is not None and b_o is not None:
            ws, _hs, cxs, ys = self._geo(b_s)
            _w, _h, cxo0, yo0 = self._geo(b_o)
            closing = math.hypot(cxo0 - cxs, yo0 - ys) / ws - dist
        return [dist, ho / h, lo - F["loom"][uid], closing, float(queue)]

    def gestalt_q(self, uid, t, F):
        sl = F["ego"]["ego_scene_loom"]
        out = [NAN] * 8
        if uid in F["geo"]:
            w = F["geo"][uid][0]
            mates = [u for u in F["members"][F["comp"][uid]] if u != uid]
            near = F["near"][uid]
            label = self.tubes[uid][0]
            out = [float(len(mates) + 1),
                   _nanmean([F["loom"][u] for u in mates]),
                   _nanmean([F["ivx"][u] for u in mates]) / w if mates else NAN,
                   F["loom"][uid] - _nanmean([F["loom"][u] for u in near]) if near else NAN,
                   (F["ivx"][uid] - _nanmean([F["ivx"][u] for u in near])) / w if near else NAN,
                   float(sum(self.tubes[u][0] == label for u in near)),
                   _nanmean([float(self._motion(u, t, sl) > MOVING) if self._motion(u, t, sl) == self._motion(u, t, sl)
                             else NAN for u in near]) if near else NAN]
            peers = mates or near
            started = []
            for u in peers:
                m1, m0 = self._motion(u, t, sl), self._motion(u, t - 10, sl)
                if m1 == m1 and m0 == m0:
                    started.append(float(m1 - m0 > STARTED))
            out.append(_nanmean(started) if started else NAN)
        lead = self._ego_lead(F)
        if lead is not None:
            grp = F["members"][F["comp"][lead]]
            out += [float(len(grp)), _nanmean([F["loom"][u] for u in grp]) - sl]
        else:
            out += [NAN, NAN]
        moving = [F["ivx"][u] for u in F["uids"] if KIND[self.group[u]] == "vehicle" and F["ivx"][u] == F["ivx"][u]
                  and abs(F["ivx"][u]) > 0.02]
        right = sum(v > 0 for v in moving)
        out.append(max(right, len(moving) - right) / len(moving) if moving else NAN)
        out.append(float(sum(len(m) >= 2 for m in F["members"].values())))
        return out

    def quantities(self, uid, t):
        """All quantities of agent uid (None: the ego) at frame t."""
        F = self.frame(t)
        uid = uid if uid in self.tubes else None
        ego = [F["ego"][k] for k in EGO_Q]
        return (self.self_q(uid, t) + self.comp_q(uid, t, F) + ego + self.scene_q(t, F, uid)
                + self.pair_q(uid, t, F) + self.lead_q(uid, t, F) + self.gestalt_q(uid, t, F))

    def row_type(self, uid):
        if uid not in self.tubes:
            return "ego"
        g = self.group[uid]
        return "ped" if g == "ped" else "veh" if g in ("veh", "cyc") else "other"


# ---------------------------------------------------------------- selection (pure, numpy)
def candidates(x, qs=np.linspace(0.05, 0.95, 19)):
    ok = ~np.isnan(x)
    return np.unique(np.quantile(x[ok], qs)) if ok.sum() >= 20 else np.zeros(0)


def holds(x, cut, side):
    return ~np.isnan(x) & ((x < cut) if side == "<" else (x > cut))


def mask_of(Q, parts):
    m = np.ones(len(Q), bool)
    for qi, side, cut in parts:
        m &= holds(Q[:, qi], cut, side)
    return m


def text_of(parts):
    return " AND ".join(f"{QUANTITIES[qi]} {side} {cut:.3g}" for qi, side, cut in parts)


def recall_coverage(m, y, w):
    pos, neg = y == 1, y == 0
    rec = float((w[pos] * m[pos]).sum() / max(w[pos].sum(), 1e-9))
    cov = float((w[neg] * m[neg]).sum() / max(w[neg].sum(), 1e-9))
    return rec, cov


def select(Q, y, w, min_recall, max_coverage, keep, pool=30):
    """Kept predicates [{"parts", "recall", "coverage", "lift"}] by lift: singles and ANDs of two from a pool of
    high-recall single cuts (per quantity the cut with recall >= (1 + min_recall) / 2, so that an AND of two can
    keep min_recall, and the lowest coverage); near copies (Jaccard >= 0.9) dropped. Also the best few by recall at
    the coverage cap (diagnosis)."""
    found, base = [], []
    part_recall = (1 + min_recall) / 2
    for qi in range(Q.shape[1]):
        best_pool = None
        for c in candidates(Q[:, qi]):
            for side in ("<", ">"):
                m = holds(Q[:, qi], c, side)
                rec, cov = recall_coverage(m, y, w)
                if rec <= 0:
                    continue
                p = {"parts": [(qi, side, float(c))], "recall": rec, "coverage": cov, "lift": rec / max(cov, 1e-3)}
                if cov <= max_coverage:
                    found.append(p)
                if rec >= part_recall and (best_pool is None or cov < best_pool["coverage"]):
                    best_pool = p
        if best_pool:
            base.append(best_pool)
    base = sorted(base, key=lambda p: -p["lift"])[:pool]
    masks = [mask_of(Q, p["parts"]) for p in base]
    for a in range(len(base)):
        for b in range(a + 1, len(base)):
            m = masks[a] & masks[b]
            rec, cov = recall_coverage(m, y, w)
            if rec > 0 and cov <= max_coverage:
                found.append({"parts": base[a]["parts"] + base[b]["parts"], "recall": rec, "coverage": cov,
                              "lift": rec / max(cov, 1e-3)})
    near = sorted(found, key=lambda p: -p["recall"])[:3]
    ok = sorted([p for p in found if p["recall"] >= min_recall], key=lambda p: -p["lift"])
    kept, km = [], []
    for p in ok:
        m = mask_of(Q, p["parts"])
        if any((m & k).sum() / max((m | k).sum(), 1) >= 0.9 for k in km):
            continue
        kept.append(p)
        km.append(m)
        if len(kept) >= keep:
            break
    return kept, near


def f1_stats(m, c):
    tp = float((m & c).sum())
    prec, rec = tp / max(m.sum(), 1), tp / max(c.sum(), 1)
    return (2 * prec * rec / max(prec + rec, 1e-9)), prec, rec


def trivial_f1(c):
    p = float(c.mean()) if len(c) else 0.0
    return 2 * p / (1 + p) if p > 0 else 0.0


def fit_concept(Qv, cv, Qt, ct, top=20):
    """The box approximation of one hidden concept (bool per row): the best single predicate and the best AND / OR
    of two (by F1 on val), checked on test against the trivial F1; and a depth-3 tree on every quantity."""
    singles = []
    for qi in range(Qv.shape[1]):
        for c in candidates(Qv[:, qi]):
            for side in ("<", ">"):
                m = holds(Qv[:, qi], c, side)
                singles.append((f1_stats(m, cv)[0], qi, side, float(c)))
    singles.sort(key=lambda x: -x[0])
    singles = singles[:top]
    if not singles:
        return None
    mask = lambda Q, p: holds(Q[:, p[1]], p[3], p[2])
    best = (singles[0][0], [singles[0]], "single")
    for a in range(len(singles)):
        for b in range(a + 1, len(singles)):
            if singles[a][1] == singles[b][1]:
                continue
            ma, mb = mask(Qv, singles[a]), mask(Qv, singles[b])
            for op, m in (("and", ma & mb), ("or", ma | mb)):
                f = f1_stats(m, cv)[0]
                if f > best[0]:
                    best = (f, [singles[a], singles[b]], op)
    _f, parts, op = best
    mt = mask(Qt, parts[0])
    if len(parts) == 2:
        mt = (mt & mask(Qt, parts[1])) if op == "and" else (mt | mask(Qt, parts[1]))
    text = f" {op.upper()} ".join(f"{QUANTITIES[p[1]]} {p[2]} {p[3]:.3g}" for p in parts)
    f, pr, rc = f1_stats(mt, ct)
    tree = None
    try:
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, class_weight="balanced")
        clf.fit(np.nan_to_num(Qv, nan=-1e3), cv)
        tree = f1_stats(clf.predict(np.nan_to_num(Qt, nan=-1e3)).astype(bool), ct)[0]
    except ImportError:
        pass
    triv = trivial_f1(ct)
    return {"box_predicate": text, "parts": [{"quantity": QUANTITIES[p[1]], "side": p[2], "cut": p[3]} for p in parts],
            "op": op, "val_f1": best[0], "test_f1": f, "test_precision": pr, "test_recall": rc, "tree_f1": tree,
            "trivial_f1": triv, "gain": f - triv, "tree_gain": (tree - triv) if tree is not None else None,
            "prevalence": float(ct.mean())}


# ---------------------------------------------------------------- main (server)
def main():
    global QUANTITIES
    from pathlib import Path
    from src.exp_roadpp import box_depth, box_oracle
    from src.exp_roadpp import config, ego_flow, rtpt_utils, rule_lab, step05, utils_data, utils_pipe, world_preds
    from src.exp_roadpp.baselines import atom_former
    from src.exp_roadpp.pred_invent import oof_ap
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--bi_heads", type=str, default="", help="heads (default: every learned head with hits)")
    parser.add_argument("--bi_min_hits", type=int, default=100, help="val hit rows a head needs")
    parser.add_argument("--bi_videos", type=int, default=600, help="val and test videos at most, each")
    parser.add_argument("--bi_hits", type=int, default=4000, help="hit rows per head and split at most (random)")
    parser.add_argument("--bi_negs", type=int, default=12000, help="non-hit rows per head and split at most")
    parser.add_argument("--bi_neg_chunk", type=int, default=8, help="non-hit rows sampled per head and frame chunk")
    parser.add_argument("--bi_recall", type=float, default=0.7)
    parser.add_argument("--bi_coverage", type=float, default=0.3)
    parser.add_argument("--bi_keep", type=int, default=10)
    parser.add_argument("--bi_folds", type=int, default=4)
    parser.add_argument("--bi_concepts", type=str, default="True",
                        help="SUMO: fit box predicates to the hidden world concepts (world_preds) as a teacher")
    parser.add_argument("--bi_oracle", type=str, default="",
                        help="SUMO: oracle perception families added to the grammar (box_oracle: depth, lane, stop, all)")
    parser.add_argument("--bi_depth", type=str, default="",
                        help="depth sources added to the grammar (box_depth: geo, size (observable), oracle (truth))")
    parser.add_argument("--bi_ped_concepts", type=str, default="False",
                        help="SUMO: also teach the ego's pedestrian concepts (box_depth.PED_CONCEPTS)")
    args = utils_pipe.parse_args(parser)
    oracle = box_oracle.parse(args.bi_oracle)
    depth = box_depth.parse(args.bi_depth)
    QUANTITIES = QUANTITIES + box_oracle.names(oracle) + box_depth.names(depth)
    ped_c = args.bi_ped_concepts == "True"
    otag = (("_o" + "-".join(oracle)) if oracle else "") + (("_z" + "-".join(depth)) if depth else "") \
        + ("_pc" if ped_c else "")
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    if args.bi_heads:
        cand = [names.index(h) for h in args.bi_heads.split(",") if h in names]
    else:
        cand = [h for h in torch.nonzero(training_data["target_heads"]).flatten().tolist()
                if not names[h].startswith("TL:")]
    hidx = torch.tensor(cand, device=device)
    H = len(cand)
    S, w_slots = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w_slots * S))
    possible = step05.class_possible(training_data, vocab, device)
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    splits = {"val": list(training_data["val_videos"])[:args.bi_videos], "test": test_ids[:args.bi_videos]}
    atoms = utils_data.load_json(cfg["val_atom_file"])
    atoms.update(utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed", "test_atoms_compressed")))
    box_files = {"val": cfg["val_box_file"], "test": cfg.get("test_box_file") or
                 str(cfg["val_box_file"]).replace("val_boxes", "test_boxes")}
    world_dir = Path(cfg.get("world_dir") or Path(args.dataset_path) / "meta" / "world")
    concepts = args.bi_concepts == "True" and world_dir.exists()
    if (oracle or "oracle" in depth or ped_c) and not world_dir.exists():
        raise FileNotFoundError(f"--bi_oracle / --bi_depth oracle / --bi_ped_concepts: no world states at {world_dir}")
    flow_dir = Path(cfg.get("ego_flow_cache_dir") or args.output_dir.parent / "ego_flow_cache" / ego_flow.VERSION)
    K = len(world_preds.NAMES)
    CNAMES = list(world_preds.NAMES) + (list(box_depth.PED_CONCEPTS) if ped_c else [])
    gen = torch.Generator(device="cpu").manual_seed(0)
    rng = np.random.default_rng(0)
    data = {}
    flow_videos = 0
    rtpt = rtpt_utils.start(f"box-{args.exp}", 2 * sum(len(v) for v in splits.values()))
    for split, vids in splits.items():
        boxes = torch.load(box_files[split], map_location="cpu")
        rec = {i: defaultdict(list) for i in range(H)}
        n_neg = np.zeros(H)
        need = defaultdict(list)
        with torch.no_grad():
            for vi, video_id in enumerate(tqdm(vids, desc=f"Rows ({split})")):
                rtpt_utils.step(rtpt, f"rows{split[0]}")
                can = possible(video_id)
                for frames in training_data["frames"][video_id].split(128):
                    rows = step05._video_rows(former, training_data, video_id, frames, device)
                    if len(rows["inputs"]) == 0:
                        continue
                    keep = (rows["at_risk"][:, hidx] & can[rows["rows"][:, 1]][:, hidx]
                            & rows["known"][:, w_slots - 1][:, hidx])
                    if not keep.any():
                        continue
                    y = keep & (rows["first"][:, hidx] < w_slots * S)
                    pF = former.window_probs(former.forward_rows(rows))[:, k_win][:, hidx]
                    tn = rows["rows"].cpu()
                    for i in torch.nonzero(keep.any(dim=0)).flatten().tolist():
                        hit = torch.nonzero(y[:, i]).flatten().cpu()
                        negs = torch.nonzero(keep[:, i] & ~y[:, i]).flatten().cpu()
                        n_neg[i] += len(negs)
                        negs = negs[torch.randperm(len(negs), generator=gen)[:args.bi_neg_chunk]]
                        for sel, lab in ((hit, 1), (negs, 0)):
                            if len(sel):
                                r = rec[i]
                                r["p"].append(pF[sel.to(device), i].float().cpu().numpy())
                                r["y"].append(np.full(len(sel), lab))
                                r["vid"].append(np.full(len(sel), vi))
                                r["t"].append(tn[sel, 0].numpy()); r["n"].append(tn[sel, 1].numpy())
        # sample, then the box quantities video by video
        for i in range(H):
            if not rec[i]["y"]:
                continue
            d = {k: np.concatenate(v) for k, v in rec[i].items()}
            pos, neg = np.nonzero(d["y"] == 1)[0], np.nonzero(d["y"] == 0)[0]
            if split == "val" and len(pos) < args.bi_min_hits:
                continue
            n_hit = len(pos)
            pos = rng.choice(pos, min(len(pos), args.bi_hits), replace=False)
            neg = rng.choice(neg, min(len(neg), args.bi_negs), replace=False)
            sel = np.r_[pos, neg]
            w = np.r_[np.full(len(pos), n_hit / max(len(pos), 1)), np.full(len(neg), n_neg[i] / max(len(neg), 1))]
            data[(split, i)] = {**{k: v[sel] for k, v in d.items()}, "w": w,
                                "Q": np.full((len(sel), len(QUANTITIES)), np.nan),
                                "C": np.zeros((len(sel), len(CNAMES)), bool), "type": np.full(len(sel), "other", dtype=object)}
            for r in range(len(sel)):
                need[int(data[(split, i)]["vid"][r])].append((i, r))
        for _k in range(len(vids) - len(need)):          # videos without rows: their quantity pass is done
            rtpt_utils.step(rtpt, f"boxq{split[0]}")
        for vi, todo in tqdm(sorted(need.items()), desc=f"Box quantities ({split})"):
            rtpt_utils.step(rtpt, f"boxq{split[0]}")
            video_id = vids[vi]
            flow = None
            fc = ego_flow.load_cache(str(flow_dir), video_id) if flow_dir.exists() else None
            if fc is not None and len(fc["frames"]):
                ser = ego_flow.denoised_series({int(f): tuple(r) for f, r in zip(fc["frames"], fc["raw"])})
                flow = {s: (ser[s][0], ser[s][2]) for s in ("yaw", "speed")}
                flow_videos += 1
            vb = VideoBoxes(boxes.get(video_id, {}), flow)
            wframes = (box_oracle.load_world(world_dir, video_id)
                       if oracle or "oracle" in depth or (ped_c and concepts) else None)
            vo = box_oracle.VideoOracle(wframes, vb, video_id, oracle) if oracle else None
            vd = box_depth.VideoDepth(vb, depth, wframes, video_id) if depth else None
            pc = None
            if ped_c and concepts:
                T_pc = 1 + max(int(data[(split, i)]["t"][r]) for i, r in todo)
                pc = box_depth.ped_concepts(wframes, T_pc).numpy()
            ids = step05.video_agent_ids(atoms[video_id]) if video_id in atoms else {}
            uid_of = {n: uid for uid, n in ids.items()}
            wa = None
            if concepts and ids:
                T = 1 + max(int(data[(split, i)]["t"][r]) for i, r in todo)
                N = 1 + max(max(ids.values()), max(int(data[(split, i)]["n"][r]) for i, r in todo))
                wa = world_preds.world_atoms(world_dir, video_id, ids, T, N).numpy()
            for i, r in todo:
                d = data[(split, i)]
                t, n = int(d["t"][r]), int(d["n"][r])
                uid = uid_of.get(n)
                d["Q"][r] = (vb.quantities(uid, t) + (vo.quantities(uid, t) if vo else [])
                             + (vd.quantities(uid, t) if vd else []))
                d["type"][r] = vb.row_type(uid)
                if wa is not None:
                    d["C"][r][:K] = wa[t, n, :K] | wa[t, n, K:]      # the agent's or (ego) the ego's concepts
                    if pc is not None and uid is None:
                        d["C"][r][K:] = pc[t]
        del boxes
    print(f"[Box invent] ego flow cache: {flow_videos} videos ({flow_dir})")

    # selection on val, check on test
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    out, md_heads, use = {}, [], defaultdict(list)
    spec = []
    for i in range(H):
        if ("val", i) not in data or ("test", i) not in data:
            continue
        v, te = data[("val", i)], data[("test", i)]
        if te["y"].sum() < 20:
            continue
        kept, near = select(v["Q"], v["y"], v["w"], args.bi_recall, args.bi_coverage, args.bi_keep)
        logit = np.log(np.clip(te["p"], 1e-6, 1 - 1e-6) / np.clip(1 - te["p"], 1e-6, 1))
        uv = np.unique(te["vid"])
        fold_of = {u: k % args.bi_folds for k, u in enumerate(rng.permutation(uv))}
        fid = np.array([fold_of[u] for u in te["vid"]])
        folds = [(np.nonzero(fid != f)[0], np.nonzero(fid == f)[0]) for f in range(args.bi_folds)]
        base = oof_ap(logit[:, None], te["y"], te["w"], folds)
        rows, cols = [], []
        name = names[cand[i]]
        for p in kept:
            m = mask_of(te["Q"], p["parts"]).astype(float)
            cols.append(m)
            r_t, c_t = recall_coverage(m > 0, te["y"], te["w"])
            gain = oof_ap(np.c_[logit, m], te["y"], te["w"], folds) - base
            rows.append({"predicate": text_of(p["parts"]), "parts": [list(x) for x in p["parts"]],
                         "val_recall": p["recall"], "val_coverage": p["coverage"], "lift": p["lift"],
                         "test_recall": r_t, "test_coverage": c_t, "ap_gain": gain})
            for qi, _s, _c in p["parts"]:
                use[QUANTITIES[qi]].append(name)
            spec.append({"head": name, "parts": [{"quantity": QUANTITIES[qi], "side": s, "cut": c}
                                                 for qi, s, c in p["parts"]]})
        all_gain = oof_ap(np.c_[logit, np.stack(cols, 1)], te["y"], te["w"], folds) - base if cols else 0.0
        out[name] = {"kept": rows, "near": [{"predicate": text_of(n["parts"]), "val_recall": n["recall"],
                                             "val_coverage": n["coverage"]} for n in near],
                     "base_ap": base, "all_gain": all_gain, "test_hits": int(te["y"].sum())}
        md_heads += ["", f"### {name}", "",
                     f"AtomFormer logit alone: out-of-fold AP {f3(base)}; + all kept predicates: {all_gain:+.3f}", ""]
        if rows:
            md_heads += ["| predicate | val recall | val coverage | lift | test recall | test coverage | AP gain |",
                         "|---|---|---|---|---|---|---|"]
            md_heads += [f"| {r['predicate']} | {r['val_recall']:.2f} | {r['val_coverage']:.2f} | {r['lift']:.1f} | "
                         f"{r['test_recall']:.2f} | {r['test_coverage']:.2f} | {r['ap_gain']:+.3f} |" for r in rows]
        else:
            md_heads.append("No predicate reaches the recall / coverage bar; best by recall at the coverage cap: "
                            + "; ".join(f"{n['predicate']} ({n['val_recall']:.2f} / {n['val_coverage']:.2f})"
                                        for n in out[name]["near"]))
        print(f"[Box invent] {name}: {len(rows)} predicates; AP gain of all {all_gain:+.3f} (base {f3(base)})")

    # the concept teacher (SUMO): per row type, box predicates that approximate each hidden world concept
    md_c, conc_out = [], {}
    if concepts:
        pooled = {}
        for split in ("val", "test"):
            seen, rows_by = set(), defaultdict(lambda: ([], []))
            for (sp, i), d in data.items():
                if sp != split:
                    continue
                for r in range(len(d["y"])):
                    key = (int(d["vid"][r]), int(d["t"][r]), int(d["n"][r]))
                    if key in seen:
                        continue
                    seen.add(key)
                    rows_by[d["type"][r]][0].append(d["Q"][r])
                    rows_by[d["type"][r]][1].append(d["C"][r])
            pooled[split] = {tp: (np.array(q), np.array(c)) for tp, (q, c) in rows_by.items()}
        md_c = ["", "## Concept teacher: box predicates for the hidden SUMO concepts", "",
                "Per row type (ego rows: the ego's concepts; vehicle / pedestrian rows: the agent's). Best single box "
                "predicate or AND / OR of two by F1 on val; test F1 vs the trivial F1 (always true); tree = a depth-3 "
                "tree on every box quantity (how much of the concept the boxes hold). Sorted by the gain over trivial.", ""]
        for tp in ("ego", "veh", "ped"):
            if tp not in pooled["val"] or tp not in pooled["test"]:
                continue
            (Qv, Cv), (Qt, Ct) = pooled["val"][tp], pooled["test"][tp]
            if len(Qv) < 200 or len(Qt) < 200:
                continue
            res_tp = {}
            for k, cname in enumerate(CNAMES):
                prev = Cv[:, k].mean()
                if not 0.01 <= prev <= 0.99 or Ct[:, k].sum() < 20:
                    continue
                res = fit_concept(Qv, Cv[:, k], Qt, Ct[:, k])
                if res:
                    res_tp[cname] = res
                    spec.append({"concept": cname, "row_type": tp, **{k2: res[k2] for k2 in ("parts", "op", "test_f1",
                                                                                           "gain")}})
            conc_out[tp] = res_tp
            md_c += [f"### {tp} rows (val {len(Qv)}, test {len(Qt)})", "",
                     "| concept | prevalence | box predicate | test F1 | trivial F1 | gain | precision | recall | "
                     "tree F1 (gain) |", "|---|---|---|---|---|---|---|---|---|"]
            md_c += [f"| {c} | {r['prevalence']:.2f} | {r['box_predicate']} | {f3(r['test_f1'])} | "
                     f"{f3(r['trivial_f1'])} | {r['gain']:+.3f} | {f3(r['test_precision'])} | {f3(r['test_recall'])} | "
                     f"{f3(r['tree_f1'])} ({r['tree_gain']:+.3f}) |" if r["tree_gain"] is not None else
                     f"| {c} | {r['prevalence']:.2f} | {r['box_predicate']} | {f3(r['test_f1'])} | "
                     f"{f3(r['trivial_f1'])} | {r['gain']:+.3f} | {f3(r['test_precision'])} | {f3(r['test_recall'])} | - |"
                     for c, r in sorted(res_tp.items(), key=lambda x: -x[1]["gain"])]
            md_c.append("")
    md = [f"# Predicate invention from boxes {VERSION}{otag} (run {args.run_id}; select on val, check on test)", "",
          f"Oracle perception families (box_oracle, SUMO truth): {', '.join(oracle) or 'none'}; depth sources "
          f"(box_depth): {', '.join(depth) or 'none'}; pedestrian concepts: {ped_c}", "",
          f"Kept: recall on hit rows >= {args.bi_recall}, coverage of non-hit rows <= {args.bi_coverage}; singles and "
          f"ANDs of two, near copies dropped, <= {args.bi_keep} per head by lift. AP gain = out-of-fold AP of a "
          "logistic regression on the AtomFormer's logit plus the predicate(s) minus the logit alone (test rows). "
          f"Ego flow cache found for {flow_videos} videos.", "",
          f"{sum(1 for o in out.values() if o['kept'])} / {len(out)} heads with predicates; mean AP gain of all kept: "
          f"{np.mean([o['all_gain'] for o in out.values()]) if out else 0:+.3f}", "",
          "## Quantities used by several heads", "", "| quantity | heads |", "|---|---|"]
    md += [f"| {q} | {len(hs)}: {', '.join(sorted(set(hs)))} |"
           for q, hs in sorted(use.items(), key=lambda x: -len(set(x[1])))]
    md += md_c + ["", "## Per head"] + md_heads
    rep = config.sync_dir(args, "box_invent" + otag)
    utils_data.save_json({"args": {k: getattr(args, k) for k in ("bi_recall", "bi_coverage", "bi_keep")},
                          "version": VERSION, "oracle": oracle, "depth": depth, "quantities": QUANTITIES, "heads": out,
                          "concepts": conc_out},
                         rep / "box_invent.json")
    utils_data.save_json({"version": VERSION, "oracle": oracle, "depth": depth, "quantities": QUANTITIES,
                          "predicates": spec},
                         rep / "predicates.json")
    (rep / "box_invent.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12 + len(use)] + md_c))
    print(f"[Box invent] {rep}/box_invent.md / .json / predicates.json")


if __name__ == "__main__":
    main()
