"""Geometric 3D predicates from the 2D boxes and the label atoms, no training (2026-12-01, the user: predicates on a
real dataset without ground truth; method 1, ground-plane geometry). The same code on SUMO and roadpp: the SUMO camera
is the roadpp (Waymo front) camera (`synth/sumo/observe.py`: 1920 x 1280, 50 deg horizontal field of view, 2 m above
the road), only the horizon (the camera's pitch) is fitted per video.

  calibration   per video, from the Car boxes not cut by the image border: bottom y2 = horizon + r * height
                (a car on the ground: y2 - horizon = F_Y * CAM_H / Z, height = F_Y * H_car / Z, so r = CAM_H / H_car);
                least squares, refit without the outliers; the default horizon 0.5 with too few boxes
  position      ground contact: Z (m ahead of the camera) = F_Y * CAM_H / (y2 - horizon), X (m to the left) =
                (0.5 - box centre x) * Z / F_X; unknown when the bottom is at or above the horizon
  direction     of travel in the camera frame, from the labels (the same on both datasets, `synth/sumo/labels.py`):
                away (MovAway, VehLane, OutgoLane, ...), toward (MovTow, IncomLane, ...), right (XingFmLft: crossing
                from the left), left (XingFmRht); motion labels before location labels; else unknown
  predicates    of a vehicle with a position and a direction (else unknown), over the other vehicles of the frame
                with a position and the same or no direction, in its lane (lateral offset < LANE_W / 2 + DEPTH_TOL * Z)
                and in front of it along its direction:
                  geo_ahead:yes      such a vehicle (any distance)
                  geo_lead20:yes     the nearest one within LEAD_M (20 m gap + a car length)
                  geo_lead_stop:yes  the nearest one holds the Stop label
                  geo_dist:<bin>     Z of the vehicle itself in DIST_EDGES bins (distance from the ego camera)

Validation (dgx; reads the atom files):
    ./run_roadpp_docker.sh --gpu 3 --geo3d -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
    ./run_roadpp_docker.sh --gpu 3 --geo3d -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab
SUMO: each predicate against the simulator (the arm_former labels `general_labels`, the camera depth); roadpp: the
calibration and the predicate rates only. Writes <output_dir>/sync/<date-time>_geo3d/geo3d.md / .json.
"""
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import config, step05, utils_data, utils_pipe
from src.exp_roadpp.synth.sumo import observe

F_Y = observe.FX / observe.H_IMG          # focal length / image height (normalised image units)
F_X = observe.FX / observe.W_IMG          # focal length / image width
CAM_H = observe.CAM_HEIGHT                # m
LANE_W = 3.2                              # m
DEPTH_TOL = 0.03                          # extra lateral tolerance per m of depth (the depth error grows with Z)
LEAD_M = 25.0                             # m between the two ground contacts: a 20 m gap and a car length
MAX_Z = 120.0                             # m, farther: unknown
DIST_EDGES = (10.0, 25.0, 50.0)
DIST_CLASSES = ("<10m", "10-25m", "25-50m", ">50m")
EDGE = 0.005                              # a box side this close to the border is cut
DIRS = {"away": ("MovAway", "VehLane", "OutgoLane", "OutgoBusLane", "OutgoCycLane"),
        "toward": ("MovTow", "IncomLane", "IncomBusLane", "IncomCycLane"),
        "right": ("XingFmLft",), "left": ("XingFmRht",)}
MOTION = {"MovAway", "MovTow", "XingFmLft", "XingFmRht"}      # before the location labels
NON_VEHICLE = {"Ped", "TL", "OthTL", None}
DIR_CODE = {"away": 1, "toward": 2, "right": 3, "left": 4}
LITS = {"geo_ahead": ("no", "yes"), "geo_lead20": ("no", "yes"), "geo_lead_stop": ("no", "yes"),
        "geo_dist": DIST_CLASSES}


def label_index(unique_atoms):
    """{label: [atom indices]} of the label atoms (any agent class)."""
    out = {}
    for i, a in enumerate(unique_atoms):
        out.setdefault(a[5], []).append(i)
    return out


def calibrate(vb, has, classes):
    """(horizon, r, boxes used) of one video (module doc); (0.5, nan, n) with fewer than 20 boxes."""
    cars = torch.tensor([c == "Car" for c in classes], dtype=torch.bool)
    b = vb[has & cars[None, :]]
    if len(b):
        ok = (b[:, 0] > EDGE) & (b[:, 2] < 1 - EDGE) & (b[:, 1] > EDGE) & (b[:, 3] < 1 - EDGE) & \
            (b[:, 3] - b[:, 1] > 0.01)
        b = b[ok]
    if len(b) < 20:
        return 0.5, float("nan"), len(b)
    h, y2 = (b[:, 3] - b[:, 1]).double(), b[:, 3].double()
    A = torch.stack([torch.ones_like(h), h], 1)
    keep = torch.ones(len(h), dtype=torch.bool)
    for _ in range(2):                                     # fit, then refit without residuals > 3 MAD
        sol = torch.linalg.lstsq(A[keep], y2[keep, None]).solution.flatten()
        res = (y2 - A @ sol).abs()
        mad = res[keep].median().clamp(min=1e-4)
        keep = res <= 3 * 1.4826 * mad
    yh = float(sol[0].clamp(0.3, 0.7))
    return yh, float(sol[1]), int(keep.sum())


def positions(vb, horizon):
    """(Z, X) (T, N) m ahead / to the left of the camera; NaN unknown."""
    d = vb[..., 3] - horizon
    Z = F_Y * CAM_H / d
    Z = torch.where((d > 1e-3) & (Z <= MAX_Z), Z, torch.tensor(float("nan")))
    X = (0.5 - (vb[..., 0] + vb[..., 2]) / 2) * Z / F_X
    return Z, X


def directions(X, lab):
    """(T, N) long direction codes (DIR_CODE, 0 unknown) from the label atoms X (T, N, A) (lab: `label_index`)."""
    code = torch.zeros(X.shape[:2], dtype=torch.long)
    for motion_first in (False, True):                     # the motion labels written last: they win
        for name, labels in DIRS.items():
            idx = [i for l in labels if (l in MOTION) == motion_first for i in lab.get(l, [])]
            if idx:
                code = torch.where(X[:, :, idx].any(dim=2), torch.tensor(DIR_CODE[name]), code)
    return code


def frame_predicates(Z, X, code, stop, vehicle):
    """{literal head: (n,) long class index, -1 unknown} of the n agents of one frame (Z, X, code, stop: (n,))."""
    n = len(Z)
    known = vehicle & ~torch.isnan(Z)
    out = {k: torch.full((n,), -1, dtype=torch.long) for k in LITS}
    out["geo_dist"] = torch.where(known, sum((Z >= e).long() for e in DIST_EDGES), torch.tensor(-1))
    # pairwise (A rows, B columns): along A's direction (lon > 0: B in front), across it (lat)
    dZ, dX = Z[None, :] - Z[:, None], X[None, :] - X[:, None]
    c = code[:, None].expand(n, n)
    lon = torch.where(c == 1, dZ, torch.where(c == 2, -dZ, torch.where(c == 3, -dX, dX)))
    lat = torch.where(c <= 2, dX, dZ)
    tol = LANE_W / 2 + DEPTH_TOL * Z[:, None]
    cand = known[:, None] & known[None, :] & ~torch.eye(n, dtype=torch.bool) & (code[:, None] > 0) & \
        ((code[None, :] == code[:, None]) | (code[None, :] == 0)) & (lon > 0.5) & (lat.abs() < tol)
    lon = torch.where(cand, lon, torch.tensor(float("inf")))
    near, j = lon.min(dim=1)
    has_dir = known & (code > 0)
    ahead = cand.any(dim=1)
    out["geo_ahead"] = torch.where(has_dir, ahead.long(), torch.tensor(-1))
    out["geo_lead20"] = torch.where(has_dir, (ahead & (near <= LEAD_M)).long(), torch.tensor(-1))
    out["geo_lead_stop"] = torch.where(has_dir, (ahead & stop[j]).long(), torch.tensor(-1))
    return out


class GeoVideo:
    """The per-frame inputs of one video, for `rows` (the rows' agents and frames) and the validation."""

    def __init__(self, X, vb, has, classes, lab):
        self.horizon, self.r, self.n_calib = calibrate(vb, has, classes)
        self.Z, self.X = positions(vb, self.horizon)
        self.Z = torch.where(has, self.Z, torch.tensor(float("nan")))
        self.code = directions(X, lab)
        self.stop = X[:, :, lab["Stop"]].any(dim=2) if lab.get("Stop") else torch.zeros(X.shape[:2], dtype=torch.bool)
        self.vehicle = torch.tensor([c not in NON_VEHICLE for c in classes], dtype=torch.bool)

    def frame(self, t):
        return frame_predicates(self.Z[t], self.X[t], self.code[t], self.stop[t], self.vehicle)

    def rows(self, n, t):
        """{literal head: (rows,) long} of agent n[i] at frame t[i]."""
        out = {k: torch.full((len(n),), -1, dtype=torch.long) for k in LITS}
        for tt in torch.unique(t).tolist():
            sel = torch.nonzero(t == tt).flatten()
            fp = self.frame(tt)
            for k in LITS:
                out[k][sel] = fp[k][n[sel]]
        return out


def literal_column(vals, lit):
    """(rows,) bool of a geo literal ("geo_<k>:<class>", "!" known and another class) from `GeoVideo.rows`."""
    k, c = lit.lstrip("!").split(":", 1)
    v, ci = vals[k], LITS[k].index(c)
    return ((v >= 0) & (v != ci)) if lit.startswith("!") else (v == ci)


def truth_frame(world_t, ego_cam, sids, lanes):
    """Simulator truth of the agents sids of one frame: {literal head: (n,) long, -1 unknown} (ahead / lead20 /
    lead_stop as the arm_former labels `general_labels`, on incoming lanes only), and (n,) the camera depth (nearest
    footprint corner, m; NaN unknown)."""
    from src.exp_roadpp import arm_former
    out = {k: torch.full((len(sids),), -1, dtype=torch.long) for k in LITS}
    depth = torch.full((len(sids),), float("nan"))
    for i, sid in enumerate(sids):
        v = world_t["veh"].get(sid) if sid else None
        if v is None:
            continue
        corners = observe.footprint(v["x"], v["y"], v["angle"], v["length"], v["width"])
        depth[i] = min(ego_cam.to_cam(x, y)[0] for x, y in corners)
        lab = arm_former.general_labels(world_t, sid, lanes)
        for k, h in (("geo_ahead", "ahead"), ("geo_lead20", "lead20"), ("geo_lead_stop", "lead_stop")):
            if h in lab:
                out[k][i] = lab[h]
        if depth[i] == depth[i]:
            out["geo_dist"][i] = sum(int(depth[i] >= e) for e in DIST_EDGES)
    return out, depth


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--geo_videos", type=int, default=100, help="val videos (the first)")
    parser.add_argument("--geo_step", type=int, default=5, help="every this many frames")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    lab = label_index(unique_atoms)
    atoms = utils_data.load_json(cfg["val_atom_file"])
    boxes = torch.load(cfg["val_box_file"], map_location="cpu")
    dataset = Path(args.dataset_path)
    sim = (dataset / "meta" / "world").exists()
    if sim:
        from src.exp_roadpp import arm_former
        index_file = dataset / "meta" / "maps.json"
        index = json.loads(index_file.read_text()) if index_file.exists() else None
    calib, conf, rates, zerr = [], {k: torch.zeros(len(v), len(v), dtype=torch.long) for k, v in LITS.items()}, \
        {k: torch.zeros(len(v) + 1, dtype=torch.long) for k, v in LITS.items()}, []
    for vid in tqdm(sorted(atoms)[:args.geo_videos], desc="geo3d"):
        X = step05.build_video_tensor(atoms[vid], len(unique_atoms))
        vb, classes, has = step05._agent_boxes(boxes, vid, atoms[vid], X)
        g = GeoVideo(X, vb, has, classes, lab)
        calib.append({"vid": vid, "horizon": g.horizon, "r": g.r, "boxes": g.n_calib})
        if sim:
            world = arm_former.load_world(str(dataset), vid)
            lanes = arm_former.map_lanes(dataset, vid, index)
            ids = step05.video_agent_ids(atoms[vid])
            sid = {n: (u.split("-", 1)[1] if u and "-" in u else u) for u, n in ids.items()}
        for t in range(args.geo_step, X.shape[0], args.geo_step):
            ag = torch.nonzero(has[t] & g.vehicle).flatten()
            if not len(ag):
                continue
            fp = g.frame(t)
            for k in LITS:
                rates[k] += torch.bincount(fp[k][ag] + 1, minlength=len(LITS[k]) + 1)
            if sim:
                w = world[min(max(t - 1, 0), len(world) - 1)]
                if "ego" not in w["veh"]:
                    continue
                tr, depth = truth_frame(w, observe.Camera(w["veh"]["ego"]), [sid.get(int(a)) for a in ag], lanes)
                for k in LITS:
                    p, y = fp[k][ag], tr[k]
                    m = (p >= 0) & (y >= 0)
                    conf[k] += torch.bincount(y[m] * len(LITS[k]) + p[m],
                                              minlength=len(LITS[k]) ** 2).view(len(LITS[k]), len(LITS[k]))
                ok = ~torch.isnan(depth) & ~torch.isnan(g.Z[t, ag])
                zerr += [(float(d), float(z)) for d, z in zip(depth[ok], g.Z[t, ag][ok])]
    res = {"exp": args.exp, "sim": sim, "videos": len(calib), "calibration": calib,
           "rates": {k: {"unknown": int(v[0]), **{c: int(x) for c, x in zip(LITS[k], v[1:])}} for k, v in rates.items()}}
    hz = torch.tensor([c["horizon"] for c in calib if c["r"] == c["r"]])
    rr = torch.tensor([c["r"] for c in calib if c["r"] == c["r"]])
    md = [f"# Geometric 3D predicates ({args.exp}, {len(calib)} val videos)", "",
          f"Calibrated videos {len(hz)} / {len(calib)}; horizon median {hz.median():.3f} (IQR "
          f"{hz.quantile(.25):.3f} - {hz.quantile(.75):.3f}); r = CAM_H / H_car median {rr.median():.2f} (SUMO camera: "
          f"horizon 0.5, r ~ {CAM_H / 1.5:.2f} for 1.5 m cars)." if len(hz) else "No video calibrated.", "",
          "## Predicate rates (vehicles with a box, every frame step)", "",
          "| literal | unknown | classes |", "|---|---|---|"]
    for k, v in res["rates"].items():
        md.append(f"| {k} | {v['unknown']} | " + ", ".join(f"{c} {v[c]}" for c in LITS[k]) + " |")
    if sim:
        res["confusion"] = {k: c.tolist() for k, c in conf.items()}
        md += ["", "## Against the simulator (rows where both are known; rows: truth, shares)", ""]
        for k, c in conf.items():
            rec = c.diag().float() / c.sum(1).clamp(min=1)
            pres = c.sum(1) > 0
            md += [f"{k}: n {int(c.sum())}, accuracy {float(c.diag().sum()) / max(int(c.sum()), 1):.3f}, balanced "
                   f"accuracy {float(rec[pres].mean()) if pres.any() else 0:.3f}", "",
                   "| truth \\ geo | " + " | ".join(LITS[k]) + " |", "|---|" + "---|" * len(LITS[k])]
            for name, row in zip(LITS[k], c):
                md.append(f"| {name} | " + " | ".join(f"{float(x) / max(int(row.sum()), 1):.2f}" for x in row) + " |")
            md.append("")
        if zerr:
            d, z = torch.tensor(zerr).T
            md += ["Depth (geo Z vs the simulator's nearest footprint corner), median |error| / depth per true band:", "",
                   "| band | n | median rel. error | median error (m) |", "|---|---|---|---|"]
            band = sum((d >= e).long() for e in DIST_EDGES)
            for b, name in enumerate(DIST_CLASSES):
                m = band == b
                if m.any():
                    md.append(f"| {name} | {int(m.sum())} | {float(((z[m] - d[m]).abs() / d[m]).median()):.3f} | "
                              f"{float((z[m] - d[m]).median()):+.2f} |")
            res["depth_pairs"] = len(zerr)
    out = config.sync_dir(args, "geo3d")
    (out / "geo3d.json").write_text(json.dumps(res, indent=1))
    (out / "geo3d.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[geo3d] wrote {out / 'geo3d.md'}")


if __name__ == "__main__":
    main()
