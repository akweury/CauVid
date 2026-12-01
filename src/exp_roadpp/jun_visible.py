"""Can the current atoms tell that a junction is in view (2026-11-28, the user)? A separate test, before Car:Jun:
if they can, "junction in view" becomes a new (predicted, not GT) atom type. No GT atom says it: the agents' "Jun"
is an agent's own location (the agent is in a junction), the ego has action labels only.

Target, per frame (SUMO, the simulator's truth): some part of a junction's road surface is in the ego camera's
image. The junctions are the nodes of the map's net with >= 3 neighbouring nodes (not dead ends); each node polygon
is sampled on a SAMPLE_M grid and the samples projected with the camera of `synth/sumo/observe.py` (pinhole, 50 deg
horizontal FOV, MAX_RANGE m, height CAM_HEIGHT; ground points nearer than ~6.4 m are below the image). The visible
area in pixels is the sum of the in-image samples' pixel areas (SAMPLE_M^2 * FX^2 * CAM_HEIGHT / depth^3); the frame
is positive if it is >= --jv_min_px. Occlusion by vehicles is ignored (the road surface under a queue counts).

Inputs (no pixels, no map), per frame t, the same atoms the rule models see:
  now:<atom>  some agent (or the ego) holds the label atom at t (the agents' "Jun" included: a car in a junction);
  2s:<atom>   some agent held it in t - 20 .. t;
  tl:*        the largest traffic light box at t (none / height bins, as `hand_rules`).
Variant "no_jun": without the agents' Jun atoms (does the rest tell it?).
Per variant: the length-1 and length-2 rules (conjunctions of inputs) by train precision with >= --jv_min_rows train
positives, checked on val (at most 5 rows each); a logistic regression on all inputs (train fit, val / test AP);
APs split by a traffic light in view or not. Frames every --jv_step frames.
The no_jun model is saved (rule_lab/jun_visible_model.pt) for the literal jun:pred of `hand_rules` (2026-11-28, the
user: without a traffic light, Car:Jun only where a junction is seen); `JunVisibility` gives both literals per frame.

    ./run_roadpp_docker.sh --gpu 3 --jun_visible -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
Writes <output_dir>/rule_lab/jun_visible.md / .json.
"""
import gzip
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import config, step05, utils_data, utils_pipe
from src.exp_roadpp.brake_factors import average_precision
from src.exp_roadpp.synth.sumo import observe
from src.exp_roadpp.synth.sumo import render as sumo_render

SAMPLE_M = 0.5            # m, grid of the junction polygon samples
RECENT = 20               # frames of the "2s:" inputs
TL_BINS = (0.028, 0.054)  # traffic light height bins (`hand_rules`: < 0.028 poor, 0.039 - 0.054 best)
MD_ROWS = 5
MODEL_FILE = "jun_visible_model.pt"   # in <output_dir>/rule_lab: the no_jun logistic model (hand_rules jun:pred)


def _inside(px, py, poly):
    """(K,) bool: the points inside the polygon (even-odd rule)."""
    out = torch.zeros(px.shape, dtype=torch.bool)
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if y1 == y2:
            continue
        cross = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1)
        out ^= cross
    return out


def junction_samples(net_file):
    """(K, 2) world points on the junctions' surfaces (nodes with >= 3 neighbouring nodes) and the number of
    junctions."""
    net = sumo_render._read_net(net_file)
    pts, num = [], 0
    for node in net.getNodes():
        if node.getType() == "dead_end":
            continue
        nb = {e.getFromNode().getID() for e in node.getIncoming()} | {e.getToNode().getID() for e in node.getOutgoing()}
        nb.discard(node.getID())
        shape = node.getShape()
        if len(nb) < 3 or len(shape) < 3:
            continue
        xs, ys = [p[0] for p in shape], [p[1] for p in shape]
        gx = torch.arange(min(xs), max(xs) + SAMPLE_M, SAMPLE_M)
        gy = torch.arange(min(ys), max(ys) + SAMPLE_M, SAMPLE_M)
        px, py = torch.meshgrid(gx, gy, indexing="ij")
        px, py = px.flatten(), py.flatten()
        keep = _inside(px, py, shape)
        if keep.any():
            pts.append(torch.stack([px[keep], py[keep]], dim=1))
            num += 1
    return (torch.cat(pts) if pts else torch.zeros((0, 2))), num


def visible_px(ego, pts):
    """Pixels of the junction surface samples pts (K, 2) in the image of the ego camera."""
    if not len(pts):
        return 0.0
    cam = observe.Camera(ego)
    dx, dy = pts[:, 0] - cam.x, pts[:, 1] - cam.y
    f = dx * cam.fx + dy * cam.fy
    left = dx * cam.lx + dy * cam.ly
    near = observe.FX * observe.CAM_HEIGHT / (observe.H_IMG / 2)         # below the image bottom if nearer
    ok = (f > max(near, observe.MIN_DEPTH)) & (torch.hypot(f, left) <= observe.MAX_RANGE)
    ok &= left.abs() <= f * math.tan(math.radians(observe.HFOV_DEG / 2))
    if not ok.any():
        return 0.0
    return float((SAMPLE_M ** 2 * observe.FX ** 2 * observe.CAM_HEIGHT / f[ok] ** 3).sum())


def split_frames(split, atom_file, box_file, dataset, num_atoms, names, max_videos, step, nets):
    """Inputs (frames, D) bool, the visible junction pixels (frames,), the traffic light flag (frames,) and the
    frame meta [(video, t)] of one split."""
    atoms = utils_data.load_json(atom_file)
    boxes = torch.load(box_file, map_location="cpu")
    vids = sorted(atoms)[:max_videos or None]
    feats, px, has_tl, meta = [], [], [], []
    for vid in tqdm(vids, desc=f"{split}: frames"):
        X = step05.build_video_tensor(atoms[vid], num_atoms)                 # (T, N, A)
        if X.shape[0] < 2:
            continue
        with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
            world = json.load(fh)
        net_file, _ = sumo_render.network_of(dataset, vid)
        if net_file not in nets:
            nets[net_file] = junction_samples(net_file)
        pts = nets[net_file][0]
        vb, classes, _has = step05._agent_boxes(boxes, vid, atoms[vid], X)
        tl_h = video_tl_h(vb, classes)
        F = video_features(X, tl_h)
        vpx = video_px(world, pts, X.shape[0])
        for t in range(1, X.shape[0], step):
            if torch.isnan(vpx[t]):
                continue
            feats.append(F[t])
            px.append(float(vpx[t]))
            has_tl.append(bool(tl_h[t] >= 0))
            meta.append((vid, t))
    return torch.stack(feats), torch.tensor(px), torch.tensor(has_tl), meta


def video_tl_h(vb, classes):
    """(T,) height of the largest "TL" box per frame (-1: none)."""
    tl = [i for i, c in enumerate(classes) if c == "TL"]
    if not tl:
        return torch.full((vb.shape[0],), -1.0)
    return (vb[:, tl, 3] - vb[:, tl, 1]).nan_to_num(nan=-1.0).max(dim=1).values


def video_features(X, tl_h):
    """(T, D) bool inputs of every frame of a video (`feature_names`): X (T, N, A) atoms, tl_h (T,)."""
    now = X.any(dim=1)                                                       # (T, A)
    cum = torch.cat([torch.zeros((1, X.shape[2])), now.float().cumsum(0)])
    T = X.shape[0]
    start = (torch.arange(T) - RECENT).clamp(min=0)
    recent = (cum[1:] - cum[start]) > 0                                      # frames t - RECENT .. t
    h = tl_h
    tlf = torch.stack([h < 0, h >= 0, (h >= 0) & (h < TL_BINS[0]), (h >= TL_BINS[0]) & (h < TL_BINS[1]),
                       h >= TL_BINS[1]], dim=1)
    return torch.cat([now, recent, tlf], dim=1)


def video_px(world, pts, T):
    """(T,) visible junction pixels of frame index t (world state t - 1); NaN without the ego."""
    out = torch.full((T,), float("nan"))
    for t in range(1, T):
        w = world[min(t - 1, len(world) - 1)]
        if "ego" in w["veh"]:
            out[t] = visible_px(w["veh"]["ego"], pts)
    return out


class JunVisibility:
    """Per-frame junction literals of a video for `hand_rules`: "seen" (the simulator: >= min_px of a junction in
    the image) and "pred" (the logistic model this script saved, `MODEL_FILE`: probability >= its threshold)."""

    def __init__(self, dataset, model_file=None, atom_idx=None):
        """atom_idx: `arm_former.atom_alignment` for a model trained on another dataset (sim2real), None: the same."""
        self.dataset = Path(dataset)
        self.atom_idx = atom_idx
        self.nets = {}
        self.model = torch.load(model_file, map_location="cpu") if model_file else None

    def frame_columns(self, vid, X, vb, classes, need_seen=True, need_pred=True):
        """(T, 2) bool [seen, pred] of every frame (False where unknown)."""
        T = X.shape[0]
        out = torch.zeros((T, 2), dtype=torch.bool)
        if need_seen:
            from src.exp_roadpp.arm_former import load_world        # cached, shared with the arm literals
            world = load_world(str(self.dataset), vid)
            net_file, _ = sumo_render.network_of(self.dataset, vid)
            if net_file not in self.nets:
                self.nets[net_file] = junction_samples(net_file)
            min_px = self.model["min_px"] if self.model else 500.0
            out[:, 0] = (video_px(world, self.nets[net_file][0], T) >= min_px)     # NaN compares False
        if need_pred:
            if self.model is None:
                raise FileNotFoundError("jun:pred needs the model of jun_visible.py (run --jun_visible first)")
            m = self.model
            if self.atom_idx is not None:
                from src.exp_roadpp.arm_former import align_atoms
                X = align_atoms(X, self.atom_idx)
            if "num_atoms" in m and X.shape[2] != m["num_atoms"]:
                raise ValueError(f"jun model expects {m['num_atoms']} label atoms, got {X.shape[2]}")
            F = video_features(X, video_tl_h(vb, classes))[:, m["cols"]].float()
            out[:, 1] = torch.sigmoid(F @ m["weight"] + m["bias"]) >= m["threshold"]
        return out


def feature_names(names):
    return ([f"now:{n}" for n in names] + [f"2s:{n}" for n in names] +
            ["tl:none", "tl:any", f"tl:h<{TL_BINS[0]}", f"tl:{TL_BINS[0]}<=h<{TL_BINS[1]}", f"tl:h>={TL_BINS[1]}"])


def rules_table(F, y, Fv, yv, fnames, cols, min_rows, device):
    """Length-1 and length-2 rules over the columns cols: [(text, train P, train R, val P, val R)], best train P
    first (>= min_rows train positives)."""
    A = F[:, cols].float().to(device)
    Av = Fv[:, cols].float().to(device)
    yy, yyv = y.float().to(device), yv.float().to(device)
    out = {}
    for length in (1, 2):
        if length == 1:
            n, tp = A.sum(0), A.T @ yy
            nv, tpv = Av.sum(0), Av.T @ yyv
            idx = [(i,) for i in range(len(cols))]
        else:
            n, tp = (A.T @ A).flatten(), (A.T @ (A * yy[:, None])).flatten()
            nv, tpv = (Av.T @ Av).flatten(), (Av.T @ (Av * yyv[:, None])).flatten()
            idx = None
        p = tp / n.clamp(min=1)
        ok = tp >= min_rows
        if length == 2:
            k = len(cols)
            i, j = torch.arange(k, device=device).repeat_interleave(k), torch.arange(k, device=device).repeat(k)
            ok &= i < j
        order = torch.argsort(torch.where(ok, p + 1e-9 * tp, torch.tensor(-1.0, device=device)), descending=True)
        rows = []
        for r in order[:200].tolist():
            if not ok[r]:
                break
            pair = idx[r] if length == 1 else (r // len(cols), r % len(cols))
            rows.append({"rule": " & ".join(fnames[cols[c]] for c in pair),
                         "train_P": round(float(p[r]), 3), "train_R": round(float(tp[r] / yy.sum().clamp(min=1)), 3),
                         "val_P": round(float(tpv[r] / nv[r].clamp(min=1)), 3),
                         "val_R": round(float(tpv[r] / yyv.sum().clamp(min=1)), 3)})
        out[f"length{length}"] = rows
    return out


def logistic(F, y, evals, cols, device, epochs=300, l2=1e-4):
    """Logistic regression on the columns cols (train F, y); {name: (AP, AP with a traffic light, AP without)}."""
    A, yy = F[:, cols].float().to(device), y.float().to(device)
    lin = torch.nn.Linear(len(cols), 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(A).squeeze(1), yy) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        opt.step()
    out = {}
    with torch.no_grad():
        for name, (Fe, ye, tle) in evals.items():
            s = lin(Fe[:, cols].float().to(device)).squeeze(1)
            tle = tle.to(device)
            ap = [average_precision(s, ye), average_precision(s[tle], ye[tle.cpu()]),
                  average_precision(s[~tle], ye[~tle.cpu()])]
            out[name] = [None if a is None else round(a, 3) for a in ap]
    return out, lin.cpu()


def pr_at(lin, F, y, tl, cols, thr):
    """{"all" / "no_tl": [P, R]} of the frames with probability >= thr."""
    with torch.no_grad():
        p = torch.sigmoid(lin(F[:, cols].float()).squeeze(1)) >= thr
    out = {}
    for key, m in (("all", torch.ones_like(tl)), ("no_tl", ~tl)):
        tp = float((p & y & m).sum())
        out[key] = [round(tp / max(float((p & m).sum()), 1), 3), round(tp / max(float((y & m).sum()), 1), 3)]
    return out


def to_md(res):
    lines = ["# Junction in view: predicted from the atoms", "",
             f"Target: >= {res['min_px']} px of a junction's surface in the image (SUMO, occlusion ignored). "
             f"Frames every {res['step']} frames.", "",
             "| split | frames | positive | positive with TL in view | positive without TL |", "|---|---|---|---|---|"]
    for sp, s in res["splits"].items():
        lines.append(f"| {sp} | {s['frames']} | {s['pos']:.3f} | {s['pos_tl']} | {s['pos_no_tl']} |")
    for var, v in res["variants"].items():
        lines += ["", f"## {var}", "", "Logistic regression AP (all / TL in view / no TL in view):", ""]
        lines += ["| split | AP | AP TL | AP no TL |", "|---|---|---|---|"]
        for sp, ap in v["logistic"].items():
            lines.append(f"| {sp} | {ap[0]} | {ap[1]} | {ap[2]} |")
        lines += ["", "P / R at the threshold (all, no TL in view):", "", "| split | P | R | P no TL | R no TL |",
                  "|---|---|---|---|---|"]
        for sp, pr in v.get("pr_at_threshold", {}).items():
            lines.append(f"| {sp} | {pr['all'][0]} | {pr['all'][1]} | {pr['no_tl'][0]} | {pr['no_tl'][1]} |")
        for key, rows in v["rules"].items():
            lines += ["", f"Rules {key} (best train P, >= {res['min_rows']} train positives):", "",
                      "| rule | train P | train R | val P | val R |", "|---|---|---|---|---|"]
            for r in rows[:MD_ROWS]:
                lines.append(f"| {r['rule']} | {r['train_P']} | {r['train_R']} | {r['val_P']} | {r['val_R']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--jv_min_px", type=float, default=500.0, help="junction pixels in the image: positive")
    parser.add_argument("--jv_step", type=int, default=5, help="every this many frames")
    parser.add_argument("--jv_train_videos", type=int, default=1000, help="train videos (the first; 0: all)")
    parser.add_argument("--jv_eval_videos", type=int, default=0, help="val / test videos (the first; 0: all)")
    parser.add_argument("--jv_threshold", type=float, default=0.5, help="jun:pred: probability at least")
    parser.add_argument("--jv_min_rows", type=int, default=50, help="rules: train positive frames at least")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    device = cfg["device"]
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    names = [step05._atom_name(sig) for sig in unique_atoms]
    A = len(names)
    atom_dir = args.output_dir / "step_dataset_output" / "atoms"
    nets = {}
    data = {}
    for sp, cap in (("train", args.jv_train_videos), ("val", args.jv_eval_videos), ("test", args.jv_eval_videos)):
        af, bf = atom_dir / f"{sp}_atoms_compressed.json", atom_dir / f"{sp}_boxes.pt"
        if not af.exists() or not bf.exists():
            print(f"[JunVisible] no {sp} split ({af})")
            continue
        F, px, tl, meta = split_frames(sp, af, bf, Path(args.dataset_path), A, names, cap, args.jv_step, nets)
        data[sp] = {"F": F, "y": px >= args.jv_min_px, "px": px, "tl": tl, "meta": meta}
    print("[JunVisible] nets: " + ", ".join(f"{p.name}: {n} junctions" for p, (_, n) in nets.items()))

    fnames = feature_names(names)
    res = {"min_px": args.jv_min_px, "step": args.jv_step, "min_rows": args.jv_min_rows, "splits": {}, "variants": {}}
    for sp, d in data.items():
        y, tl = d["y"].float(), d["tl"]
        res["splits"][sp] = {"frames": len(y), "pos": float(y.mean()),
                             "pos_tl": round(float(y[tl].mean()), 3) if tl.any() else None,
                             "pos_no_tl": round(float(y[~tl].mean()), 3) if (~tl).any() else None,
                             "px_quantiles": [round(float(q), 1) for q in
                                              torch.quantile(d["px"][:100000], torch.tensor([.1, .25, .5, .75, .9]))]}
    is_jun = [i for i, n in enumerate(fnames) if n.split(":", 1)[1].endswith(":Jun")]
    variants = {"all": list(range(len(fnames))), "no_jun": [i for i in range(len(fnames)) if i not in set(is_jun)]}
    tr, va = data["train"], data["val"]
    evals = {sp: (d["F"], d["y"], d["tl"]) for sp, d in data.items()}
    models = {}
    for var, cols in variants.items():
        # inputs that never hold on train say nothing
        cols = [c for c in cols if tr["F"][:, c].any()]
        aps, lin = logistic(tr["F"], tr["y"], evals, cols, device)
        res["variants"][var] = {"logistic": aps,
                                "pr_at_threshold": {sp: pr_at(lin, d["F"], d["y"], d["tl"], cols, args.jv_threshold)
                                                    for sp, d in data.items()},
                                "rules": rules_table(tr["F"], tr["y"], va["F"], va["y"], fnames, cols,
                                                     args.jv_min_rows, device)}
        print(f"[JunVisible] {var}: AP {aps}, P/R at {args.jv_threshold}: {res['variants'][var]['pr_at_threshold']}")
        if var == "no_jun":                                  # the model of hand_rules' jun:pred
            models[var] = {"cols": cols, "weight": lin.weight.detach()[0].clone(), "bias": float(lin.bias),
                           "threshold": args.jv_threshold, "min_px": args.jv_min_px, "num_atoms": A,
                           "fnames": [fnames[c] for c in cols]}
    out = args.output_dir / "rule_lab"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(models["no_jun"], out / MODEL_FILE)
    rep = config.sync_dir(args, "jun_visible")                   # the report (the model stays in rule_lab)
    (rep / "jun_visible.json").write_text(json.dumps(res, indent=1))
    (rep / "jun_visible.md").write_text(to_md(res))
    print(f"[JunVisible] wrote {rep / 'jun_visible.md'} (model: {out / MODEL_FILE})")


if __name__ == "__main__":
    main()
