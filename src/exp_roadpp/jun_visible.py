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
        tl = [i for i, c in enumerate(classes) if c == "TL"]
        T = X.shape[0]
        tl_h = ((vb[:, tl, 3] - vb[:, tl, 1]).nan_to_num(nan=-1.0).max(dim=1).values if tl
                else torch.full((T,), -1.0))
        now = X.any(dim=1)                                                   # (T, A)
        cum = torch.cat([torch.zeros((1, num_atoms)), now.float().cumsum(0)])
        for t in range(1, T, step):
            w = world[min(t - 1, len(world) - 1)]
            if "ego" not in w["veh"]:
                continue
            recent = (cum[t + 1] - cum[max(t - RECENT, 0)]) > 0
            h = float(tl_h[t])
            tlf = [h < 0, h >= 0, 0 <= h < TL_BINS[0], TL_BINS[0] <= h < TL_BINS[1], h >= TL_BINS[1]]
            feats.append(torch.cat([now[t], recent, torch.tensor(tlf)]))
            px.append(visible_px(w["veh"]["ego"], pts))
            has_tl.append(h >= 0)
            meta.append((vid, t))
    return torch.stack(feats), torch.tensor(px), torch.tensor(has_tl), meta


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
    for var, cols in variants.items():
        # inputs that never hold on train say nothing
        cols = [c for c in cols if tr["F"][:, c].any()]
        res["variants"][var] = {"logistic": logistic(tr["F"], tr["y"], evals, cols, device),
                                "rules": rules_table(tr["F"], tr["y"], va["F"], va["y"], fnames, cols,
                                                     args.jv_min_rows, device)}
        print(f"[JunVisible] {var}: AP {res['variants'][var]['logistic']}")
    out = args.output_dir / "rule_lab"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jun_visible.json").write_text(json.dumps(res, indent=1))
    (out / "jun_visible.md").write_text(to_md(res))
    print(f"[JunVisible] wrote {out / 'jun_visible.md'}")


if __name__ == "__main__":
    main()
