"""Predicate invention from observable raw material (2026-12-03, the user: the world predicates are privileged SUMO
state, partly the labels' own definitions; invent from what a real dataset has too: boxes, their size, motion and
position, the classes, and their relations; train on SUMO, assume it transfers to ROAD++).

Raw material: the box file of step_dataset (per tube: ROAD++ class, frames, normalized x1 y1 x2 y2), the same format
for SUMO and ROAD++. The ego has no box (it is the camera). Quantities favour scale-free / image-relative forms (rates,
ratios, offsets in the agent's own widths) so a camera change moves them less.

Grammar (`QUANTITIES`), per at-risk row (agent a at frame t; 10 fps):
  self   (a's box)  position: cx, bottom, |offset from the image centre| in own widths; aspect; looming
         ln(area_t / area_{t-k}) / s and lateral / vertical speed in own widths / s for k = 0.5, 1, 2 s; looming
         acceleration; aspect change (turning); moving toward the centre line; track age; max looming of the last 3 s
  scene  (ego view, per class group veh / ped / cyc, a itself left out) count; count in the ego corridor
         (|cx - 0.5| < 0.15); the nearest (tallest) corridor agent's height, looming and lateral speed; max looming;
         max speed toward the centre line
  pair   (a's view, per group; needs a's box) the nearest other agent: distance in a's widths, vertical offset in
         a's heights (< 0: farther away), size ratio, IoU, closing speed
A predicate = "q < c" or "q > c" (c at the 5..95 % quantiles of the head's val rows); false where q is undefined.

Selection per head on the val videos (the user: keep predicates with high recall, then see whether they help):
  recall    share of the hit rows (onset within the clause window) where it holds   >= --bi_recall
  coverage  share of the non-hit rows (weighted) where it holds                       <= --bi_coverage
  Per quantity the cut with the best lift (recall / coverage); near copies (Jaccard >= 0.9 on the val rows) dropped;
  at most --bi_keep per head by lift. Heads with none: the best few by recall at the coverage cap (diagnosis).
Check on the test videos: recall, coverage, and the out-of-fold AP of a logistic regression on the AtomFormer's logit
plus the predicate (gain over the logit alone), and plus all kept predicates of the head.

    ./run_roadpp_docker.sh --gpu 3 --box_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor
Writes <output_dir>/sync/<time>_box_invent/box_invent.md / .json / predicates.json (the spec for step 2: new atoms).
"""
import math
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import config, rule_lab, step05, utils_data, utils_pipe
from src.exp_roadpp import world_preds
from src.exp_roadpp.baselines import atom_former

FPS = 10
GROUPS = {"veh": ("Car", "Bus", "MedVeh", "LarVeh", "EmVeh"), "ped": ("Ped",), "cyc": ("Cyc", "Mobike")}
CORRIDOR = 0.15
KS = (5, 10, 20)

SELF_Q = (["self_cx", "self_bottom", "self_abs_off", "self_aspect"]
          + [f"self_loom_{k}" for k in KS] + [f"self_vx_{k}" for k in KS] + [f"self_vy_{k}" for k in KS]
          + ["self_loom_acc", "self_daspect_10", "self_toward_center", "self_age", "self_max_loom_30"])
SCENE_Q = [f"{g}_{q}" for g in GROUPS for q in ("count", "corr_count", "corr_h", "corr_loom", "corr_vx",
                                                 "max_loom", "max_toward")]
PAIR_Q = [f"near_{g}_{q}" for g in GROUPS for q in ("dist", "dy", "size", "iou", "closing")]
QUANTITIES = SELF_Q + SCENE_Q + PAIR_Q
NAN = float("nan")


# ---------------------------------------------------------------- box quantities (pure, numpy)
class VideoBoxes:
    """The boxes of one video: {uid: {"label", "frames" (K,), "boxes" (K, 4)}} -> quantities per (agent, frame)."""

    def __init__(self, tubes):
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
        self._scene = {}

    def box(self, uid, t):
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

    def vel(self, uid, t, k):
        """(lateral speed in own widths / s, vertical speed of the bottom in own heights / s)."""
        b0, b1 = self.box(uid, t - k), self.box(uid, t)
        if b0 is None or b1 is None:
            return NAN, NAN
        _w0, _h0, cx0, y0 = self._geo(b0)
        w1, h1, cx1, y1 = self._geo(b1)
        return (cx1 - cx0) / (k / FPS) / w1, (y1 - y0) / (k / FPS) / h1

    def self_q(self, uid, t):
        b = self.box(uid, t) if uid in self.tubes else None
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
        looms = [self.loom(uid, t - j, 5) for j in range(0, 31, 5)]
        looms = [x for x in looms if x == x]
        q.append(max(looms) if looms else NAN)
        return q

    def scene_q(self, t, exclude=None):
        key = (t, exclude)
        if key in self._scene:
            return self._scene[key]
        out = []
        for g in GROUPS:
            uids = [u for u in self.at.get(t, []) if self.group[u] == g and u != exclude]
            geo = {u: self._geo(self.box(u, t)) for u in uids}
            corr = [u for u in uids if abs(geo[u][2] - 0.5) < CORRIDOR]
            near = max(corr, key=lambda u: geo[u][1]) if corr else None
            looms = [x for x in (self.loom(u, t, 5) for u in uids) if x == x]
            toward = []
            for u in uids:
                b10 = self.box(u, t - 10)
                if b10 is not None:
                    w, _h, cx, _ = geo[u]
                    toward.append((abs(self._geo(b10)[2] - 0.5) - abs(cx - 0.5)) / w)
            out += [len(uids), len(corr), geo[near][1] if near else NAN, self.loom(near, t, 5) if near else NAN,
                    self.vel(near, t, 10)[0] if near else NAN, max(looms) if looms else NAN,
                    max(toward) if toward else NAN]
        if len(self._scene) > 4096:
            self._scene.clear()
        self._scene[key] = out
        return out

    def pair_q(self, uid, t):
        b = self.box(uid, t) if uid in self.tubes else None
        if b is None:
            return [NAN] * len(PAIR_Q)
        w, h, cx, y2 = self._geo(b)
        out = []
        for g in GROUPS:
            others = [u for u in self.at.get(t, []) if self.group[u] == g and u != uid]
            if not others:
                out += [NAN] * 5
                continue
            dist = {u: math.hypot(self._geo(self.box(u, t))[2] - cx, self._geo(self.box(u, t))[3] - y2) / w
                    for u in others}
            u = min(others, key=dist.get)
            bo = self.box(u, t)
            _wo, ho, _cxo, yo = self._geo(bo)
            ix = max(0.0, min(b[2], bo[2]) - max(b[0], bo[0]))
            iy = max(0.0, min(b[3], bo[3]) - max(b[1], bo[1]))
            inter = ix * iy
            iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (bo[2] - bo[0]) * (bo[3] - bo[1]) - inter + 1e-9)
            b_s, b_o = self.box(uid, t - 10), self.box(u, t - 10)
            if b_s is not None and b_o is not None:
                ws, _hs, cxs, ys = self._geo(b_s)
                _w, _h, cxo0, yo0 = self._geo(b_o)
                closing = (math.hypot(cxo0 - cxs, yo0 - ys) / ws - dist[u]) / 1.0
            else:
                closing = NAN
            out += [dist[u], (yo - y2) / h, ho / h, iou, closing]
        return out

    def quantities(self, uid, t):
        """All quantities of agent uid (None: the ego) at frame t."""
        return self.self_q(uid, t) + self.scene_q(t, uid) + self.pair_q(uid, t)


# ---------------------------------------------------------------- selection (pure, numpy)
def candidates(x, qs=np.linspace(0.05, 0.95, 19)):
    ok = ~np.isnan(x)
    return np.unique(np.quantile(x[ok], qs)) if ok.sum() >= 20 else np.zeros(0)


def holds(x, cut, side):
    return ~np.isnan(x) & ((x < cut) if side == "<" else (x > cut))


def recall_coverage(m, y, w):
    pos, neg = y == 1, y == 0
    rec = float((w[pos] * m[pos]).sum() / max(w[pos].sum(), 1e-9))
    cov = float((w[neg] * m[neg]).sum() / max(w[neg].sum(), 1e-9))
    return rec, cov


def select(Q, y, w, min_recall, max_coverage, keep):
    """Kept predicates [(qi, side, cut, recall, coverage, lift)] by lift, one cut per quantity, near copies dropped;
    and the best few by recall at the coverage cap (diagnosis)."""
    per_q, near = [], []
    for qi in range(Q.shape[1]):
        best, best_near = None, None
        for c in candidates(Q[:, qi]):
            for side in ("<", ">"):
                m = holds(Q[:, qi], c, side)
                rec, cov = recall_coverage(m, y, w)
                if cov > max_coverage or rec <= 0:
                    continue
                lift = rec / max(cov, 1e-3)
                if best_near is None or rec > best_near[3]:
                    best_near = (qi, side, float(c), rec, cov, lift)
                if rec >= min_recall and (best is None or lift > best[5]):
                    best = (qi, side, float(c), rec, cov, lift)
        if best:
            per_q.append(best)
        if best_near:
            near.append(best_near)
    per_q.sort(key=lambda p: -p[5])
    kept, masks = [], []
    for p in per_q:
        m = holds(Q[:, p[0]], p[2], p[1])
        if any((m & k).sum() / max((m | k).sum(), 1) >= 0.9 for k in masks):
            continue
        kept.append(p)
        masks.append(m)
        if len(kept) >= keep:
            break
    near.sort(key=lambda p: -p[3])
    return kept, near[:3]


def f1_stats(m, c):
    tp = float((m & c).sum())
    prec, rec = tp / max(m.sum(), 1), tp / max(c.sum(), 1)
    return (2 * prec * rec / max(prec + rec, 1e-9)), prec, rec


def fit_concept(Qv, cv, Qt, ct, top=20):
    """The box approximation of one hidden concept (bool per row): the best single predicate and the best AND / OR
    of two (by F1 on val), checked on test; and a depth-3 tree on every quantity (how much the boxes can recover)."""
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
    return {"box_predicate": text, "parts": [{"quantity": QUANTITIES[p[1]], "side": p[2], "cut": p[3]} for p in parts],
            "op": op, "val_f1": best[0], "test_f1": f, "test_precision": pr, "test_recall": rc, "tree_f1": tree,
            "prevalence": float(ct.mean())}


# ---------------------------------------------------------------- main (server)
def main():
    from src.exp_roadpp.former_errors import ap
    from src.exp_roadpp.pred_invent import oof_ap
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--bi_heads", type=str, default="", help="heads (default: every learned head with hits)")
    parser.add_argument("--bi_min_hits", type=int, default=200, help="val hit rows a head needs")
    parser.add_argument("--bi_videos", type=int, default=600, help="val and test videos at most, each")
    parser.add_argument("--bi_hits", type=int, default=4000, help="hit rows per head and split at most (random)")
    parser.add_argument("--bi_negs", type=int, default=12000, help="non-hit rows per head and split at most")
    parser.add_argument("--bi_neg_chunk", type=int, default=8, help="non-hit rows sampled per head and frame chunk")
    parser.add_argument("--bi_recall", type=float, default=0.9)
    parser.add_argument("--bi_coverage", type=float, default=0.3)
    parser.add_argument("--bi_keep", type=int, default=10)
    parser.add_argument("--bi_folds", type=int, default=4)
    parser.add_argument("--bi_concepts", type=str, default="True",
                        help="SUMO: fit box predicates to the hidden world concepts (world_preds) as a teacher")
    args = utils_pipe.parse_args(parser)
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
    from pathlib import Path
    world_dir = Path(cfg.get("world_dir") or Path(args.dataset_path) / "meta" / "world")
    concepts = args.bi_concepts == "True" and world_dir.exists()
    K = len(world_preds.NAMES)
    gen = torch.Generator(device="cpu").manual_seed(0)
    rng = np.random.default_rng(0)
    data = {}
    for split, vids in splits.items():
        boxes = torch.load(box_files[split], map_location="cpu")
        rec = {i: defaultdict(list) for i in range(H)}
        n_neg = np.zeros(H)
        need = defaultdict(list)
        with torch.no_grad():
            for vi, video_id in enumerate(tqdm(vids, desc=f"Rows ({split})")):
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
                                "C": np.zeros((len(sel), K), bool)}
            for r in range(len(sel)):
                need[int(data[(split, i)]["vid"][r])].append((i, r))
        for vi, todo in tqdm(sorted(need.items()), desc=f"Box quantities ({split})"):
            video_id = vids[vi]
            vb = VideoBoxes(boxes.get(video_id, {}))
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
                d["Q"][r] = vb.quantities(uid_of.get(n), t)
                if wa is not None:
                    d["C"][r] = wa[t, n, :K] | wa[t, n, K:]          # the agent's or (ego) the ego's concepts
        del boxes

    # selection on val, check on test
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
        vids_te = te["vid"]
        uv = np.unique(vids_te)
        fold_of = {u: k % args.bi_folds for k, u in enumerate(rng.permutation(uv))}
        fid = np.array([fold_of[u] for u in vids_te])
        folds = [(np.nonzero(fid != f)[0], np.nonzero(fid == f)[0]) for f in range(args.bi_folds)]
        base = oof_ap(logit[:, None], te["y"], te["w"], folds)
        rows = []
        cols = []
        for qi, side, cut, r_v, c_v, lift in kept:
            m = holds(te["Q"][:, qi], cut, side).astype(float)
            cols.append(m)
            r_t, c_t = recall_coverage(m > 0, te["y"], te["w"])
            gain = oof_ap(np.c_[logit, m], te["y"], te["w"], folds) - base
            rows.append({"predicate": f"{QUANTITIES[qi]} {side} {cut:.3g}", "quantity": QUANTITIES[qi], "side": side,
                         "cut": cut, "val_recall": r_v, "val_coverage": c_v, "lift": lift, "test_recall": r_t,
                         "test_coverage": c_t, "ap_gain": gain})
            use[QUANTITIES[qi]].append(names[cand[i]])
            spec.append({"head": names[cand[i]], "quantity": QUANTITIES[qi], "side": side, "cut": cut})
        all_gain = oof_ap(np.c_[logit, np.stack(cols, 1)], te["y"], te["w"], folds) - base if cols else 0.0
        name = names[cand[i]]
        out[name] = {"kept": rows, "near": [{"predicate": f"{QUANTITIES[q]} {s} {c:.3g}", "val_recall": r,
                                             "val_coverage": cv} for q, s, c, r, cv, _l in near],
                     "base_ap": base, "all_gain": all_gain, "test_hits": int(te["y"].sum())}
        f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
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
    # the concept teacher (SUMO): box predicates that approximate each hidden world concept, on the pooled rows
    md_c, conc_out = [], {}
    if concepts:
        pooled = {}
        for split in ("val", "test"):
            seen, Qs, Cs, ego = set(), [], [], []
            for (sp, i), d in data.items():
                if sp != split:
                    continue
                for r in range(len(d["y"])):
                    key = (int(d["vid"][r]), int(d["t"][r]), int(d["n"][r]))
                    if key in seen:
                        continue
                    seen.add(key)
                    Qs.append(d["Q"][r]); Cs.append(d["C"][r]); ego.append(names[cand[i]].startswith("av:"))
            pooled[split] = (np.array(Qs), np.array(Cs), np.array(ego))
        (Qv, Cv, _ev), (Qt, Ct, _et) = pooled["val"], pooled["test"]
        for k, cname in enumerate(world_preds.NAMES):
            prev = Cv[:, k].mean() if len(Cv) else 0
            if not 0.01 <= prev <= 0.99 or Ct[:, k].sum() < 20:
                continue
            res = fit_concept(Qv, Cv[:, k], Qt, Ct[:, k])
            if res:
                conc_out[cname] = res
                spec.append({"concept": cname, **{k2: res[k2] for k2 in ("parts", "op", "test_f1")}})
        f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
        md_c = ["", "## Concept teacher: box predicates for the hidden SUMO concepts", "",
                f"Rows pooled over the heads (unique agent-frames: val {len(Qv)}, test {len(Qt)}). Best single box "
                "predicate or AND / OR of two by F1 on val; test F1 / precision / recall; tree = a depth-3 tree on every "
                "box quantity (how much of the concept the boxes hold).", "",
                "| concept | prevalence | box predicate | test F1 | precision | recall | tree F1 |", "|---|---|---|---|---|---|---|"]
        md_c += [f"| {c} | {r['prevalence']:.2f} | {r['box_predicate']} | {f3(r['test_f1'])} | {f3(r['test_precision'])} | "
                 f"{f3(r['test_recall'])} | {f3(r['tree_f1'])} |"
                 for c, r in sorted(conc_out.items(), key=lambda x: -x[1]["test_f1"])]
    md = [f"# Predicate invention from boxes (run {args.run_id}; select on val, check on test)", "",
          f"Kept: recall on hit rows >= {args.bi_recall}, coverage of non-hit rows <= {args.bi_coverage}; one cut per "
          f"quantity, near copies dropped, <= {args.bi_keep} per head by lift. AP gain = out-of-fold AP of a logistic "
          "regression on the AtomFormer's logit plus the predicate(s) minus the logit alone (test rows).", "",
          f"{sum(1 for o in out.values() if o['kept'])} / {len(out)} heads with predicates; mean AP gain of all kept: "
          f"{np.mean([o['all_gain'] for o in out.values()]) if out else 0:+.3f}", "",
          "## Quantities used by several heads", "", "| quantity | heads |", "|---|---|"]
    md += [f"| {q} | {len(hs)}: {', '.join(hs)} |" for q, hs in sorted(use.items(), key=lambda x: -len(x[1]))]
    md += md_c + ["", "## Per head"] + md_heads
    rep = config.sync_dir(args, "box_invent")
    utils_data.save_json({"args": {k: getattr(args, k) for k in ("bi_recall", "bi_coverage", "bi_keep")},
                          "quantities": QUANTITIES, "heads": out, "concepts": conc_out}, rep / "box_invent.json")
    utils_data.save_json({"version": "b1", "quantities": QUANTITIES, "predicates": spec}, rep / "predicates.json")
    (rep / "box_invent.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12 + len(use)] + md_c))
    print(f"[Box invent] {rep}/box_invent.md / .json / predicates.json")


if __name__ == "__main__":
    main()
