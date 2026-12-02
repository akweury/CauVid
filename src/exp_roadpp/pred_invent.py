"""Predicate invention, step 1: which new predicates would each head need? (2026-12-02, the user: the AtomFormer's
errors on Car:Jun are mostly missing information (privileged world features: AP 0.48 -> 0.78, almost all from the
distance to the stop line), so the atoms need new predicates; different heads may need different ones, found without
hand work; step 2 then trains them on SUMO truth from boxes and transfers them to roadpp). SUMO only.

Candidates: one generic grammar of world quantities, the same for every head (`QUANTITIES`, the SUMO world state at
the row's frame t and before, of the row's agent; the ego for av: heads): its kinematics, its place on the map, the
vehicle ahead in its lane, the scene at the junction, its relation to the ego, its indicators, the ego's signal and
how long it has shown its state. This grammar is the one human prior; nothing is chosen per head.

Per head (the --pi_max_heads heads with the most hit rows on the eval videos, or --pi_heads), on its at-risk rows of
the eval videos (val, then test; every hit row up to --pi_hits, sampled non-hit rows, weighted):
  base       out-of-fold logistic regression on the AtomFormer's logit (its AP, recalibrated)
  single     base + one quantity (6 quantile bins + an n/a bin): the AP gain of each quantity
  greedy     up to --pi_greedy quantities added one by one while the gain is >= --pi_min_gain
  predicate  the selected quantity as a readable predicate "q < c" / "q > c": the cut by the information gain on
             the training folds, its out-of-fold AP gain (the predicate alone beside the logit), P(hit) in / out
  all        base + every quantity (the grammar's upper bound for this head)
  Folds: --pi_folds, grouped by video. Across heads: per quantity the heads that select it and the summed gain
  (a predicate many heads need comes first).

    ./run_roadpp_docker.sh --gpu 3 --pred_invent -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor
Writes <output_dir>/sync/<time>_pred_invent/pred_invent.md / .json.
"""
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import config, rule_lab, step05, utils_data, utils_pipe
from src.exp_roadpp.baselines import atom_former
from src.exp_roadpp.former_errors import ap

FPS = 10
QUANTITIES = [
    # the agent's kinematics
    "speed", "acc", "dspeed_1s", "dspeed_3s", "min_speed_3s", "stopped_5s", "yaw_rate_1s",
    # its place on the map: signed distance to the junction (+ before it on an incoming edge, 0 inside, - after)
    "to_junction", "in_junction", "lane_index", "ped_on_crossing", "ped_waiting",
    # the vehicle ahead in its lane
    "lead_gap", "lead_rel_speed", "lead_ttc", "lead_acc",
    # the scene at the junction
    "veh_in_junction", "nearest_veh_in_junction", "peds_crossing", "nearest_ped_crossing", "peds_waiting",
    # its relation to the ego
    "ego_dist", "ego_bearing", "ego_speed", "ego_to_junction",
    # its indicators
    "sig_left", "sig_right", "sig_hazard",
    # the ego's signal
    "tl_state", "tl_dist", "tl_age",
]
TL_CODE = {"r": 1, "R": 1, "y": 2, "Y": 2, "g": 3, "G": 3}


def to_junction(road, lane_len, lane_pos):
    """Signed distance to junction C: + on an incoming edge ("<X>2C"), 0 on its internal edges, - on an outgoing
    edge ("C2<X>", the distance since leaving it); nan elsewhere."""
    if road.startswith(":C"):
        return 0.0
    if road.endswith("2C"):
        return lane_len - lane_pos
    if road.startswith("C2"):
        return -lane_pos
    return float("nan")


class VideoWorld:
    """One video's recorded world states and per-frame scene quantities (computed once per video)."""

    def __init__(self, frames):
        self.frames = frames
        T = len(frames)
        self.scene = np.full((T, 5), np.nan)                 # veh_in_junction .. peds_waiting
        self.tl_age = np.full(T, np.nan)
        last_state, since = None, 0
        for t, fr in enumerate(frames):
            vin = [v for v in fr["veh"].values() if v["road"].startswith(":C")]
            cross = [p for p in fr["ped"].values() if p["road"].startswith(":") and "_c" in p["road"]]
            wait = [p for p in fr["ped"].values() if p["road"].startswith(":") and "_w" in p["road"] and p["speed"] < 0.1]
            self.scene[t, 0], self.scene[t, 2], self.scene[t, 4] = len(vin), len(cross), len(wait)
            tl = fr.get("tl")
            state = TL_CODE.get(tl["state"][0]) if tl and tl.get("state") else None
            if state != last_state:
                last_state, since = state, t
            self.tl_age[t] = (t - since) / FPS if state is not None else np.nan

    def quantities(self, t, aid):
        """(len(QUANTITIES),) of agent aid (SUMO vehicle / person id, "ego") at frame index t; nan = n/a."""
        q = dict.fromkeys(QUANTITIES, float("nan"))
        if not 0 <= t < len(self.frames):
            return [q[k] for k in QUANTITIES]
        fr = self.frames[t]
        v = fr["veh"].get(aid)
        p = fr["ped"].get(aid) if v is None else None
        a = v or p
        hist = lambda dt: (self.frames[t - dt]["veh"].get(aid) or self.frames[t - dt]["ped"].get(aid)) if t - dt >= 0 else None
        if a is not None:
            q["speed"] = a["speed"]
            for k, dt in (("dspeed_1s", FPS), ("dspeed_3s", 3 * FPS)):
                h = hist(dt)
                q[k] = a["speed"] - h["speed"] if h else float("nan")
            sp = [h["speed"] for h in (hist(d) for d in range(0, 3 * FPS + 1, 5)) if h]
            q["min_speed_3s"] = min(sp) if sp else float("nan")
            st = [h["speed"] < 0.5 for h in (hist(d) for d in range(0, 5 * FPS + 1, 5)) if h]
            q["stopped_5s"] = sum(st) / len(st) if st else float("nan")
            h = hist(FPS)
            if h:
                q["yaw_rate_1s"] = ((a["angle"] - h["angle"] + 180.0) % 360.0) - 180.0
        if v is not None:
            q["acc"] = v["acc"]
            q["to_junction"] = to_junction(v["road"], v["lane_len"], v["lane_pos"])
            q["in_junction"] = float(v["road"].startswith(":C"))
            q["lane_index"] = v.get("lane_index", float("nan"))
            sig = int(v.get("signals", 0))
            q["sig_left"], q["sig_right"], q["sig_hazard"] = float(bool(sig & 2)), float(bool(sig & 1)), float(bool(sig & 4))
            lead = [(o["lane_pos"] - v["lane_pos"], o) for k, o in fr["veh"].items()
                    if k != aid and o["lane"] == v["lane"] and o["lane_pos"] > v["lane_pos"]]
            if lead:
                gap, o = min(lead, key=lambda x: x[0])
                q["lead_gap"], q["lead_rel_speed"], q["lead_acc"] = gap, o["speed"] - v["speed"], o["acc"]
                closing = v["speed"] - o["speed"]
                q["lead_ttc"] = min(gap / closing, 30.0) if closing > 0.1 else 30.0
        if p is not None:
            q["ped_on_crossing"] = float(p["road"].startswith(":") and "_c" in p["road"])
            q["ped_waiting"] = float(p["road"].startswith(":") and "_w" in p["road"] and p["speed"] < 0.1)
        # the scene
        q["veh_in_junction"], q["peds_crossing"], q["peds_waiting"] = self.scene[t, 0], self.scene[t, 2], self.scene[t, 4]
        if a is not None:
            vin = [math.hypot(o["x"] - a["x"], o["y"] - a["y"]) for k, o in fr["veh"].items()
                   if k != aid and o["road"].startswith(":C")]
            cross = [math.hypot(o["x"] - a["x"], o["y"] - a["y"]) for k, o in fr["ped"].items()
                     if k != aid and o["road"].startswith(":") and "_c" in o["road"]]
            q["nearest_veh_in_junction"] = min(vin) if vin else float("nan")
            q["nearest_ped_crossing"] = min(cross) if cross else float("nan")
        ego = fr["veh"].get("ego")
        if ego is not None:
            q["ego_speed"] = ego["speed"]
            q["ego_to_junction"] = to_junction(ego["road"], ego["lane_len"], ego["lane_pos"])
            if a is not None and aid != "ego":
                dx, dy = a["x"] - ego["x"], a["y"] - ego["y"]
                q["ego_dist"] = math.hypot(dx, dy)
                bearing = math.degrees(math.atan2(dx, dy))           # SUMO angles: 0 = north, clockwise
                q["ego_bearing"] = abs(((bearing - ego["angle"] + 180.0) % 360.0) - 180.0)
        tl = fr.get("tl")
        if tl and tl.get("state"):
            q["tl_state"] = TL_CODE.get(tl["state"][0], float("nan"))
            q["tl_dist"] = tl["dist"]
            q["tl_age"] = self.tl_age[t]
        return [float(q[k]) for k in QUANTITIES]


# -------------- selection --------------
def bins_of(x, k=6):
    """(n, k + 1) one-hot of x in k quantile bins and an n/a bin (nan); constant columns dropped later."""
    ok = ~np.isnan(x)
    out = np.zeros((len(x), k + 1))
    out[~ok, k] = 1.0
    if ok.sum() > 0:
        edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, k + 1)[1:-1]))
        out[np.nonzero(ok)[0], np.searchsorted(edges, x[ok], side="right")] = 1.0
    return out[:, out.std(axis=0) > 0]


def oof_ap(X, y, w, folds):
    """Out-of-fold AP of a logistic regression on X (dense), folds = [(train, test)]."""
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(y))
    for tr, te in folds:
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(X[tr], y[tr], sample_weight=w[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return ap(y, p, w)


def best_cut(x, y, w):
    """(cut, side) of the predicate "x < cut" (side "<") or "x > cut" by the weighted information gain on y; nan is
    outside the predicate. None if x has no usable values."""
    ok = ~np.isnan(x)
    if ok.sum() < 20:
        return None
    cands = np.unique(np.quantile(x[ok], np.linspace(0.05, 0.95, 19)))
    H = lambda pw, nw: 0.0 if pw + nw <= 0 else -sum(r * math.log2(r) for r in (pw / (pw + nw), nw / (pw + nw)) if r > 0)
    tot_p, tot_n = float((w * y).sum()), float((w * (1 - y)).sum())
    base = H(tot_p, tot_n)
    best = None
    for c in cands:
        for side in ("<", ">"):
            m = ok & ((x < c) if side == "<" else (x > c))
            ip, iN = float((w * y * m).sum()), float((w * (1 - y) * m).sum())
            op, oN = tot_p - ip, tot_n - iN
            n_in, n_out = ip + iN, op + oN
            if n_in <= 0 or n_out <= 0:
                continue
            gain = base - (n_in * H(ip, iN) + n_out * H(op, oN)) / (n_in + n_out)
            if best is None or gain > best[0]:
                best = (gain, float(c), side)
    return None if best is None else best[1:]


def holds(x, cut, side):
    return ~np.isnan(x) & ((x < cut) if side == "<" else (x > cut))


def predicate_report(x, y, w, logit, folds):
    """The predicate of quantity x: the cut on all rows (to read), its out-of-fold AP beside the logit with the cut
    chosen on each training fold, its coverage and P(hit) in / out."""
    from sklearn.linear_model import LogisticRegression
    cs = best_cut(x, y, w)
    if cs is None:
        return None
    cut, side = cs
    p = np.zeros(len(y))
    for tr, te in folds:
        c = best_cut(x[tr], y[tr], w[tr]) or (cut, side)
        X = np.c_[logit, holds(x, *c).astype(float)]
        p[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    m = holds(x, cut, side)
    pin = float((w * y * m).sum() / max((w * m).sum(), 1e-9))
    pout = float((w * y * ~m).sum() / max((w * ~m).sum(), 1e-9))
    return {"cut": round(cut, 2), "side": side, "ap": ap(y, p, w), "coverage": float((w * m).sum() / w.sum()),
            "p_hit_in": pin, "p_hit_out": pout}


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--pi_heads", type=str, default="", help="heads (default: the --pi_max_heads with most hits)")
    parser.add_argument("--pi_max_heads", type=int, default=24)
    parser.add_argument("--pi_min_hits", type=int, default=300, help="hit rows a head needs")
    parser.add_argument("--pi_videos", type=int, default=1200, help="eval videos (val, then test) at most")
    parser.add_argument("--pi_hits", type=int, default=4000, help="hit rows per head at most (random)")
    parser.add_argument("--pi_negs", type=int, default=12000, help="non-hit rows per head at most (weighted)")
    parser.add_argument("--pi_neg_chunk", type=int, default=8, help="non-hit rows sampled per head and frame chunk")
    parser.add_argument("--pi_folds", type=int, default=4)
    parser.add_argument("--pi_greedy", type=int, default=3)
    parser.add_argument("--pi_min_gain", type=float, default=0.01)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    dataset = Path(args.dataset_path)
    if not (dataset / "meta" / "world").exists():
        raise FileNotFoundError(f"{dataset}/meta/world: pred_invent needs a SUMO dataset (world states)")
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}: train it with rule_lab --lab_former")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    head_ids = {n: i for i, n in enumerate(names)}
    if args.pi_heads:
        cand = [head_ids[h] for h in args.pi_heads.split(",") if h in head_ids]
    elif "target_heads" in training_data:
        cand = torch.nonzero(training_data["target_heads"]).flatten().tolist()
    else:
        cand = list(range(len(names)))
    cand = [h for h in cand if not names[h].startswith("TL:")]
    hidx = torch.tensor(cand, device=device)
    H = len(cand)
    S, w_slots = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w_slots * S))
    possible = step05.class_possible(training_data, vocab, device)
    videos = (list(training_data["val_videos"]) + rule_lab.add_test_videos(training_data, cfg))[:args.pi_videos]
    atoms = utils_data.load_json(cfg["val_atom_file"])
    atoms.update(utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed", "test_atoms_compressed")))
    print(f"[Pred invent] AtomFormer {args.lab_former}, {H} candidate heads, {len(videos)} eval videos")

    # 1. the former's scores: every hit row, sampled non-hit rows (weighted), per head
    rec = {i: defaultdict(list) for i in range(H)}
    n_neg = torch.zeros(H)
    tubes = {}
    gen = torch.Generator(device="cpu").manual_seed(0)
    with torch.no_grad():
        for vi, video_id in enumerate(tqdm(videos, desc="Scoring")):
            can = possible(video_id)
            if video_id in atoms:
                tubes[vi] = {n: uid for uid, n in step05.video_agent_ids(atoms[video_id]).items()}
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
                    negs = negs[torch.randperm(len(negs), generator=gen)[:args.pi_neg_chunk]]
                    for sel, lab in ((hit, 1), (negs, 0)):
                        if len(sel) == 0:
                            continue
                        r = rec[i]
                        r["p"].append(pF[sel.to(device), i].cpu()); r["y"].append(torch.full((len(sel),), lab))
                        r["video"].append(torch.full((len(sel),), vi)); r["t"].append(tn[sel, 0]); r["n"].append(tn[sel, 1])

    hits = {i: int(sum(int(x.sum()) for x in rec[i]["y"])) for i in range(H)}
    chosen = sorted([i for i in range(H) if hits[i] >= args.pi_min_hits], key=lambda i: -hits[i])
    chosen = chosen if args.pi_heads else chosen[:args.pi_max_heads]
    print(f"[Pred invent] heads: " + ", ".join(f"{names[cand[i]]} ({hits[i]})" for i in chosen))

    # 2. world quantities of the chosen rows, video by video
    rng = np.random.default_rng(0)
    data = {}
    for i in chosen:
        d = {k: torch.cat(v).numpy() for k, v in rec[i].items()}
        pos, neg = np.nonzero(d["y"] == 1)[0], np.nonzero(d["y"] == 0)[0]
        pos = rng.choice(pos, min(len(pos), args.pi_hits), replace=False)
        neg = rng.choice(neg, min(len(neg), args.pi_negs), replace=False)
        sel = np.r_[pos, neg]
        # weights: every at-risk non-hit row stands for n_neg / kept non-hits; the hits are sampled too
        w = np.r_[np.full(len(pos), hits[i] / max(len(pos), 1)), np.full(len(neg), float(n_neg[i]) / max(len(neg), 1))]
        data[i] = {**{k: v[sel] for k, v in d.items()}, "w": w}
    need = defaultdict(list)                                  # video -> (head, row)
    for i, d in data.items():
        for r in range(len(d["y"])):
            need[int(d["video"][r])].append((i, r))
    Q = {i: np.full((len(d["y"]), len(QUANTITIES)), np.nan) for i, d in data.items()}
    for vi in tqdm(sorted(need), desc="World quantities"):
        with gzip.open(dataset / "meta" / "world" / f"{videos[vi]}.json.gz", "rt") as fh:
            vw = VideoWorld(json.load(fh))
        for i, r in need[vi]:
            n = int(data[i]["n"][r])
            tube = tubes.get(vi, {}).get(n)
            aid = "ego" if tube is None else tube[len(videos[vi]) + 1:]
            Q[i][r] = vw.quantities(int(data[i]["t"][r]), aid)

    # 3. selection per head
    from sklearn.model_selection import GroupKFold
    out = {"former": args.lab_former, "videos": len(videos), "quantities": QUANTITIES, "heads": {}}
    md = [f"# Predicate invention, step 1 (AtomFormer {args.lab_former}, {len(videos)} eval videos)", "",
          "AP gains over the AtomFormer's logit (out-of-fold, by video) of the world quantities of one generic grammar "
          "(the SUMO world state at t and before); `all` = every quantity (the grammar's upper bound).", ""]
    across = defaultdict(lambda: {"heads": [], "gain": 0.0})
    for i in tqdm(chosen, desc="Selection"):
        head = names[cand[i]]
        d, X = data[i], Q[i]
        y, w = d["y"].astype(int), d["w"] / d["w"].mean()
        if y.sum() < 20 or y.sum() == len(y):
            continue
        logit = np.log(np.clip(d["p"], 1e-6, 1 - 1e-6) / (1 - np.clip(d["p"], 1e-6, 1 - 1e-6)))[:, None]
        folds = list(GroupKFold(n_splits=args.pi_folds).split(X, y, d["video"]))
        B = {k: bins_of(X[:, j]) for j, k in enumerate(QUANTITIES)}
        base = oof_ap(logit, y, w, folds)
        former_ap = ap(y, d["p"], w)
        single = {k: oof_ap(np.hstack([logit, B[k]]), y, w, folds) - base for k in QUANTITIES if B[k].shape[1] > 0}
        sel, cur, path = [], base, []
        for _ in range(args.pi_greedy):
            trial = {k: oof_ap(np.hstack([logit] + [B[s] for s in sel] + [B[k]]), y, w, folds)
                     for k in QUANTITIES if k not in sel and B[k].shape[1] > 0}
            if not trial:
                break
            k, a = max(trial.items(), key=lambda kv: kv[1])
            if a - cur < args.pi_min_gain:
                break
            sel.append(k); path.append({"quantity": k, "ap": a, "gain": a - cur}); cur = a
        full = oof_ap(np.hstack([logit] + [B[k] for k in QUANTITIES if B[k].shape[1] > 0]), y, w, folds)
        preds = [{"quantity": k, **(predicate_report(X[:, QUANTITIES.index(k)], y, w, logit, folds) or {})} for k in sel]
        for step in path:
            across[step["quantity"]]["heads"].append(head)
            across[step["quantity"]]["gain"] += step["gain"]
        out["heads"][head] = {"hit_rows": int(hits[i]), "rows": len(y), "ap_former": former_ap, "ap_base": base,
                              "single": dict(sorted(single.items(), key=lambda kv: -kv[1])), "greedy": path,
                              "predicates": preds, "ap_all": full}
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        top = sorted(single.items(), key=lambda kv: -kv[1])[:6]
        md += [f"## {head}", "",
               f"hit rows {hits[i]} (rows used {len(y)}); AP former {fmt(former_ap)}, base (recalibrated) {fmt(base)}, "
               f"**+ all quantities {fmt(full)}**", "",
               "Single quantities (AP gain): " + ", ".join(f"`{k}` {v:+.3f}" for k, v in top), "",
               "Greedy: " + (" -> ".join(f"`{s['quantity']}` {fmt(s['ap'])} ({s['gain']:+.3f})" for s in path) or "none"), ""]
        if preds:
            md += ["| predicate | AP (logit + predicate) | coverage | P(hit) in | P(hit) out |", "|---|---|---|---|---|"]
            md += [f"| `{p['quantity']} {p.get('side', '?')} {p.get('cut', '?')}` | {fmt(p.get('ap'))} | "
                   f"{p.get('coverage', 0):.2f} | {p.get('p_hit_in', 0):.3f} | {p.get('p_hit_out', 0):.3f} |" for p in preds]
            md.append("")
    ranked = sorted(across.items(), key=lambda kv: (-len(kv[1]["heads"]), -kv[1]["gain"]))
    out["across_heads"] = {k: v for k, v in ranked}
    md[4:4] = ["## Across heads (quantities the greedy selection took)", "",
               "| quantity | heads | summed AP gain | which |", "|---|---|---|---|"] + \
              [f"| `{k}` | {len(v['heads'])} | {v['gain']:.3f} | {', '.join(v['heads'][:8])}{' ...' if len(v['heads']) > 8 else ''} |"
               for k, v in ranked] + [""]
    rep = config.sync_dir(args, "pred_invent")
    utils_data.save_json(out, rep / "pred_invent.json")
    (rep / "pred_invent.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[4:6 + len(ranked) + 2]))
    print(f"[Pred invent] {rep}/pred_invent.md / .json")


if __name__ == "__main__":
    main()
