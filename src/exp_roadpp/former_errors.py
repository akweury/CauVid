"""Can the atoms tell the situations apart? Twin analysis of a head's rows, and the AtomFormer against the atoms'
limit (2026-12-02, the user: errors have many causes and a slice of errors also holds correct rows (a shortcut, not
an explanation); the main question is whether the atoms can describe the situations finely enough). SUMO only.

Per head, on every at-risk row of the eval videos (val, then test; the former is trained on train):
  1. Census: the AtomFormer's score; threshold: as many flags as hit rows (precision = recall); its recall, its
     FN by seconds to the onset; for av:AV-Brake the rows right after an injected rule's body (R1 / R3, executed,
     seen: the brake follows by construction) apart from the others.
  2. Twins: rows whose rule-net input (every literal X / !X of every scope and slot, as the rules read them) is
     exactly the same (two independent 64-bit hashes). A group with hit and non-hit rows is a conflict: no rule and
     no model on these atoms can separate them.
       - coverage: the share of rows / hit rows that have a twin (only there do the twins say anything);
       - irreducible error: the rows in the minority of their group (what every predictor on the atoms gets wrong);
       - atom limit: the AP of the best predictor on the atoms (score = its group's hit rate; a row without a twin
         counts as separable, so this is an upper bound) beside the former's AP, overall and on the twin rows;
       - by seconds to the onset: the share of hit rows whose group says "no" (hit rate < 0.5);
       - the former within twins: P(score of the hit member > score of the non-hit member); > 0.5 means the former
         reads more than the rule input (its scene tokens).
  3. What separates the twins (the missing atoms): per conflicting group up to --fe_pair_k (hit, non-hit) pairs,
     the SUMO world features of both (only t and before): per feature the share of pairs where it differs and
     P(hit member > non-hit member); all features together: the pairwise accuracy of a logistic regression on the
     differences (5 folds by video). A feature that orders many pairs one way, also on held-out videos, is an
     atom the data lacks (an explanation that holds across many twins and can be tested by adding it); pairwise
     accuracy near 0.5 means the conflicts are ambiguous even for the simulator's recorded state.

    ./run_roadpp_docker.sh --gpu 3 --former_errors -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --fe_heads Car:Jun,av:AV-Brake
Writes <output_dir>/sync/<time>_former_errors/former_errors.md / .json.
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

from src.exp_roadpp import config, former_probe, rule_lab, step05, utils_data, utils_pipe
from src.exp_roadpp.baselines import atom_former

FPS = 10
WORLD_FEATS = ["speed", "acc", "speed_1s", "speed_3s", "stopped_5s", "to_lane_end", "on_junction", "lane_index",
               "sig_left", "sig_right", "sig_hazard", "lead_gap", "lead_speed", "lead_acc", "lead_none",
               "ego_dist", "ego_speed", "tl_red", "tl_yellow", "tl_green", "tl_none", "tl_dist", "missing"]
INJECTED = ("R1", "R3")             # ego rules whose head is AV-Brake (rules.GT_RULES)
TTO_BINS = [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2.1)]


# -------------- world features --------------
def _veh(frames, t, aid):
    return frames[t]["veh"].get(aid) if 0 <= t < len(frames) else None


def world_features(frames, t, aid):
    """(len(WORLD_FEATS),) the privileged features of agent aid (SUMO id, "ego" for the ego) at frame index t
    (0-based, the clip's frame t + 1) from the recorded world states; only t and before."""
    f = dict.fromkeys(WORLD_FEATS, 0.0)
    v = _veh(frames, t, aid)
    if v is None:
        f["missing"] = 1.0
        return [f[k] for k in WORLD_FEATS]
    f["speed"], f["acc"] = v["speed"], v["acc"]
    for k, dt in (("speed_1s", FPS), ("speed_3s", 3 * FPS)):
        p = _veh(frames, t - dt, aid)
        f[k] = p["speed"] if p else v["speed"]
    f["stopped_5s"] = sum(1 for s in range(max(0, t - 5 * FPS), t + 1)
                          if (_veh(frames, s, aid) or {}).get("speed", 1.0) < 0.5) / (5 * FPS + 1)
    f["to_lane_end"] = min(v["lane_len"] - v["lane_pos"], 200.0)
    f["on_junction"] = float(v["road"].startswith(":"))
    f["lane_index"] = v.get("lane_index", 0)
    sig = int(v.get("signals", 0))
    f["sig_left"], f["sig_right"], f["sig_hazard"] = float(bool(sig & 2)), float(bool(sig & 1)), float(bool(sig & 4))
    lead = [(o["lane_pos"] - v["lane_pos"], o) for k, o in frames[t]["veh"].items()
            if k != aid and o["lane"] == v["lane"] and o["lane_pos"] > v["lane_pos"]]
    if lead:
        gap, o = min(lead, key=lambda x: x[0])
        f["lead_gap"], f["lead_speed"], f["lead_acc"] = min(gap, 200.0), o["speed"], o["acc"]
    else:
        f["lead_gap"], f["lead_none"] = 200.0, 1.0
    ego = frames[t]["veh"].get("ego")
    if ego:
        f["ego_dist"] = min(math.hypot(ego["x"] - v["x"], ego["y"] - v["y"]), 300.0)
        f["ego_speed"] = ego["speed"]
    tl = frames[t].get("tl")
    if tl:
        s = tl["state"]
        f["tl_red"], f["tl_yellow"] = float(s in "rR"), float(s in "yY")
        f["tl_green"], f["tl_dist"] = float(s in "gG"), min(tl["dist"], 200.0)
    else:
        f["tl_none"], f["tl_dist"] = 1.0, 200.0
    return [float(f[k]) for k in WORLD_FEATS]


# -------------- twins --------------
def ap(y, s, w=None):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s, sample_weight=w)) if 0 < y.sum() < len(y) else None


def input_hash(bits, weights, block=1024):
    """(rows,) int64 hash of each row of the bool matrix bits: sum of random 62-bit weights of its true columns
    (int64 arithmetic wraps), in column blocks (a dense int64 copy of all columns would take GBs)."""
    h = torch.zeros(bits.shape[0], dtype=torch.long, device=bits.device)
    for c in range(0, bits.shape[1], block):
        h += (bits[:, c:c + block].long() * weights[c:c + block]).sum(dim=1)
    return h


def twin_groups(h1, h2):
    """(group id per row, number of groups) of the rows with the same pair of input hashes."""
    keys = np.stack([h1, h2], axis=1)
    _, gid = np.unique(keys, axis=0, return_inverse=True)
    gid = gid.reshape(-1)
    return gid, int(gid.max()) + 1 if len(gid) else 0


def twin_stats(gid, G, y, p):
    """The twin numbers of one head (see the module doc): y (n,) 0/1 hits, p (n,) the former's scores."""
    size = np.bincount(gid, minlength=G)
    pos = np.bincount(gid, weights=y, minlength=G)
    rate = pos / np.maximum(size, 1)
    twin = size[gid] >= 2
    conflict_g = (pos > 0) & (pos < size)
    conflict = conflict_g[gid]
    minority = np.where(rate[gid] >= 0.5, 1 - y, y).astype(bool) & conflict
    limit = np.where(twin, rate[gid], y)                 # a row without a twin: separable (upper bound)
    res = {"rows": int(len(y)), "hit_rows": int(y.sum()), "groups": G,
           "rows_with_twin": float(twin.mean()), "hits_with_twin": float(twin[y == 1].mean()) if y.sum() else None,
           "conflict_groups": int(conflict_g.sum()), "rows_in_conflict": float(conflict.mean()),
           "irreducible_error_rows": float(minority.mean()),
           "hits_unreachable": float(((rate[gid] < 0.5) & (y == 1)).sum() / max(y.sum(), 1)),
           "ap_former": ap(y, p), "ap_atom_limit": ap(y, limit),
           "ap_former_twin_rows": ap(y[twin], p[twin]), "ap_atom_limit_twin_rows": ap(y[twin], rate[gid][twin])}
    return res, rate, conflict


def conflict_pairs(gid, y, conflict, k, cap, rng):
    """Up to k (hit, non-hit) row pairs per conflicting group, at most cap pairs (groups in random order)."""
    members = defaultdict(lambda: ([], []))
    for r in np.nonzero(conflict)[0]:
        members[gid[r]][0 if y[r] else 1].append(r)
    groups = list(members)
    rng.shuffle(groups)
    pairs = []
    for g in groups:
        hits, nons = members[g]
        for _ in range(min(k, len(hits) * len(nons))):
            pairs.append((rng.choice(hits), rng.choice(nons)))
        if len(pairs) >= cap:
            break
    return pairs[:cap]


def pair_analysis(F_pos, F_neg, groups, names, folds=5):
    """What orders the (hit, non-hit) twins: per feature the share of pairs where it differs and P(hit > non-hit)
    among those, the mean difference; all features: the pairwise accuracy of a logistic regression on the
    differences (no intercept, both orders), out-of-fold by video."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    D = F_pos - F_neg
    feats = []
    for j, nm in enumerate(names):
        d = D[:, j]
        diff = np.abs(d) > 1e-6
        feats.append({"feature": nm, "differs": float(diff.mean()),
                      "p_hit_greater": float((d[diff] > 0).mean()) if diff.any() else None,
                      "mean_diff": float(d.mean())})
    feats.sort(key=lambda r: -(r["differs"] * abs((r["p_hit_greater"] if r["p_hit_greater"] is not None else 0.5) - 0.5)))
    acc = None
    if len(D) >= 50 and len(set(groups)) >= folds:
        scale = D.std(axis=0) + 1e-6
        X = np.vstack([D / scale, -D / scale])
        yy = np.r_[np.ones(len(D)), np.zeros(len(D))]
        gg = np.r_[groups, groups]
        correct = 0
        for tr, te in GroupKFold(n_splits=folds).split(X, yy, gg):
            clf = LogisticRegression(fit_intercept=False, max_iter=2000, C=1.0).fit(X[tr], yy[tr])
            correct += int((clf.predict(X[te]) == yy[te]).sum())
        acc = correct / len(X)
    return feats, acc


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--fe_heads", type=str, default="Car:Jun,av:AV-Brake")
    parser.add_argument("--fe_videos", type=int, default=1200, help="eval videos (val, then test) at most")
    parser.add_argument("--fe_pair_k", type=int, default=3, help="(hit, non-hit) pairs per conflicting group")
    parser.add_argument("--fe_pairs", type=int, default=8000, help="pairs per head at most")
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
        raise FileNotFoundError(f"{dataset}/meta/world: former_errors needs a SUMO dataset (world states)")
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}: train it with rule_lab --lab_former")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    M = len(former_probe.literal_names(former, names))
    head_ids = {n: i for i, n in enumerate(names)}
    heads = [h for h in args.fe_heads.split(",") if h in head_ids]
    missing = [h for h in args.fe_heads.split(",") if h not in head_ids]
    if missing:
        print(f"[Former errors] unknown heads (left out): {missing}")
    hidx = torch.tensor([head_ids[h] for h in heads], device=device)
    H = len(heads)
    S, w_slots = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w_slots * S))
    possible = step05.class_possible(training_data, vocab, device)
    val_ids = list(training_data["val_videos"])
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    videos = (val_ids + test_ids)[:args.fe_videos]
    atoms = utils_data.load_json(cfg["val_atom_file"])
    atoms.update(utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed", "test_atoms_compressed")))
    print(f"[Former errors] AtomFormer {args.lab_former}, heads {heads}, {len(videos)} eval videos "
          f"(window {former.windows[k_win]} frames), {2 * M} input literals")
    g = torch.Generator(device="cpu").manual_seed(0)
    hw = [torch.randint(1, 2 ** 62, (2 * M,), generator=g).to(device) for _ in range(2)]   # two input hashes

    cols = ("h1", "h2", "y", "p", "first", "video", "t", "n")
    rec = {i: {c: [] for c in cols} for i in range(H)}
    tubes = {}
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
                x = rows["inputs"][:, :M] > 0.5
                bits = torch.cat([x, rows["inputs"][:, M:2 * M].bool() & ~x], dim=1)
                h = [input_hash(bits, wv) for wv in hw]
                for i in range(H):
                    ki = keep[:, i]
                    if not ki.any():
                        continue
                    r = rec[i]
                    r["h1"].append(h[0][ki].cpu()); r["h2"].append(h[1][ki].cpu())
                    r["y"].append(y[ki, i].cpu()); r["p"].append(pF[ki, i].cpu())
                    r["first"].append(rows["first"][ki, hidx[i]].cpu())
                    r["video"].append(torch.full((int(ki.sum()),), vi, dtype=torch.long))
                    r["t"].append(rows["rows"][ki, 0].cpu()); r["n"].append(rows["rows"][ki, 1].cpu())

    world_cache = {}

    def world(vid):
        if vid not in world_cache:
            if len(world_cache) > 64:
                world_cache.clear()
            with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
                world_cache[vid] = json.load(fh)
        return world_cache[vid]

    def agent_id(vi, n):
        tube = tubes.get(vi, {}).get(int(n))
        return "ego" if tube is None else tube[len(videos[vi]) + 1:]

    out = {"former": args.lab_former, "videos": len(videos), "heads": {}}
    md = [f"# Twins: can the atoms tell the situations apart? AtomFormer {args.lab_former}, {len(videos)} eval videos",
          "", "Twins = rows with exactly the same rule-net input (every literal X / !X of every scope and slot). A "
          "conflict = twins with and without the onset: no predictor on the atoms separates them. The atom limit is "
          "an upper bound (rows without a twin count as separable).", ""]
    rng = random.Random(0)
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    for i, head in enumerate(heads):
        r = rec[i]
        if not r["y"]:
            continue
        d = {c: torch.cat(r[c]).numpy() for c in cols}
        y, p = d["y"].astype(int), d["p"].astype(float)
        if y.sum() < 20:
            print(f"[Former errors] {head}: {y.sum()} hit rows, left out")
            continue
        # 1. census
        k = int(y.sum())
        thr = float(np.sort(p)[::-1][k - 1])
        fn = (y == 1) & (p < thr)
        tto = d["first"] / FPS
        res = {"threshold": thr, "recall_at_p_eq_r": float(1 - fn.sum() / k),
               "fn_by_time_to_onset": {f"{a}-{b}s": float(fn[(y == 1) & (tto >= a) & (tto < b)].mean())
                                       if ((y == 1) & (tto >= a) & (tto < b)).any() else None for a, b in TTO_BINS}}
        if head == "av:AV-Brake":
            inj = np.zeros(len(y), dtype=bool)
            for vi in np.unique(d["video"]):
                ff = dataset / "meta" / "firings" / f"{videos[vi]}.json"
                bodies = [e["frame_body"] for e in (json.loads(ff.read_text()) if ff.exists() else [])
                          if e["rule"] in INJECTED and e["agent_is_ego"] and e.get("executed") and e["body_visible"]]
                sel = np.nonzero(d["video"] == vi)[0]
                for fb in bodies:
                    f = d["t"][sel] + 1
                    inj[sel[(f >= fb) & (f <= fb + 2 * FPS)]] = True
            res["injected"] = {"hit_rows": int((y[inj] == 1).sum()), "fn_rate": float(fn[inj & (y == 1)].mean())
                               if (inj & (y == 1)).any() else None,
                               "other_fn_rate": float(fn[~inj & (y == 1)].mean()) if (~inj & (y == 1)).any() else None}
        # 2. twins
        gid, G = twin_groups(d["h1"], d["h2"])
        tw, rate, conflict = twin_stats(gid, G, y, p)
        res["twins"] = tw
        res["unreachable_by_time_to_onset"] = {
            f"{a}-{b}s": float((rate[gid] < 0.5)[(y == 1) & (tto >= a) & (tto < b)].mean())
            if ((y == 1) & (tto >= a) & (tto < b)).any() else None for a, b in TTO_BINS}
        pairs = conflict_pairs(gid, y, conflict, args.fe_pair_k, args.fe_pairs, rng)
        if pairs:
            pp = np.array([p[a] for a, _ in pairs]); pn = np.array([p[b] for _, b in pairs])
            res["former_within_twins"] = float((pp > pn).mean() + 0.5 * (pp == pn).mean())
        # 3. what separates the twins
        if len(pairs) >= 20:
            def feats(rw):
                vi = int(d["video"][rw])
                return world_features(world(videos[vi]), int(d["t"][rw]), agent_id(vi, d["n"][rw]))
            order = sorted(range(len(pairs)), key=lambda j: d["video"][pairs[j][0]])    # world files in order
            Fp, Fn = np.zeros((len(pairs), len(WORLD_FEATS))), np.zeros((len(pairs), len(WORLD_FEATS)))
            for j in tqdm(order, desc=f"World ({head})", leave=False):
                Fp[j], Fn[j] = feats(pairs[j][0]), feats(pairs[j][1])
            fts, acc = pair_analysis(Fp, Fn, np.array([d["video"][a] for a, _ in pairs]), WORLD_FEATS)
            res["pairs"] = {"n": len(pairs), "world_pairwise_acc": acc, "features": fts}
        out["heads"][head] = res

        md += [f"## {head}", "",
               f"rows {tw['rows']}, hit rows {tw['hit_rows']}; the former at precision = recall: recall "
               f"{res['recall_at_p_eq_r']:.3f}; FN rate by seconds to the onset: "
               + ", ".join(f"{k_} {fmt(v)}" for k_, v in res["fn_by_time_to_onset"].items()), ""]
        if "injected" in res:
            x = res["injected"]
            md += [f"Injected rules (R1 / R3 body seen in the 2 s before; the brake follows by construction): FN rate "
                   f"{fmt(x['fn_rate'])} on {x['hit_rows']} hit rows vs {fmt(x['other_fn_rate'])} on the others", ""]
        md += ["| twins | value |", "|---|---|",
               f"| rows / hit rows with a twin | {tw['rows_with_twin']:.3f} / {fmt(tw['hits_with_twin'])} |",
               f"| conflicting groups; rows in them | {tw['conflict_groups']}; {tw['rows_in_conflict']:.3f} |",
               f"| irreducible error (rows in their group's minority) | {tw['irreducible_error_rows']:.4f} |",
               f"| hit rows whose twins say no (group rate < 0.5) | {tw['hits_unreachable']:.3f} |",
               f"| AP former / atom limit (all rows) | {fmt(tw['ap_former'])} / {fmt(tw['ap_atom_limit'])} |",
               f"| AP former / atom limit (twin rows) | {fmt(tw['ap_former_twin_rows'])} / {fmt(tw['ap_atom_limit_twin_rows'])} |",
               f"| former within twins P(hit > non-hit) | {fmt(res.get('former_within_twins'))} |", "",
               "Hit rows whose twins say no, by seconds to the onset: "
               + ", ".join(f"{k_} {fmt(v)}" for k_, v in res["unreachable_by_time_to_onset"].items()), ""]
        if "pairs" in res:
            pr = res["pairs"]
            md += [f"What separates the twins: {pr['n']} (hit, non-hit) pairs; all world features together order "
                   f"them right in {fmt(pr['world_pairwise_acc'])} (0.5 = ambiguous, out-of-fold by video)", "",
                   "| world feature | differs in | P(hit member > non-hit) | mean diff |", "|---|---|---|---|"]
            md += [f"| {f['feature']} | {f['differs']:.2f} | {fmt(f['p_hit_greater'])} | {f['mean_diff']:+.2f} |"
                   for f in pr["features"][:12]]
            md.append("")
        print(f"[Former errors] {head}: twins {tw['rows_with_twin']:.2f} of rows, conflicts {tw['rows_in_conflict']:.3f}, "
              f"irreducible {tw['irreducible_error_rows']:.4f}; AP former {fmt(tw['ap_former'])} vs atom limit "
              f"{fmt(tw['ap_atom_limit'])}; pairs {res.get('pairs', {}).get('n', 0)}, world pairwise acc "
              f"{fmt(res.get('pairs', {}).get('world_pairwise_acc'))}")
    rep = config.sync_dir(args, "former_errors")
    utils_data.save_json(out, rep / "former_errors.json")
    (rep / "former_errors.md").write_text("\n".join(md) + "\n")
    print(f"[Former errors] {rep}/former_errors.md / .json")


if __name__ == "__main__":
    main()
