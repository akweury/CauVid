"""Where does the AtomFormer fail, and which of its errors can be fixed? (2026-12-02, the user: the Transformer
predicts well but not perfectly; rules should explain its errors, and tell the fixable ones from those where the
data itself is ambiguous). SUMO only (step 2 reads the simulator's world states).

Per head, on eval videos (val, then test; the former is trained on train):
  Step 1, error census and error rules.
    1. The AtomFormer's score on every at-risk row; threshold: as many flags as hit rows (precision = recall).
       Errors: FN = hit rows below it, FP = non-hit rows above it. Stored: every hit row and --fe_neg sampled
       non-hit rows per frame chunk (weighted), with (video, frame, agent).
    2. Census: the FN by seconds to the onset; for av:AV-Brake the rows right after an injected rule's body (R1 / R3,
       executed, seen: the brake follows by construction) apart from the others.
    3. Error rules: conjunctions of <= 3 literals (X / !X of the rule inputs, as the rule net reads them) where the
       errors concentrate: FN among the hit rows, FP among the non-hit rows; score = coverage of the errors x
       log2(enrichment), each conjunction beating its parts.
  Step 2, which kind of error (out-of-fold, 5 folds grouped by video, on the stored rows, logistic regressions):
       former          the AtomFormer's score
       +atoms          its logit + the literal bits (L1): the atoms hold information the former did not use
                       -> kind 1, model error (fixable by the model: rules as inputs, reweighting, ...)
       +world          its logit + privileged world features of the row (the SUMO world state at t: speeds, gaps,
                       the leader, the ego's signal, the waiting time; nothing after t)
                       -> kind 2, missing information (fixable by new atoms / perception, not by the model)
       +both           both
     AP overall and inside every error rule's slice; a slice whose AP neither +atoms nor +world raises (by
     --fe_gain) is kind 3: ambiguous with respect to everything recorded (or needs what the world state lacks,
     e.g. the other approaches' signal timing). Plus: the share of the former's FN that +world / +atoms catch.

    ./run_roadpp_docker.sh --gpu 3 --former_errors -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --fe_heads Car:Jun,av:AV-Brake
Writes <output_dir>/sync/<time>_former_errors/former_errors.md / .json.
"""
import gzip
import json
import math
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


# -------------- world features (step 2) --------------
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


# -------------- error rules (step 1) --------------
def colsum(B, mask, weight=None, chunk=8192):
    """(C,) weighted column sums of the bool rows B[mask], in row chunks (B can be large)."""
    idx = torch.nonzero(mask).flatten()
    out = torch.zeros(B.shape[1])
    for c in range(0, len(idx), chunk):
        sel = idx[c:c + chunk]
        x = B[sel].float()
        out += (weight[sel, None] * x).sum(0) if weight is not None else x.sum(0)
    return out


def error_rules(B, err, pool, W, lits, top_k=30, min_cover=0.1, max_len=3, show=10):
    """Conjunctions (<= max_len literals) where the errors err concentrate among the pool rows (bool masks; W row
    weights): coverage = share of the errors where it holds, rate = weighted error rate where it holds, enrichment =
    rate / the pool's error rate; each conjunction must beat the enrichment of its parts."""
    n_err = float((W * err.float()).sum())
    base = n_err / max(float((W * pool.float()).sum()), 1e-9)
    if n_err < 5:
        return [], base
    e_cnt = colsum(B, err, W)
    p_cnt = colsum(B, pool, W)
    cover = e_cnt / n_err
    rate = e_cnt / p_cnt.clamp(min=1e-9)
    enrich = rate / max(base, 1e-9)
    ok = (cover >= min_cover) & (enrich > 1.2)
    score = torch.where(ok, cover * torch.log2(enrich.clamp(min=1)), torch.tensor(-1.0))
    singles = [m for m in torch.argsort(score, descending=True)[:top_k].tolist() if score[m] > 0]
    found = [((m,), float(cover[m]), float(rate[m]), float(enrich[m])) for m in singles]
    if max_len >= 2 and len(singles) >= 2:
        rows = torch.nonzero(pool).flatten()
        T = B[:, singles][rows].float()
        w, e = W[rows], err[rows].float()
        prev = {(m,): float(enrich[m]) for m in singles}
        level = [(m,) for m in singles]
        for _length in range(2, max_len + 1):
            cand = {}
            for c in level:
                for m in singles:
                    if m <= max(c):
                        continue
                    key = c + (m,)
                    cols = [singles.index(x) for x in key]
                    holds = T[:, cols].prod(dim=1)
                    ec, pc = float((w * e * holds).sum()), float((w * holds).sum())
                    if pc <= 0:
                        continue
                    cv, rt = ec / n_err, ec / pc
                    en = rt / max(base, 1e-9)
                    parts = [prev.get(tuple(x for x in key if x != y), 0.0) for y in key]
                    if cv >= min_cover / 2 and en > max(parts) * 1.05:
                        cand[key] = (cv, rt, en)
            level = sorted(cand, key=lambda k: -cand[k][0] * math.log2(max(cand[k][2], 1)))[:top_k]
            for k in level:
                prev[k] = cand[k][2]
                found.append((k, *cand[k]))
            if not level:
                break
    found.sort(key=lambda r: -r[1] * math.log2(max(r[3], 1)))
    return [{"literals": [lits[m] for m in k], "cols": list(k), "coverage": cv, "error_rate": rt, "enrichment": en}
            for k, cv, rt, en in found[:show]], base


# -------------- step 2: out-of-fold models --------------
def ap(y, s, w):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s, sample_weight=w)) if 0 < y.sum() < len(y) else None


def weighted_threshold(s, w, k):
    """The score above which the weighted rows sum to k (as many flags as hits on the stored, weighted rows)."""
    order = np.argsort(-s)
    cum = np.cumsum(w[order])
    j = min(int(np.searchsorted(cum, k)), len(s) - 1)
    return float(s[order][j])


def oof_scores(X_parts, y, w, groups, folds=5):
    """{name: out-of-fold probabilities} of logistic regressions on the feature sets X_parts ({name: (dense or
    sparse) matrix}), folds grouped by video."""
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    out = {}
    for name, X in X_parts.items():
        p = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=folds).split(np.zeros(len(y)), y, groups):
            Xtr, Xte = X[tr], X[te]
            if not sparse.issparse(X):
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                clf = LogisticRegression(max_iter=2000, C=1.0)
            else:
                clf = LogisticRegression(max_iter=2000, C=0.05, penalty="l1", solver="liblinear")
            clf.fit(Xtr, y[tr], sample_weight=w[tr])
            p[te] = clf.predict_proba(Xte)[:, 1]
        out[name] = p
    return out


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--fe_heads", type=str, default="Car:Jun,av:AV-Brake")
    parser.add_argument("--fe_videos", type=int, default=800, help="eval videos (val, then test) at most")
    parser.add_argument("--fe_neg", type=int, default=16, help="non-hit rows kept per head and frame chunk")
    parser.add_argument("--fe_atoms", type=int, default=3000, help="literal columns of the +atoms model at most")
    parser.add_argument("--fe_gain", type=float, default=0.05, help="AP gain in a slice that counts as fixable")
    parser.add_argument("--fe_slices", type=int, default=6, help="error rules per kind (FN / FP) analysed in step 2")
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
    lit_names = former_probe.literal_names(former, names)
    lits = lit_names + ["!" + n for n in lit_names]
    M = len(lit_names)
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
          f"(window {former.windows[k_win]} frames)")

    stored = {i: defaultdict(list) for i in range(H)}
    all_scores = {i: [] for i in range(H)}
    gen = torch.Generator(device="cpu").manual_seed(0)
    with torch.no_grad():
        for vi, video_id in enumerate(tqdm(videos, desc="Scoring")):
            can = possible(video_id)
            tube_of = {n: uid for uid, n in step05.video_agent_ids(atoms[video_id]).items()} if video_id in atoms else {}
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
                for i in range(H):
                    ki = keep[:, i]
                    if not ki.any():
                        continue
                    all_scores[i].append(torch.stack([pF[ki, i], y[ki, i].float()], 1).cpu())
                    hit = torch.nonzero(y[:, i]).flatten()
                    neg = torch.nonzero(ki & ~y[:, i]).flatten().cpu()
                    neg = neg[torch.randperm(len(neg), generator=gen)[:args.fe_neg]].to(device)
                    wn = float((ki & ~y[:, i]).sum()) / max(len(neg), 1)
                    sel = torch.cat([hit, neg])
                    st = stored[i]
                    st["bits"].append(bits[sel].cpu())
                    st["p"].append(pF[sel, i].cpu())
                    st["y"].append(y[sel, i].cpu())
                    st["w"].append(torch.cat([torch.ones(len(hit)), torch.full((len(neg),), wn)]))
                    st["first"].append(rows["first"][sel, hidx[i]].cpu())
                    tn = rows["rows"][sel].cpu()
                    st["t"].append(tn[:, 0])
                    st["agent"] += [tube_of.get(int(n)) for n in tn[:, 1].tolist()]
                    st["video"] += [video_id] * len(sel)

    out = {"former": args.lab_former, "videos": len(videos), "heads": {}}
    md = [f"# AtomFormer errors ({args.lab_former}), {len(videos)} eval videos", "",
          "Kinds: 1 = model error (+atoms helps: the information is in the atoms), 2 = missing information (+world "
          "helps: in the simulator, not in the atoms), 3 = ambiguous w.r.t. everything recorded (neither helps). "
          f"A slice counts as fixable at an AP gain >= {args.fe_gain}.", ""]
    world_cache = {}

    def world(vid):
        if vid not in world_cache:
            world_cache.clear() if len(world_cache) > 64 else None
            with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
                world_cache[vid] = json.load(fh)
        return world_cache[vid]

    for i, head in enumerate(heads):
        if not all_scores[i]:
            continue
        sc = torch.cat(all_scores[i])
        n_hit = int(sc[:, 1].sum())
        if n_hit < 20:
            print(f"[Former errors] {head}: {n_hit} hit rows, left out")
            continue
        thr = former_probe.threshold(sc[:, 0], n_hit)
        st = stored[i]
        B = torch.cat(st["bits"])
        P = torch.cat(st["p"]); Y = torch.cat(st["y"]).bool(); W = torch.cat(st["w"]).float()
        first = torch.cat(st["first"]); T = torch.cat(st["t"])
        flag = P >= thr
        fn, fp = Y & ~flag, ~Y & flag
        n = len(Y)
        res = {"at_risk_rows": len(sc), "hit_rows": n_hit, "threshold": thr,
               "fn": int(fn.sum()), "fp_weighted": float((W * fp.float()).sum()),
               "recall": 1 - int(fn.sum()) / max(int(Y.sum()), 1)}
        # census: FN by seconds to the onset
        ttl = (first.float() / FPS).clamp(max=99)
        bins = [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2.1)]
        res["fn_by_time_to_onset"] = {f"{a}-{b}s": {"hits": int((Y & (ttl >= a) & (ttl < b)).sum()),
                                                    "fn_rate": float((fn & (ttl >= a) & (ttl < b)).sum())
                                                    / max(int((Y & (ttl >= a) & (ttl < b)).sum()), 1)}
                                      for a, b in bins}
        # injected rules (AV-Brake of the ego): rows within 2 s after an executed, seen R1 / R3 body onset
        if head == "av:AV-Brake":
            inj = torch.zeros(n, dtype=torch.bool)
            fir_cache = {}
            for r in range(n):
                vid = st["video"][r]
                if vid not in fir_cache:
                    ff = dataset / "meta" / "firings" / f"{vid}.json"
                    fir_cache[vid] = [e["frame_body"] for e in (json.loads(ff.read_text()) if ff.exists() else [])
                                      if e["rule"] in INJECTED and e["agent_is_ego"] and e.get("executed")
                                      and e["body_visible"]]
                f = int(T[r]) + 1
                inj[r] = any(fb <= f <= fb + 2 * FPS for fb in fir_cache[vid])
            res["injected"] = {"hit_rows": int((Y & inj).sum()), "fn_rate": float((fn & inj).sum()) / max(int((Y & inj).sum()), 1),
                               "other_hit_rows": int((Y & ~inj).sum()),
                               "other_fn_rate": float((fn & ~inj).sum()) / max(int((Y & ~inj).sum()), 1)}
        # step 1: error rules
        fn_rules, fn_base = error_rules(B, fn, Y, torch.ones(n), lits)
        fp_rules, fp_base = error_rules(B, fp, ~Y, W, lits)
        # step 2: out-of-fold models
        print(f"[Former errors] {head}: world features of {n} rows")
        Xw = np.array([world_features(world(st["video"][r]), int(T[r]),
                                      "ego" if st["agent"][r] is None else st["agent"][r][len(st["video"][r]) + 1:])
                       for r in tqdm(range(n), desc=f"World ({head})", leave=False)])
        support = colsum(B, torch.ones(n, dtype=torch.bool)) / n
        cols = torch.argsort(-torch.minimum(support, 1 - support))[:args.fe_atoms]
        cols = cols[(support[cols] > 0.005) & (support[cols] < 0.995)]
        from scipy import sparse
        logit = np.log(np.clip(P.numpy(), 1e-6, 1 - 1e-6) / (1 - np.clip(P.numpy(), 1e-6, 1 - 1e-6)))[:, None]
        Xa = sparse.hstack([sparse.csr_matrix(logit), sparse.csr_matrix(B[:, cols].numpy(), dtype=np.float32)]).tocsr()
        y, w = Y.numpy().astype(int), W.numpy()
        groups = np.array([hash(v) % (10 ** 9) for v in st["video"]])
        print(f"[Former errors] {head}: out-of-fold models on {n} rows ({len(cols)} literal columns)")
        oof = oof_scores({"+atoms": Xa, "+world": np.hstack([logit, Xw]),
                          "+both": sparse.hstack([Xa, sparse.csr_matrix(Xw)]).tocsr()}, y, w, groups)
        oof["former"] = P.numpy()
        res["ap"] = {k: ap(y, s, w) for k, s in oof.items()}
        # share of the former's FN that the others catch at the same number of flags
        caught = {}
        for k in ("+atoms", "+world", "+both"):
            caught[k] = float(((oof[k] >= weighted_threshold(oof[k], w, y.sum())) & fn.numpy()).sum()) / max(int(fn.sum()), 1)
        res["fn_caught"] = caught

        def slice_report(rules):
            outr = []
            for r in rules[:args.fe_slices]:
                holds = B[:, r["cols"]].all(dim=1).numpy()
                a = {k: ap(y[holds], s[holds], w[holds]) for k, s in oof.items()}
                g_atoms = (a["+atoms"] or 0) - (a["former"] or 0)
                g_world = (a["+world"] or 0) - (a["former"] or 0)
                kind = (1 if g_atoms >= args.fe_gain and g_atoms >= g_world else
                        2 if g_world >= args.fe_gain else 3) if a["former"] is not None else None
                outr.append({**{k: v for k, v in r.items() if k != "cols"}, "rows": int(holds.sum()),
                             "pos": int(y[holds].sum()), "ap": a, "kind": kind})
            return outr
        res["fn_rules"], res["fn_base_rate"] = slice_report(fn_rules), fn_base
        res["fp_rules"], res["fp_base_rate"] = slice_report(fp_rules), fp_base
        # which world features matter (+world, all rows): standardized coefficients
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        Xs = StandardScaler().fit_transform(np.hstack([logit, Xw]))
        coef = LogisticRegression(max_iter=2000).fit(Xs, y, sample_weight=w).coef_[0]
        res["world_coef"] = dict(sorted(zip(["former_logit"] + WORLD_FEATS, coef.round(3).tolist()),
                                        key=lambda kv: -abs(kv[1])))
        out["heads"][head] = res

        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        md += [f"## {head}", "",
               f"at-risk rows {res['at_risk_rows']}, hit rows {n_hit}; threshold {thr:.3f} (flags = hits): recall "
               f"{res['recall']:.3f}, FN {res['fn']}, FP (weighted) {res['fp_weighted']:.0f}", "",
               "AP on the stored rows (out-of-fold): " + ", ".join(f"{k} {fmt(v)}" for k, v in res["ap"].items()),
               "", "Share of the former's FN caught at the same number of flags: "
               + ", ".join(f"{k} {v:.2f}" for k, v in caught.items()), "",
               "FN rate by seconds to the onset: " + ", ".join(f"{k} {v['fn_rate']:.2f} ({v['hits']})"
                                                              for k, v in res["fn_by_time_to_onset"].items()), ""]
        if "injected" in res:
            x = res["injected"]
            md += [f"Injected rules (R1 / R3 body seen in the 2 s before, the brake follows by construction): FN rate "
                   f"{x['fn_rate']:.2f} on {x['hit_rows']} hit rows vs {x['other_fn_rate']:.2f} on the other "
                   f"{x['other_hit_rows']} (errors on the injected rows are kind 1)", ""]
        for kind, rules, base in (("FN (missed onsets)", res["fn_rules"], fn_base),
                                  ("FP (false alarms)", res["fp_rules"], fp_base)):
            md += [f"### Error rules: {kind}, base error rate {base:.3f}", "",
                   "| rule | coverage | error rate | enrich | rows (pos) | AP former | +atoms | +world | +both | kind |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            md += [f"| {' & '.join(f'`{l}`' for l in r['literals'])} | {r['coverage']:.2f} | {r['error_rate']:.2f} | "
                   f"{r['enrichment']:.1f} | {r['rows']} ({r['pos']}) | {fmt(r['ap']['former'])} | {fmt(r['ap']['+atoms'])} | "
                   f"{fmt(r['ap']['+world'])} | {fmt(r['ap']['+both'])} | {r['kind']} |" for r in rules]
            md.append("")
        md += ["World features (+world, standardized coefficients, largest first): "
               + ", ".join(f"{k} {v:+.2f}" for k, v in list(res["world_coef"].items())[:10]), ""]
        print(f"[Former errors] {head}: AP " + ", ".join(f"{k} {fmt(v)}" for k, v in res["ap"].items())
              + "; FN caught " + ", ".join(f"{k} {v:.2f}" for k, v in caught.items()))
        for r in res["fn_rules"][:3] + res["fp_rules"][:3]:
            print(f"    kind {r['kind']}: {' & '.join(r['literals'])} (cover {r['coverage']:.2f}, x{r['enrichment']:.1f}) "
                  f"AP former {fmt(r['ap']['former'])} +atoms {fmt(r['ap']['+atoms'])} +world {fmt(r['ap']['+world'])}")
    rep = config.sync_dir(args, "former_errors")
    utils_data.save_json(out, rep / "former_errors.json")
    (rep / "former_errors.md").write_text("\n".join(md) + "\n")
    print(f"[Former errors] {rep}/former_errors.md / .json")


if __name__ == "__main__":
    main()
