"""Brake vs no brake with a lead vehicle (2026-12-07; the user: in the same situation, compare the lead's box when the
ego brakes and when it does not - we have the labels, so the difference must be found and used). SUMO scenes with
one lead vehicle (sumo_lead_l0: the ego + one vehicle ahead in the same direction, nothing else).

Rows: frames of the context - the ego moves (speed > 1 m/s) and does not brake, it is <= CTX_T s before the stop line
or inside the junction, and the lead is visible. Label: an AV-Brake onset in the next --lc_window frames (brake) vs
no onset in [t - NEG_BEFORE, t + NEG_AFTER] (no brake).
Feature groups (per row):
  ego     the ego's background knowledge (bk: navigation / odometry): speed, time / distance to the stop line,
          required deceleration (stop, turn speed), turn next / left / right, must yield, in the junction
  box     the lead's box (perceived, tier A; the ego's speed for v_obj / headway): ground-plane depth Z, lateral
          offset X / |X| and its speed, closing speed, TTC, own speed, headway, box height / bottom / centre offset,
          looming, image lateral rate, in the ego's lane; and the 1 s changes of Z, X, height
  truth   the lead's simulator state (diagnosis only, tier C): speed, acceleration, yaw rate, signed distance to the
          junction, in the junction, left / right signal, gap along the lane, whether its route turns
Reported (train fits, test scores): per feature the AUC (brake vs no brake) and the medians; AUC / AP of a logistic
regression and a gradient-boosted model on ego / ego + box / ego + truth / all; a depth-3 decision tree on ego + box
as readable rules; the same per route (the ego straight / turning).

    ./run_roadpp_docker.sh --gpu none --lead_contrast -- --exp sumo_lead_l0 --machine dgx-jing
Writes <output_dir>/sync/<time>_lead_contrast/lead_contrast.md / .json.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import gzip
import json
import math
from pathlib import Path

import numpy as np

CTX_T = 4.0                 # s before the stop line (or inside the junction)
NEG_BEFORE, NEG_AFTER = 10, 20
EGO_F = ["ego_speed", "t_junction", "dist_junction", "a_req_stop", "a_req_turn", "turn_next", "turn_left",
         "turn_right", "must_yield", "in_junction"]
BOX_F = ["Z", "X", "absX", "lat_v", "closing", "ttc", "v_obj", "hw", "h", "bottom", "off", "loom", "lat", "in_lane",
         "dZ_1s", "dX_1s", "dh_1s"]
TRUTH_F = ["lead_speed", "lead_acc", "lead_yaw_1s", "lead_to_junction", "lead_in_junction", "lead_sig_left",
           "lead_sig_right", "lead_gap", "lead_turns"]
_W = {}


def _winit(cfg):
    _W.update(cfg)
    from src.exp_roadpp import prim_rules as pr
    pr._init(cfg["labels"], {}, [], "AV-Brake", 1.0, [], (), None, None, None, cfg["truth"], True)


def video_rows(path):
    """(rows (n, features), labels (n,), route ('straight' / 'turn' per row)) of one video."""
    from src.exp_roadpp import concept_loop as cl, prim_rules as pr
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, pr._G["labels"])
    lead_uid = f"{vid}-lead"
    if lead_uid not in agents:
        return None
    pr.add_headway(vid, T, agents)
    Q = pr.world_q(vid, T)
    q = lambda n: Q[:, cl.QUANT.index(n)]
    wpath = Path(_W["dataset"]) / "meta" / "world" / f"{vid}.json.gz"
    with gzip.open(wpath, "rt") as fh:
        world = json.load(fh)
    r = agents[lead_uid]
    box = r["box"]
    aq = pr.agent_quantities(box)
    dq = r.get("dq", {})
    nan = np.full(T, np.nan)
    get = lambda d, k: np.asarray(d.get(k, nan), float)
    Z, X, h = get(dq, "Z"), get(dq, "X"), aq["h"]
    d1 = lambda x: np.r_[np.full(10, np.nan), x[10:] - x[:-10]] if T > 10 else np.full(T, np.nan)
    with np.errstate(invalid="ignore"):
        must = (q("jc_allway") > 0.5) | ((q("jc_priority") > 0.5) & (q("ego_main_road") < 0.5)) | (q("tl_red") > 0.5)
    ego_cols = {"ego_speed": q("speed"), "t_junction": q("t_junction"), "dist_junction": q("to_junction"),
                "a_req_stop": q("a_req_stop"), "a_req_turn": q("a_req_turn"), "turn_next": q("ego_turn_next"),
                "turn_left": (q("ego_turn_deg") > 45).astype(float), "turn_right": (q("ego_turn_deg") < -45).astype(float),
                "must_yield": must.astype(float), "in_junction": q("in_junction")}
    box_cols = {"Z": Z, "X": X, "absX": np.abs(X), "lat_v": get(dq, "lat_v"), "closing": get(dq, "closing"),
                "ttc": np.minimum(get(dq, "ttc"), 30.0), "v_obj": get(dq, "v_obj"), "hw": get(dq, "hw"), "h": h,
                "bottom": box[:, 3], "off": aq["off"], "loom": aq["loom"], "lat": aq["lat"], "in_lane": get(dq, "in_lane"),
                "dZ_1s": d1(Z), "dX_1s": d1(X), "dh_1s": d1(h)}
    tr = {k: np.full(T, np.nan) for k in TRUTH_F}
    roads = [fr["veh"]["lead"]["road"] for fr in world if "lead" in fr["veh"]]
    outs = [rd for rd in roads if rd.startswith("C2")]
    ins = [rd for rd in roads if rd.endswith("2C")]
    turns = float(bool(outs and ins) and cl_opposite(ins[0][:-2]) != outs[-1][2:])
    for t, fr in enumerate(world[:T]):
        v = fr["veh"].get("lead")
        if v is None:
            continue
        e = fr["veh"].get("ego")
        tr["lead_speed"][t], tr["lead_acc"][t] = v["speed"], v.get("acc", np.nan)
        if t >= 10 and "lead" in world[t - 10]["veh"]:
            tr["lead_yaw_1s"][t] = abs(((v["angle"] - world[t - 10]["veh"]["lead"]["angle"] + 180) % 360) - 180)
        rd = v.get("road", "")
        tr["lead_to_junction"][t] = (v["lane_len"] - v["lane_pos"]) if rd.endswith("2C") else \
            (0.0 if rd.startswith(":") else (-v["lane_pos"] if rd.startswith("C2") else np.nan))
        tr["lead_in_junction"][t] = float(rd.startswith(":"))
        sig = int(v.get("signals", 0))
        tr["lead_sig_left"][t], tr["lead_sig_right"][t] = float(bool(sig & 2)), float(bool(sig & 1))
        if e is not None:
            tr["lead_gap"][t] = math.hypot(v["x"] - e["x"], v["y"] - e["y"])
        tr["lead_turns"][t] = turns
    onsets = pr.head_onsets(ego, "AV-Brake", T)
    active = np.array(["AV-Brake" in ego[t] for t in range(T)])
    present = ~np.isnan(box[:, 3])
    with np.errstate(invalid="ignore"):
        ctx = present & ~active & (q("speed") > 1.0) & ((q("t_junction") < CTX_T) | (q("in_junction") > 0.5))
    y = np.zeros(T, bool)
    near = np.zeros(T, bool)
    W = _W["window"]
    for o in onsets:
        y[max(0, o - W):o] = True
        near[max(0, o - NEG_AFTER):min(T, o + NEG_BEFORE + 1)] = True
    keep = ctx & (y | ~near)
    idx = np.nonzero(keep)[0]
    if not len(idx):
        return None
    cols = [ego_cols[k] for k in EGO_F] + [box_cols[k] for k in BOX_F] + [tr[k] for k in TRUTH_F]
    F = np.stack(cols, axis=1)[idx].astype(np.float32)
    route = np.where(np.nan_to_num(ego_cols["turn_next"][idx]) > 0.5, "turn", "straight")
    return vid, F, y[idx], route


OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def cl_opposite(arm):
    return OPP.get(arm, arm)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    m = np.isfinite(s)
    if m.sum() < 20 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


def main():
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.tree import DecisionTreeClassifier, export_text

    from src.exp_roadpp import concept_loop, config, prim_rules as pr, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--lc_window", type=int, default=5, help="frames ahead: an onset in them = brake")
    parser.add_argument("--lc_workers", type=int, default=12)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    dataset = Path(args.dataset_path)
    labels = json.loads((dataset / "gt" / "label.json").read_text())
    split = pr.load_split(args.output_dir, dataset)
    truth = {"world_dir": str(dataset / "meta" / "world"), "dataset": str(dataset), "cands": [],
             "cache_dir": str(args.output_dir.parent / "concept_truth_cache" / concept_loop.VERSION / args.exp)}
    Path(truth["cache_dir"]).mkdir(parents=True, exist_ok=True)
    cfg = {"labels": labels, "truth": truth, "dataset": str(dataset), "window": args.lc_window}
    names = EGO_F + BOX_F + TRUTH_F
    data = {}
    with ProcessPoolExecutor(args.lc_workers, initializer=_winit, initargs=(cfg,)) as ex:
        for s in ("train", "test"):
            paths = [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split[s])]
            parts = [p for p in ex.map(video_rows, paths, chunksize=4) if p is not None]
            data[s] = (np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                       np.concatenate([p[3] for p in parts]))
            print(f"[LC] {s}: {len(parts)} videos with a lead, {len(data[s][1])} rows, {int(data[s][1].sum())} brake",
                  flush=True)
    Xtr, ytr, rtr = data["train"]
    Xte, yte, rte = data["test"]
    md = [f"# Brake vs no brake with a lead vehicle ({args.exp}, AV-Brake, onset within {args.lc_window} frames)", "",
          f"Context: the ego moves and does not brake, <= {CTX_T:g} s before the stop line or in the junction, the lead "
          f"visible. Train {len(ytr)} rows ({int(ytr.sum())} brake), test {len(yte)} rows ({int(yte.sum())} brake).", ""]
    out = {"names": names, "features": {}, "models": {}}
    # 1. single features
    md += ["## Single features: AUC (test; > 0.5: higher in brake rows) and medians (train)", "",
           "| group | feature | AUC test | median brake | median no brake | n/a share |", "|---|---|---|---|---|---|"]
    rows_ = []
    for j, n in enumerate(names):
        g = "ego" if n in EGO_F else "box" if n in BOX_F else "truth"
        a = auc(yte, Xte[:, j])
        mb = float(np.nanmedian(Xtr[ytr, j])) if np.isfinite(Xtr[ytr, j]).any() else float("nan")
        mn = float(np.nanmedian(Xtr[~ytr, j])) if np.isfinite(Xtr[~ytr, j]).any() else float("nan")
        rows_.append((g, n, a, mb, mn, float(np.isnan(Xte[:, j]).mean())))
        out["features"][n] = {"group": g, "auc": a, "median_brake": mb, "median_no": mn}
    for g, n, a, mb, mn, na in sorted(rows_, key=lambda x: -abs((x[2] if x[2] == x[2] else 0.5) - 0.5)):
        md.append(f"| {g} | {n} | {a:.3f} | {mb:.3g} | {mn:.3g} | {na:.2f} |")
    md.append("")
    # 2. models per feature group
    sets = {"ego": EGO_F, "ego + box": EGO_F + BOX_F, "ego + truth": EGO_F + TRUTH_F, "all": names,
            "box only": BOX_F}

    def fit_eval(cols, Xa, ya, Xb, yb):
        ix = [names.index(c) for c in cols]
        A, B = Xa[:, ix], Xb[:, ix]
        res = {}
        if len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
            return res
        g = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(A, ya)
        pg = g.predict_proba(B)[:, 1]
        med = np.nanmedian(A, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        fill = lambda M: np.where(np.isfinite(M), M, med)
        mu, sd = fill(A).mean(0), fill(A).std(0) + 1e-6
        lr = LogisticRegression(max_iter=2000, C=1.0).fit((fill(A) - mu) / sd, ya)
        pl = lr.predict_proba((fill(B) - mu) / sd)[:, 1]
        res = {"gbm_auc": float(roc_auc_score(yb, pg)), "gbm_ap": float(average_precision_score(yb, pg)),
               "lr_auc": float(roc_auc_score(yb, pl)), "lr_ap": float(average_precision_score(yb, pl))}
        return res
    md += ["## Models (train -> test): which features separate brake from no brake", "",
           "| features | route | GBM AUC | GBM AP | logistic AUC | logistic AP | test rows (brake) |",
           "|---|---|---|---|---|---|---|"]
    for sname, cols in sets.items():
        for route in ("all", "straight", "turn"):
            ma = np.ones(len(ytr), bool) if route == "all" else rtr == route
            mb_ = np.ones(len(yte), bool) if route == "all" else rte == route
            r_ = fit_eval(cols, Xtr[ma], ytr[ma], Xte[mb_], yte[mb_])
            out["models"][f"{sname}|{route}"] = r_
            if r_:
                md.append(f"| {sname} | {route} | {r_['gbm_auc']:.3f} | {r_['gbm_ap']:.3f} | {r_['lr_auc']:.3f} | "
                          f"{r_['lr_ap']:.3f} | {int(mb_.sum())} ({int(yte[mb_].sum())}) |")
    md += ["", f"Base rate (test): {yte.mean():.3f}. AP = average precision.", ""]
    # 3. a readable tree on ego + box
    for route in ("all", "straight"):
        ma = np.ones(len(ytr), bool) if route == "all" else rtr == route
        mb_ = np.ones(len(yte), bool) if route == "all" else rte == route
        cols = EGO_F + BOX_F
        ix = [names.index(c) for c in cols]
        A = np.nan_to_num(Xtr[ma][:, ix], nan=-999.0)
        B = np.nan_to_num(Xte[mb_][:, ix], nan=-999.0)
        if len(np.unique(ytr[ma])) < 2:
            continue
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, class_weight="balanced", random_state=0)
        tree.fit(A, ytr[ma])
        pt = tree.predict_proba(B)[:, 1]
        a_ = roc_auc_score(yte[mb_], pt) if len(np.unique(yte[mb_])) > 1 else float("nan")
        md += [f"## Depth-3 tree on ego + box ({route}; test AUC {a_:.3f}; n/a = -999)", "", "```",
               export_text(tree, feature_names=cols, show_weights=True, decimals=2), "```", ""]
    rep = config.sync_dir(args, "lead_contrast")
    (rep / "lead_contrast.md").write_text("\n".join(md) + "\n")
    with open(rep / "lead_contrast.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n".join(md))
    print(f"[LC] {rep}/lead_contrast.md")


if __name__ == "__main__":
    main()
