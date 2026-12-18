"""Semantic state detectors for ROAD++ agents (2026-12-17, the user: the sensor signals are noisy and the samples
few; rules over noisy signal changes do not generalise - first detect STATES from the signals, then learn rules over
the states and their order, e.g. "a car in the left arm turns left -> moves away"; the rules then read at the
semantic level and are robust to the signal noise).

Layer 1 (this module): per agent group (veh / ped / cyc) and annotated agent label (action or location: TurLft,
Jun, OutgoLane, ...) a gradient-boosted classifier on the agent's box-track features (`concept_lag.track_features`,
the same inputs at train and test time; tier B - perception only), trained on the train videos; the labels are
training targets only (later: unsupervised states / predicate invention instead of labels). Train videos get
out-of-fold predictions (--folds, by video), val / test the full model. Denoising: hysteresis (on at the val-F1
threshold, off below --off x it) and runs shorter than --min_len frames removed: a state is a stable segment, not a
flickering signal. A label is kept as a state if it has >= --min_pos train frames and its detector is informative on
val (AUC >= --min_auc). Layer 2 (prim_rules --pr_states <spec.json>): the states become agent labels "st_<label>"
(the head's own label excluded) and, with --pr_st_order, "ever:st_X" / "seq:st_A->st_B" atoms over the last 8 s.

    docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \\
      python -m src.exp_roadpp.state_detect --split /storage-01/ml-jsha/CauVid_output/roadpp/full/meta/split_211_f0.json
Writes <out>/spec.json, models.pkl, report.md (+ a copy of the report in <sync>/<time>_state_detect/).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
os.environ.setdefault("PR_MIN_BOX_H", "0.03")          # = the runs' --pr_min_box_h (the same agents and labels)
import argparse
import json
import pickle
import shutil
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VERSION = "s2"     # s2: + the agent's 3D motion / orientation, the ego's motion, the neighbours, causal 1 s / 3 s context
OWN3D = ("Z", "X", "closing", "lat_v", "v_obj", "acc3", "yaw")     # r["dq"] (prim_rules add_headway / add_wod3d)
CTX_WINS = (10, 30)                                                # frames: the causal context windows


def _roll_mean(x, w):
    """Causal nan-aware mean of the last w frames (T,) -> (T,). Pure."""
    v = np.where(np.isfinite(x), x, 0.0)
    c = np.isfinite(x).astype(float)
    cv, cc = np.concatenate([[0.0], np.cumsum(v)]), np.concatenate([[0.0], np.cumsum(c)])
    t = np.arange(1, len(x) + 1)
    lo = np.maximum(t - w, 0)
    n = cc[t] - cc[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cv[t] - cv[lo]) / np.maximum(n, 1), np.nan)


def _lag(x, w):
    out = np.full(len(x), np.nan)
    if len(x) > w:
        out[w:] = x[:-w]
    return out


def state_features(T, agents, ego3, base):
    """(s2) {uid: (group, (T, F))}: base = concept_lag's box-track features {uid: (group, F)} (column 3 = box height,
    nan: absent), then per agent its 3D quantities (r["dq"]: forward Z, lateral X, closing, lateral speed, own speed,
    acceleration, yaw rate; sin / cos of the heading relative to the ego), the ego's speed / acceleration / yaw rate
    (ego3: Waymo odometry, nan without), the neighbours (other road users present: count within 10 / 20 m, moving
    share, the nearest one's relative position, speed and heading difference, the share stopped; the nearest vehicle
    ahead of it in its lateral band: gap and speed difference), and for the main signals the causal means over the
    last 1 s / 3 s and their change against 1 s / 3 s ago. Pure given its inputs."""
    us = [u for u in base if base[u][0] in ("veh", "ped", "cyc")]
    nan = np.full(T, np.nan)
    if ego3 is not None and len(ego3) == T:
        E = [np.asarray(ego3[:, k], float) for k in range(min(3, ego3.shape[1]))]
        E += [nan] * (3 - len(E))
    else:
        E = [nan, nan, nan]
    dq = {u: agents[u].get("dq", {}) for u in us}
    Z = np.array([dq[u].get("Z", nan) for u in us]) if us else np.zeros((0, T))
    X = np.array([dq[u].get("X", nan) for u in us]) if us else np.zeros((0, T))
    V = np.array([dq[u].get("v_obj", nan) for u in us]) if us else np.zeros((0, T))
    H = np.array([dq[u].get("rel_hd", nan) for u in us]) if us else np.zeros((0, T))
    G = np.array([base[u][0] == "veh" for u in us])
    out = {}
    for i, u in enumerate(us):
        g, F0 = base[u]
        q = dq[u]
        own = [np.asarray(q.get(k, nan), float) for k in OWN3D]
        hd = np.asarray(q.get("rel_hd", nan), float)
        own += [np.sin(hd), np.cos(hd)]
        with np.errstate(invalid="ignore"):
            dZ, dX = Z - Z[i], X - X[i]
            d = np.sqrt(dZ ** 2 + dX ** 2)
            d[i] = np.nan
            ok = np.isfinite(d)
            nb = [np.sum(ok & (d < 10), 0).astype(float), np.sum(ok & (d < 20), 0).astype(float),
                  np.where(ok.any(0), np.sum(ok & (V > 1.0), 0) / np.maximum(ok.sum(0), 1), np.nan),
                  np.where(ok.any(0), np.sum(ok & (V < 0.5), 0) / np.maximum(ok.sum(0), 1), np.nan)]
            dd = np.where(ok, d, np.inf)
            j = np.argmin(dd, 0) if len(us) > 1 else np.zeros(T, int)
            has = np.isfinite(dd[j, np.arange(T)]) if len(us) > 1 else np.zeros(T, bool)
            pick = lambda M: np.where(has, M[j, np.arange(T)], np.nan) if len(us) > 1 else nan
            nb += [pick(dZ), pick(dX), pick(V) - V[i], np.cos(pick(H) - H[i])]
            band = ok & G[:, None] & (np.abs(dX) < 1.8) & (dZ > 0)            # a vehicle ahead of it in its band
            gz = np.where(band, dZ, np.inf)
            k = np.argmin(gz, 0) if len(us) > 1 else np.zeros(T, int)
            hb = np.isfinite(gz[k, np.arange(T)]) if len(us) > 1 else np.zeros(T, bool)
            nb += [np.where(hb, gz[k, np.arange(T)], np.nan),
                   np.where(hb, V[k, np.arange(T)] - V[i], np.nan) if len(us) > 1 else nan]
        main = own[:7] + E + [F0[:, 3]]                       # the signals with a temporal context
        ctx = []
        for x in main:
            for w in CTX_WINS:
                m = _roll_mean(x, w)
                ctx += [m, x - _lag(x, w)]
        F = np.column_stack([F0] + own + E + nb + ctx).astype(np.float32)
        F[np.isnan(F0[:, 3])] = np.nan
        out[u] = (g, F)
    return out


def smooth(p, on, off, min_len):
    """(T,) probabilities (nan: agent absent) -> (T,) bool: hysteresis (enter at >= on, stay while >= off), then runs
    shorter than min_len frames dropped. Pure."""
    T = len(p)
    out = np.zeros(T, bool)
    st = False
    for t in range(T):
        v = p[t]
        if np.isnan(v):
            st = False
        elif st:
            st = v >= off
        else:
            st = v >= on
        out[t] = st
    if min_len > 1:
        t = 0
        while t < T:
            if out[t]:
                s = t
                while t < T and out[t]:
                    t += 1
                if t - s < min_len:
                    out[s:t] = False
            else:
                t += 1
    return out


def video_rows(args_):
    """(vid, {uid: (group, features (T, F), {label: (T,) bool})}) of one video."""
    path, labels = args_
    from src.exp_roadpp import concept_lag as cl, prim_rules as pr
    data = json.loads(Path(path).read_text())["data"]
    T, agents, _ego = pr.parse_video(data, labels)
    vid = Path(path).name[:-len("_gt.json")]
    pr._G.pop("w3_ego", None)
    pr.add_headway(vid, T, agents)                 # r["dq"] (+ Waymo 3D with PR_WOD3D) and the ego's kinematics
    feats = state_features(T, agents, pr._G.get("w3_ego"), cl.video_features(agents, T)[0])
    nan = np.full(T, np.nan)
    pos = {u: (np.asarray(agents[u].get("dq", {}).get("Z", nan), float),
               np.asarray(agents[u].get("dq", {}).get("X", nan), float)) for u in feats}
    return vid, T, {u: (g, F.astype(np.float32), {k: v for k, v in agents[u]["lab"].items()})
                    for u, (g, F) in feats.items()}, pos


def collect(paths, labels, workers, stride):
    """Rows of the videos: per group (X, {label: y}, video index, uid per row) at every stride-th present frame,
    and the raw per-video records."""
    recs = {}
    with ProcessPoolExecutor(workers) as ex:
        for vid, T, ag, pos in ex.map(video_rows, [(p, labels) for p in paths], chunksize=4):
            recs[vid] = (T, ag, pos)
    return recs


def rows_of(recs, vids, group, stride):
    X, Y, V = [], [], []
    labs = set()
    for vid in vids:
        T, ag = recs[vid][:2]
        for u, (g, F, lab) in ag.items():
            if g != group:
                continue
            ok = ~np.isnan(F[:, 3])
            ok[np.arange(T) % stride != 0] = False
            if not ok.any():
                continue
            X.append(F[ok])
            Y.append({k: v[ok] for k, v in lab.items()})
            V += [vid] * int(ok.sum())
            labs |= set(lab)
    if not X:
        return None
    n = sum(len(x) for x in X)
    Ys = {}
    for k in labs:
        Ys[k] = np.concatenate([y.get(k, np.zeros(len(x), bool)) for x, y in zip(X, Y)])
    return np.concatenate(X), Ys, np.array(V), n


def fit(X, y, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, random_state=seed)
    return m.fit(X, y.astype(int))


def proba(m, X):
    out = np.full(len(X), np.nan)
    ok = ~np.isnan(X[:, 3])
    if ok.any():
        out[ok] = m.predict_proba(X[ok])[:, 1]
    return out


def f1_best(p, y):
    """(threshold, F1) maximising F1 of p >= thr. Pure."""
    o = np.argsort(-p)
    ps, ys = p[o], y[o].astype(int)
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    prec, rec = tp / k, tp / max(ys.sum(), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1))
    return float(ps[i]), float(f1[i])


def seg_eval(recs, vids, group, label, model_of, on, off, min_len):
    """Frame precision / recall of the smoothed state on every present frame of the videos, and the mean number of
    state segments per agent with the label vs the label's own segments (flicker)."""
    tp = fp = fn = 0
    n_seg = n_lab = 0
    for vid in vids:
        T, ag = recs[vid][:2]
        m = model_of(vid)
        for u, (g, F, lab) in ag.items():
            if g != group:
                continue
            s = smooth(proba(m, F), on, off, min_len)
            y = lab.get(label, np.zeros(T, bool))
            ok = ~np.isnan(F[:, 3])
            tp += int((s & y & ok).sum())
            fp += int((s & ~y & ok).sum())
            fn += int((~s & y & ok).sum())
            if y.any():
                n_seg += int(np.sum(np.diff(np.r_[0, s.astype(int)]) == 1))
                n_lab += int(np.sum(np.diff(np.r_[0, y.astype(int)]) == 1))
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "segments_per_label_segment": n_seg / max(n_lab, 1)}


R2_EXCL = "Stop,Brake,MovAway,MovTow,TurLft,TurRht,Xing,Mov,Wait2X"   # the agent heads' own labels: no context
# (a round-2 state built on e.g. the MovAway detector would carry that head's label into the MovAway rules)


def ctx_features(T, groups, F, P1, Z, X, ctx):
    """(spiral, round 2) {u: (T, K + C)}: the round-1 features F plus, per context state (key, group) of ctx (the
    reliable round-1 states), the agent's own probability and its causal 1 s / 3 s means (own group only), and over
    the other agents of the state's group: the mean probability within 20 m, the nearest one's, and the one ahead of
    it in its lateral band. P1 {u: {key: (T,) probability}}; Z / X {u: (T,)} forward / lateral position. Pure."""
    us = list(groups)
    nan = np.full(T, np.nan)
    ar = np.arange(T)
    Zm = np.array([Z[u] for u in us]) if us else np.zeros((0, T))
    Xm = np.array([X[u] for u in us]) if us else np.zeros((0, T))
    out = {}
    for i, u in enumerate(us):
        cols = []
        for k, g in ctx:
            if g == groups[u]:
                p = P1.get(u, {}).get(k, nan)
                cols += [p, _roll_mean(p, 10), _roll_mean(p, 30)]
        with np.errstate(invalid="ignore"):
            dZ, dX = Zm - Zm[i], Xm - Xm[i]
            d = np.sqrt(dZ ** 2 + dX ** 2)
            for k, g in ctx:
                idx = [j for j, v in enumerate(us) if groups[v] == g and j != i]
                if not idx:
                    cols += [nan, nan, nan]
                    continue
                Pm = np.array([P1.get(us[j], {}).get(k, nan) for j in idx])
                dd = d[idx]
                ok = np.isfinite(dd) & (dd < 20) & np.isfinite(Pm)
                cols.append(np.where(ok.any(0), np.where(ok, Pm, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan))
                di = np.where(np.isfinite(dd) & np.isfinite(Pm), dd, np.inf)
                jn = np.argmin(di, 0)
                cols.append(np.where(np.isfinite(di[jn, ar]), Pm[jn, ar], np.nan))
                gz = np.where(np.isfinite(Pm) & (np.abs(dX[idx]) < 1.8) & (dZ[idx] > 0), dZ[idx], np.inf)
                jb = np.argmin(gz, 0)
                cols.append(np.where(np.isfinite(gz[jb, ar]), Pm[jb, ar], np.nan))
        F2 = np.column_stack([F[u]] + cols).astype(np.float32) if cols else F[u]
        F2[np.isnan(F[u][:, 3])] = np.nan
        out[u] = F2
    return out


def probs_of(models, groups, F, T, k):
    """{u: {key: (T,) probability}} of the models (key -> model dict) on the features F {u: (T, K)}; k = the
    train fold of the video (out-of-fold model) or None (full model). Batched per model."""
    res = {}
    for key, m in models:
        us = [u for u in F if groups[u] == m["group"]]
        if not us:
            continue
        P = proba(m["full"] if k is None else m["folds"][k], np.concatenate([F[u] for u in us]))
        for i, u in enumerate(us):
            res.setdefault(u, {})[key] = P[i * T:(i + 1) * T]
    return res


def spiral_inputs(T, groups, F, Z, X, M, k):
    """(P1, F2): the round-1 probabilities of the context states and of the final round-1 states, and the round-2
    features (None without round-2 models)."""
    r1 = list((M.get("r1") or {}).items()) + [(kk, m) for kk, m in M["models"].items()
                                               if m.get("round", 1) == 1 and kk not in (M.get("r1") or {})]
    P1 = probs_of(r1, groups, F, T, k)
    if not any(m.get("round", 1) == 2 for m in M["models"].values()):
        return P1, None
    return P1, ctx_features(T, groups, F, P1, Z, X, M["ctx"])


def predict_states(T, agents, ego3, base, M, k, excl=()):
    """{u: {st_name: (T,) bool}}: every final state of M (models.pkl) on one video, round 2 on the round-1 context;
    the names in excl left out. Used by prim_rules (--pr_states)."""
    feats = state_features(T, agents, ego3, base)
    groups = {u: g for u, (g, _F) in feats.items()}
    F = {u: Fu for u, (_g, Fu) in feats.items()}
    nan = np.full(T, np.nan)
    Z = {u: np.asarray(agents[u].get("dq", {}).get("Z", nan), float) for u in F}
    X = {u: np.asarray(agents[u].get("dq", {}).get("X", nan), float) for u in F}
    P1, F2 = spiral_inputs(T, groups, F, Z, X, M, k)
    P2 = probs_of([(kk, m) for kk, m in M["models"].items() if m.get("round", 1) == 2], groups, F2, T, k) \
        if F2 is not None else {}
    out = {}
    for kk, m in M["models"].items():
        if m["name"] in excl:
            continue
        src = P2 if m.get("round", 1) == 2 else P1
        for u in F:
            p = src.get(u, {}).get(kk)
            if p is not None:
                out.setdefault(u, {})[m["name"]] = smooth(p, m["on"], m["off"], m["min_len"])
    return out


def train_one(g, lab, tr, va, recs, sv, fold_of, a, rnd):
    """One state detector: (model dict or None, report row). tr / va = rows_of(...) of the round's features."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    Xt, Yt, Vt, nt = tr
    Xv, Yv, _Vv, _nv = va
    fv = np.array([fold_of[v] for v in Vt])
    npos = int(Yt[lab].sum())
    t1 = time.time()
    full = fit(Xt, Yt[lab])
    pv = proba(full, Xv)
    okv = ~np.isnan(pv)
    auc = float(roc_auc_score(Yv[lab][okv], pv[okv]))
    apv = float(average_precision_score(Yv[lab][okv], pv[okv]))
    base = float(Yv[lab][okv].mean())
    row = {"group": g, "label": lab, "round": rnd, "train_pos_rows": npos, "train_rows": nt,
           "val_auc": round(auc, 3), "val_ap": round(apv, 3), "val_base": round(base, 3)}
    if auc < a.min_auc:
        row["kept"] = False
        return None, row
    on, f1 = f1_best(pv[okv], Yv[lab][okv])
    folds = [fit(Xt[fv != k], Yt[lab][fv != k], seed=k + 1) for k in range(a.folds)]
    m = {"group": g, "label": lab, "name": f"st_{lab}", "on": on, "off": on * a.off, "min_len": a.min_len,
         "full": full, "folds": folds, "round": rnd}
    mo = lambda vid: (m["folds"][fold_of[vid]] if vid in fold_of else m["full"])
    row.update(kept=True, on=round(on, 3), val_f1_raw=round(f1, 3),
               val_smoothed=seg_eval(recs, sv["val"], g, lab, mo, on, on * a.off, a.min_len),
               test_smoothed=seg_eval(recs, sv["test"], g, lab, mo, on, on * a.off, a.min_len),
               train_oof_smoothed=seg_eval(recs, sv["train"], g, lab, mo, on, on * a.off, a.min_len),
               time_s=round(time.time() - t1, 1))
    return m, row


def _say(m, row):
    if not row.get("kept"):
        print(f"[states] r{row['round']} {row['group']}:{row['label']} AUC {row['val_auc']:.3f}: not kept", flush=True)
        return
    ts, vs = row["test_smoothed"], row["val_smoothed"]
    print(f"[states] r{row['round']} {row['group']}:{row['label']}: val AUC {row['val_auc']:.3f} AP {row['val_ap']:.3f} "
          f"(base {row['val_base']:.3f}), val F1 {vs['f1']:.2f}; smoothed test P {ts['precision']:.2f} R "
          f"{ts['recall']:.2f} F1 {ts['f1']:.2f}, segments per label segment {ts['segments_per_label_segment']:.2f}; "
          f"{row['time_s']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--split", required=True, help="split json {splits: {train, val, test}} (prim_rules' split file)")
    ap.add_argument("--out", default="", help="default: <dataset>/state_detect/<split stem>_<VERSION>")
    ap.add_argument("--sync", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync")
    ap.add_argument("--groups", default="veh,ped,cyc")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2, help="training rows: every stride-th present frame")
    ap.add_argument("--min_pos", type=int, default=500, help="train positive rows of a label at least")
    ap.add_argument("--min_auc", type=float, default=0.75, help="val AUC of a kept state detector at least")
    ap.add_argument("--off", type=float, default=0.6, help="hysteresis: leave the state below off x the on threshold")
    ap.add_argument("--min_len", type=int, default=5, help="frames: shorter state runs are dropped")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--labels", default="", help="comma list: train only these labels (e.g. TurLft,TurRht; a check)")
    ap.add_argument("--wod3d", default="/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c",
                    help="the Waymo 3D quantities (= the runs' --pr_wod3d); '' = box estimates only")
    ap.add_argument("--videos", type=int, default=0, help="debug: at most this many videos per split")
    ap.add_argument("--rounds", type=int, default=1,
                    help="2: spiral - the reliable round-1 states (val F1 >= --ctx_min_f1, not an agent head's label) "
                         "of the agent and its neighbours become inputs of a second round for the weaker states")
    ap.add_argument("--ctx_min_f1", type=float, default=0.7, help="val F1 (smoothed) of a context state at least")
    ap.add_argument("--ctx_exclude", default=R2_EXCL, help="labels never used as context (the agent heads')")
    ap.add_argument("--r2_labels", default="", help="round-2 targets (default: the kept states below --ctx_min_f1)")
    a = ap.parse_args()
    os.environ["PR_WOD3D"] = a.wod3d               # (before prim_rules is imported by the workers)
    os.environ["PR_HEADING"] = "True"
    t0 = time.time()
    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    split = json.loads(Path(a.split).read_text())["splits"]
    sv = {s: [v for v in sorted(split[s]) if (ds / "gt" / f"{v}_gt.json").exists()][:a.videos or None]
          for s in ("train", "val", "test")}
    out = Path(a.out or ds / "state_detect" / f"{Path(a.split).stem}_{VERSION}{'r2' if a.rounds >= 2 else ''}")
    out.mkdir(parents=True, exist_ok=True)
    recs = collect([str(ds / "gt" / f"{v}_gt.json") for s in sv for v in sv[s]], labels, a.workers, a.stride)
    print(f"[states] {sum(len(v) for v in sv.values())} videos loaded ({time.time() - t0:.0f} s)", flush=True)
    fold_of = {v: zlib.crc32(v.encode()) % a.folds for v in sv["train"]}
    models, report = {}, []
    for g in a.groups.split(","):
        tr = rows_of(recs, sv["train"], g, a.stride)
        va = rows_of(recs, sv["val"], g, 1)
        if tr is None or va is None:
            continue
        for lab in sorted(tr[1], key=lambda k: -int(tr[1][k].sum())):
            if a.labels and lab not in a.labels.split(","):
                continue
            if int(tr[1][lab].sum()) < a.min_pos or lab not in va[1] or va[1][lab].sum() < 20:
                continue
            m, row = train_one(g, lab, tr, va, recs, sv, fold_of, a, 1)
            report.append(row)
            _say(m, row)
            if m is not None:
                models[f"{g}|{lab}"] = m
    rowmap = {f"{r['group']}|{r['label']}": r for r in report if r.get("kept")}
    ctx, r1_ctx = [], {}
    if a.rounds >= 2:               # (2026-12-18, the user) spiral: round 2 on the reliable round-1 states
        excl = set(x for x in a.ctx_exclude.split(",") if x)
        ctx = [(k, m["group"]) for k, m in models.items()
               if m["label"] not in excl and rowmap[k]["val_smoothed"]["f1"] >= a.ctx_min_f1]
        r1_ctx = {k: models[k] for k, _g in ctx}
        tg = [k for k, r in rowmap.items() if (k.split("|", 1)[1] in a.r2_labels.split(",") if a.r2_labels
                                              else r["val_smoothed"]["f1"] < a.ctx_min_f1)]
        print(f"[states] round 2: context {[k for k, _g in ctx]}; targets {tg}", flush=True)
        if ctx and tg:
            M1 = {"models": {k: m for k, m in models.items()}, "r1": r1_ctx, "ctx": ctx}
            recs2 = {}
            for vid, (T, ag, pos) in recs.items():
                groups = {u: x[0] for u, x in ag.items()}
                F = {u: x[1] for u, x in ag.items()}
                P1 = probs_of(list(r1_ctx.items()), groups, F, T, fold_of.get(vid))
                F2 = ctx_features(T, groups, F, P1, {u: pos[u][0] for u in F}, {u: pos[u][1] for u in F}, ctx)
                recs2[vid] = (T, {u: (ag[u][0], F2[u], ag[u][2]) for u in ag}, pos)
            for g in a.groups.split(","):
                keys = [k for k in tg if k.startswith(g + "|")]
                if not keys:
                    continue
                tr = rows_of(recs2, sv["train"], g, a.stride)
                va = rows_of(recs2, sv["val"], g, 1)
                for k in keys:
                    lab = k.split("|", 1)[1]
                    m2, row2 = train_one(g, lab, tr, va, recs2, sv, fold_of, a, 2)
                    _say(m2, row2)
                    better = m2 is not None and row2["val_smoothed"]["f1"] > rowmap[k]["val_smoothed"]["f1"]
                    row2["replaces_round1"] = bool(better)
                    report.append(row2)
                    if better:
                        models[k] = m2
                    print(f"[states] {k}: round 2 {'REPLACES' if better else 'does not beat'} round 1 (val F1 "
                          f"{rowmap[k]['val_smoothed']['f1']:.2f} -> "
                          f"{row2['val_smoothed']['f1'] if m2 is not None else float('nan'):.2f}; test F1 "
                          f"{rowmap[k]['test_smoothed']['f1']:.2f} -> "
                          f"{row2['test_smoothed']['f1'] if m2 is not None else float('nan'):.2f})", flush=True)
    final_rows = {}
    for r in report:
        if r.get("kept"):
            k = f"{r['group']}|{r['label']}"
            if k in models and models[k].get("round", 1) == r["round"]:
                final_rows[k] = r
    states = [{"group": r["group"], "label": r["label"], "val_auc": r["val_auc"], "val_ap": r["val_ap"],
               "round": r["round"], "name": f"st_{r['label']}"} for r in final_rows.values()]
    with open(out / "models.pkl", "wb") as fh:
        pickle.dump({"version": VERSION, "models": models, "fold_of": fold_of, "r1": r1_ctx, "ctx": ctx}, fh)
    spec = {"version": VERSION, "features": VERSION, "wod3d": a.wod3d, "models": str(out / "models.pkl"), "states": states, "split": a.split,
            "off": a.off, "min_len": a.min_len, "folds": a.folds, "rounds": a.rounds, "ctx": [k for k, _g in ctx]}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    md = [f"# State detectors ({VERSION}, split {Path(a.split).stem})", "",
          f"Features {VERSION}: box track + 3D motion / orientation + ego motion + neighbours + causal context; HGB per (group, label); train out-of-fold ({a.folds} folds by video), "
          f"hysteresis off = {a.off} x on, runs < {a.min_len} frames dropped. Kept: AUC >= {a.min_auc}.", "",
          "| state (round) | train pos rows | val AUC | val AP (base) | test P / R / F1 (smoothed) | segments per label seg. "
          "| train OOF F1 |", "|---|---|---|---|---|---|---|"]
    for r in report:
        if r.get("kept"):
            ts, to = r["test_smoothed"], r["train_oof_smoothed"]
            md.append(f"| {r['group']}:{r['label']} (r{r['round']}"
                      + (", final" if final_rows.get(f"{r['group']}|{r['label']}") is r else "")
                      + f") | {r['train_pos_rows']} | {r['val_auc']:.3f} | {r['val_ap']:.3f} "
                      f"({r['val_base']:.3f}) | {ts['precision']:.2f} / {ts['recall']:.2f} / {ts['f1']:.2f} | "
                      f"{ts['segments_per_label_segment']:.2f} | {to['f1']:.2f} |")
        else:
            md.append(f"| {r['group']}:{r['label']} (not kept) | {r['train_pos_rows']} | {r['val_auc']:.3f} | "
                      f"{r['val_ap']:.3f} ({r['val_base']:.3f}) | - | - | - |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    sd = Path(a.sync) / (time.strftime("%Y%m%d-%H%M%S") + "_state_detect")
    sd.mkdir(parents=True, exist_ok=True)
    for f in ("report.md", "report.json", "spec.json"):
        shutil.copy(out / f, sd / f)
    print(f"[states] {len(models)} states kept -> {out}/spec.json; {sd}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
