"""Which concept should become a sub-head? An automatic loop of predicate invention (2026-12-05, the user: the model
itself must realise which concept to learn as a head; not one head optimised by hand, a general method; minutes).

Per round (the same for any head --cp_head; nothing names the junction):
  1  head rules: prim_rules' search and val filter on the primitives + the predicates invented so far; the train
     onsets they miss = the residual (what the language lacks);
  2  candidate concepts, generated: SUMO world quantities of the ego's relations (`QUANT`: own speed / yaw rate /
     in a junction; to the junction stop line, the signal, the lead, the nearest vehicle, the nearest vehicle in the
     junction, the nearest pedestrian, the nearest pedestrian on a crossing: distance, time = distance / speed, counts;
     the lead's gap / time to collision / closing / speed; the signal's state) x thresholds at their deciles
     (teacher only, tier C; no world quantity is picked by hand for a head);
  3  scores (generic): common cause = the share of the residual cues' information on the head the concept explains
     (1 - sum I(c; y | z) / sum I(c; y), minus a shuffled z; `latent_cues`), relevance = 2 AUC - 1 of the concept on
     the residual rows, not a disguised head (dropped if P(head | concept) >= --cp_leak), learnable from the
     primitives (gradient-boosted on the atoms of strided frames, AUC on val frames; top --cp_top_learn only);
  4  the best concept becomes a sub-head: rules of the primitives for it on strided frames (positives grouped by
     their runs), val precision >= --cp_prec; up to --cp_inv_rules rules by greedy run cover -> the invented
     predicate "inv<r>:<concept>" = their OR, appended to the atoms; next round. Stops when a round adds fewer than
     --cp_min_gain covered train onsets.
Writes spec.json for `prim_rules --pr_inv` (the full evaluation: events, causes, GBM) and concept_loop.md / .json.

    ./run_roadpp_docker.sh --gpu none --concept_loop -- --exp sumo_ped_l1 --machine dgx-jing
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import gzip
import json
import math
import pickle
import time
import types
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

VERSION = "q7"       # ... q6 inside the junction; q7 the required deceleration (stop line, turn speed)
FPS = 10
QUANT = ["speed", "yaw_rate", "in_junction", "to_junction", "t_junction", "tl_dist", "t_tl", "tl_red", "tl_green",
         "lead_gap", "t_lead", "lead_ttc", "lead_closing", "lead_speed", "veh_near_d", "t_veh_near", "veh_n25",
         "veh_n50", "vinj_d", "t_vinj", "ped_near_d", "t_ped_near", "ped_n25", "ped_n50", "pcross_d", "t_pcross",
         "jc_tl", "jc_priority", "jc_allway", "ego_main_road",       # the junction's control, the ego on its main road
         "lead_before_stopline", "queue_n",     # on an incoming edge: the lead not yet in the junction; cars ahead in lane
         "ego_turn_deg", "ego_turn_next",       # the ego's turn at the junction (route; + left), before / in the junction
         "ped_exit_cross_n", "ped_entry_cross_n",   # pedestrians on the crossing of the exit / entry arm
         "t_since_stopline", "d_since_stopline",    # after the stop line (in the junction): s and m since crossing it
         "to_exit", "t_exit",                       # in the junction: m / s (at the current speed) to its exit
         "v_turn", "a_req_stop", "a_req_turn"]      # turn speed of the route; deceleration needed to stop at the line /
                                                    # to slow to the turn speed by the line (v^2 - v_t^2) / 2 d
DECILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# ---------------------------------------------------------------- world quantities (pure given the frames)
def turn_angle(spec, route):
    """Signed turn (deg, + left / counter-clockwise) of a route [<a>2C, C2<b>] through the single junction C of spec."""
    if not spec or not route or len(route) < 2 or "arms" not in spec:
        return float("nan")
    a, b = route[0][:-2] if route[0].endswith("2C") else None, route[1][2:] if route[1].startswith("C2") else None
    if a not in spec["arms"] or b not in spec["arms"]:
        return float("nan")
    h_in = spec["arms"][a]["angle"] + 180.0           # driving from arm a towards the centre
    h_out = spec["arms"][b]["angle"]                  # from the centre out along arm b
    return ((h_out - h_in + 180.0) % 360.0) - 180.0


TURN_LAT_ACC = 5.5          # m/s^2: SUMO's junctions.limit-turn-speed (the speed limit of a curved internal lane)


def turn_speed(world, turn):
    """The route's turn speed through the junction (map geometry): sqrt(TURN_LAT_ACC * R), R the median radius v / yaw
    rate of the ego's path on the junction's internal lanes; nan for a straight route or without such frames."""
    if turn != turn or abs(turn) <= 30.0:
        return float("nan")
    rs = []
    for t in range(1, len(world)):
        e, p = world[t]["veh"].get("ego"), world[t - 1]["veh"].get("ego")
        if e is None or p is None or not e.get("road", "").startswith(":C"):
            continue
        om = abs(math.radians(((e["angle"] - p["angle"] + 180.0) % 360.0) - 180.0)) * FPS
        if om > 0.05 and e["speed"] > 1.0:
            rs.append(e["speed"] / om)
    return float(math.sqrt(TURN_LAT_ACC * float(np.median(rs)))) if rs else float("nan")


def world_quantities(world, spec=None, route=None):
    """(T, len(QUANT)) float32 of the ego's relations per world frame (nan: n/a); spec: the video's map spec
    (meta/maps.json; single junction "C" at the origin: its control, the main road's arms, the arm angles) for the
    right-of-way quantities; route: the ego's route (meta/results ego_route) for its turn intent."""
    T = len(world)
    turn = turn_angle(spec, route)
    cross_t, cross_d, prev_in = None, 0.0, False       # the frame the ego crossed the stop line, m since
    v_turn = turn_speed(world, turn)
    arm_ang = None
    # the junction centre: SUMO shifts the network (netOffset), so not the origin - the mean position of everything on
    # the junction's internal lanes / crossings / walking areas over the clip
    cpts = [(a["x"], a["y"]) for fr in world for a in list(fr["veh"].values()) + list(fr["ped"].values())
            if a.get("road", "").startswith(":C")]
    cx0, cy0 = (float(np.mean([p[0] for p in cpts])), float(np.mean([p[1] for p in cpts]))) if cpts else (None, None)
    if spec and route and len(route) >= 2 and "arms" in spec and cx0 is not None:
        a_, b_ = route[0][:-2], route[1][2:]
        if a_ in spec["arms"] and b_ in spec["arms"]:
            arm_ang = (spec["arms"][b_]["angle"], spec["arms"][a_]["angle"])     # exit, entry
    out = np.full((T, len(QUANT)), np.nan, dtype=np.float32)
    qi = {q: i for i, q in enumerate(QUANT)}
    arm = None
    for t, fr in enumerate(world):
        e = fr["veh"].get("ego")
        if e is None:
            continue
        sp = e["speed"]
        tm = lambda d: d / max(sp, 0.5) if d == d else float("nan")
        r = {"speed": sp}
        if spec and "control" in spec:
            c = spec["control"]
            r.update(jc_tl=float(c == "traffic_light"), jc_priority=float(c == "priority"),
                     jc_allway=float(c == "allway_stop"))
            rd = e.get("road", "")
            if rd.endswith("2C"):
                arm = rd[:-2]               # the arm the ego approaches from (kept through the junction)
            if arm is not None and spec.get("main"):
                r["ego_main_road"] = float(arm in spec["main"])
        if t >= FPS and world[t - FPS]["veh"].get("ego"):
            r["yaw_rate"] = abs(((e["angle"] - world[t - FPS]["veh"]["ego"]["angle"] + 180.0) % 360.0) - 180.0)
        road = e.get("road", "")
        r["in_junction"] = float(road.startswith(":"))
        in_j = road.startswith(":C")
        if in_j and not prev_in:
            cross_t, cross_d = t, 0.0
        if in_j and cross_t is not None:
            cross_d += sp / FPS
            r["t_since_stopline"], r["d_since_stopline"] = (t - cross_t) / FPS, cross_d
            if e.get("lane_len") is not None and e.get("lane_pos") is not None:
                r["to_exit"] = max(e["lane_len"] - e["lane_pos"], 0.0)
                r["t_exit"] = tm(r["to_exit"])
        if not in_j:
            cross_t = None if not road.startswith("C2") else cross_t
        prev_in = in_j
        if road.endswith("2C"):
            r["to_junction"] = e["lane_len"] - e["lane_pos"]
            r["t_junction"] = tm(r["to_junction"])
            d_ = max(r["to_junction"], 0.5)
            r["a_req_stop"] = sp * sp / (2 * d_)
            if v_turn == v_turn:
                r["v_turn"] = v_turn
                r["a_req_turn"] = max(sp * sp - v_turn * v_turn, 0.0) / (2 * d_)
        tl = fr.get("tl")
        if tl:
            r["tl_dist"] = tl.get("dist", float("nan"))
            r["t_tl"] = tm(r["tl_dist"])
            st = tl.get("state", "")[:1]
            r["tl_red"] = float(st in ("r", "R", "y", "Y"))
            r["tl_green"] = float(st in ("g", "G"))
        else:
            r["tl_red"] = r["tl_green"] = 0.0
        d = lambda a: math.hypot(a["x"] - e["x"], a["y"] - e["y"])
        lead = None
        vd, vinj = [], []
        for vid, v in fr["veh"].items():
            if vid == "ego":
                continue
            dv = d(v)
            vd.append(dv)
            if v.get("road", "").startswith(":"):
                vinj.append(dv)
            if v.get("lane") == e.get("lane") and 0 < v["lane_pos"] - e["lane_pos"] <= 100:
                if lead is None or v["lane_pos"] < lead["lane_pos"]:
                    lead = v
        if turn == turn and (road.endswith("2C") or road.startswith(":")):     # before / in the junction
            r["ego_turn_deg"] = turn
            r["ego_turn_next"] = float(abs(turn) > 30.0)
        if arm_ang is not None:            # pedestrians on a crossing whose bearing from the centre is the exit / entry arm
            def bearing_n(ang):
                n_ = 0
                for p in fr["ped"].values():
                    rd = p.get("road", "")
                    if rd.startswith(":") and "_c" in rd and math.hypot(p["x"] - cx0, p["y"] - cy0) < 40:
                        db = abs(((math.degrees(math.atan2(p["y"] - cy0, p["x"] - cx0)) - ang + 180.0) % 360.0)
                                 - 180.0)
                        n_ += db < 35.0
                return float(n_)
            r["ped_exit_cross_n"], r["ped_entry_cross_n"] = bearing_n(arm_ang[0]), bearing_n(arm_ang[1])
        if road.endswith("2C"):            # the queue before the stop line in the ego's lane
            r["lead_before_stopline"] = float(lead is not None and lead.get("road") == road)
            r["queue_n"] = float(sum(1 for vid, v in fr["veh"].items() if vid != "ego" and v.get("lane") == e.get("lane")
                                     and v["lane_pos"] > e["lane_pos"]))
        if lead is not None:
            gap = lead["lane_pos"] - e["lane_pos"]
            cl = sp - lead["speed"]
            r.update(lead_gap=gap, t_lead=tm(gap), lead_ttc=gap / cl if cl > 0.1 else 30.0, lead_closing=cl,
                     lead_speed=lead["speed"])
        if vd:
            r.update(veh_near_d=min(vd), t_veh_near=tm(min(vd)))
        r.update(veh_n25=float(sum(x <= 25 for x in vd)), veh_n50=float(sum(x <= 50 for x in vd)))
        if vinj:
            r.update(vinj_d=min(vinj), t_vinj=tm(min(vinj)))
        pd_ = [d(p) for p in fr["ped"].values()]
        pc_ = [d(p) for p in fr["ped"].values() if p.get("road", "").startswith(":")]
        if pd_:
            r.update(ped_near_d=min(pd_), t_ped_near=tm(min(pd_)))
        r.update(ped_n25=float(sum(x <= 25 for x in pd_)), ped_n50=float(sum(x <= 50 for x in pd_)))
        if pc_:
            r.update(pcross_d=min(pc_), t_pcross=tm(min(pc_)))
        for k, v in r.items():
            out[t, qi[k]] = v
    return out


def candidates(Q, deciles=DECILES):
    """[(name, quantity index, op, cut)] concepts "q<c" / "q>c" at the deciles of the finite values of Q (rows, q)."""
    out = []
    for j, q in enumerate(QUANT):
        x = Q[:, j]
        x = x[np.isfinite(x)]
        if len(np.unique(x)) < 2:
            continue
        for c in sorted({float(f"{v:.2g}") for v in np.quantile(x, deciles)}):
            out += [(f"{q}<{c:g}", j, "<", c), (f"{q}>{c:g}", j, ">", c)]
    return out


def concept_mask(Q, cand):
    _n, j, op, c = cand
    with np.errstate(invalid="ignore"):
        return (Q[:, j] < c) if op == "<" else (Q[:, j] > c)


def runs_keys(vids, ts, z, stride):
    """Episode key per positive row: (vid, first frame of its run of consecutive strided frames with z)."""
    keys, last = [], {}
    for v, t, f in zip(vids, ts, z):
        if not f:
            keys.append(None)
            continue
        p = last.get(v)
        start = p[1] if p is not None and t - p[0] <= stride else t
        last[v] = (t, start)
        keys.append((v, int(start)))
    return keys


def greedy_cover(cov, prec, k):
    """Up to k rule indices, each adding the most new episodes (ties: precision)."""
    left = np.ones(cov.shape[1], bool)
    out = []
    for _ in range(k):
        gain = (cov & left).sum(1)
        if not len(gain) or gain.max() <= 0:
            break
        i = int(np.lexsort((-prec, -gain))[0])
        out.append(i)
        left &= ~cov[i]
    return out


_MAPS = {}


def ego_route(dataset, vid):
    """The ego's route of a video (meta/results/<vid>.json "ego_route"), or None."""
    f = Path(dataset) / "meta" / "results" / f"{vid}.json"
    try:
        return json.loads(f.read_text()).get("ego_route")
    except (OSError, ValueError):
        return None


def map_spec(dataset, vid):
    """The map spec of a video (meta/maps.json of multi-map datasets), or None."""
    key = str(dataset)
    if key not in _MAPS:
        f = Path(dataset) / "meta" / "maps.json"
        _MAPS[key] = json.loads(f.read_text()) if f.exists() else {"videos": {}, "maps": {}}
    m = _MAPS[key]["videos"].get(vid)
    return _MAPS[key]["maps"][m]["spec"] if m is not None and m in _MAPS[key]["maps"] else None


# ---------------------------------------------------------------- workers
def video_pack(args_):
    """Strided frames of one video: (vid, frames, base atoms (n, K0) bool, world quantities (n, q))."""
    path, world_dir, stride, cache_dir, spec = args_
    from src.exp_roadpp import prim_rules as pr
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, pr._G["labels"])
    X = pr.base_atoms(T, agents, ego)
    cpath = Path(cache_dir) / f"{vid}.npy"
    if cpath.exists():
        Q = np.load(cpath)
    else:
        wpath = Path(world_dir) / f"{vid}.json.gz"
        if wpath.exists():
            with gzip.open(wpath, "rt") as fh:
                Q = world_quantities(json.load(fh), spec, ego_route(Path(world_dir).parent.parent, vid))
        else:
            Q = np.full((T, len(QUANT)), np.nan, dtype=np.float32)
        try:
            np.save(cpath, Q)
        except OSError:
            pass
    Qf = np.full((T, len(QUANT)), np.nan, dtype=np.float32)
    Qf[:min(T, len(Q))] = Q[:T]
    active = np.array([pr._G["head"] in ego[t] for t in range(T)])
    t = np.arange(0, T, stride)
    t = t[~active[t]]
    return vid, t, X[t], Qf


# ---------------------------------------------------------------- main
def main():
    from concurrent.futures import ProcessPoolExecutor

    from sklearn.ensemble import HistGradientBoostingClassifier

    from src.exp_roadpp import config, latent_cues as lc, prim_rules as pr, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--cp_head", type=str, default="AV-Brake")
    parser.add_argument("--cp_rounds", type=int, default=3)
    parser.add_argument("--cp_workers", type=int, default=16)
    parser.add_argument("--cp_videos", type=int, default=0, help="videos per split (0: all)")
    parser.add_argument("--cp_stride", type=int, default=3, help="frames of the concept rows (every k-th)")
    parser.add_argument("--cp_neg_keep", type=float, default=0.25, help="head rows: kept negatives (as prim_rules)")
    parser.add_argument("--cp_leak", type=float, default=0.5, help="P(head | concept) at or above: a disguised head")
    parser.add_argument("--cp_top_learn", type=int, default=10, help="candidates checked for learnability")
    parser.add_argument("--cp_prec", type=float, default=0.8, help="val precision of a concept rule")
    parser.add_argument("--cp_inv_rules", type=int, default=10, help="rules of an invented predicate at most")
    parser.add_argument("--cp_min_gain", type=int, default=5, help="covered train onsets a round must add")
    parser.add_argument("--cp_tries", type=int, default=3, help="candidates tried per round (no gain: withdrawn)")
    parser.add_argument("--cp_force_top", type=int, default=0,
                        help="> 0: invent the top k concepts of the automatic ranking (round 1) without the head-gain "
                             "test, write them to spec.json and stop (perception predicates for prim_rules --pr_inv)")
    parser.add_argument("--cp_exclude", type=str, default="",
                        help="quantities given as background knowledge (no invention), comma separated")
    parser.add_argument("--cp_pos_rows", type=int, default=6000, help="concept rows: positives (minutes per try)")
    parser.add_argument("--cp_neg_rows", type=int, default=15000)
    parser.add_argument("--cp_pool", type=int, default=40, help="residual cues (enriched, no near copies)")
    for a, v in (("beam", 300), ("children", 40), ("max_len", 3), ("min_onsets", 5), ("min_val_onsets", 3)):
        parser.add_argument(f"--cp_{a}", type=int, default=v)
    parser.add_argument("--cp_min_prec", type=float, default=0.7, help="val precision of a head rule")
    parser.add_argument("--cp_min_lb", type=float, default=0.5)
    parser.add_argument("--cp_jaccard", type=float, default=0.8)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    t0 = time.time()
    rng = np.random.default_rng(0)
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    paths = {s: [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split[s])[:args.cp_videos or None]
                 if (dataset / "gt" / f"{v}_gt.json").exists()] for s in ("train", "val")}
    ego_labels = [a for a in labels_json["av_action_labels"] if a != args.cp_head]
    with ProcessPoolExecutor(args.cp_workers, initializer=pr._init,
                             initargs=(labels_json, {}, ego_labels, args.cp_head, args.cp_neg_keep, [])) as ex:
        cnt = sum(ex.map(pr.label_counts, paths["train"][:300], chunksize=8), Counter())
    vocab = {g: sorted(n for (gg, n), c in cnt.items() if gg == g and c >= pr.MIN_LABEL_FRAMES) for g in pr.GROUPS}
    names, neg_of = pr.atom_names(vocab, ego_labels)
    K0 = len(names) - len(neg_of)
    names_prim = names[:K0]
    neg_src = np.array([names.index(n) for n in neg_of], dtype=np.int64)
    cache_dir = args.output_dir.parent / "concept_truth_cache" / VERSION / args.exp
    cache_dir.mkdir(parents=True, exist_ok=True)
    initargs = (labels_json, vocab, ego_labels, args.cp_head, args.cp_neg_keep, names, (), None, None, names_prim)
    H, F = {}, {}
    with ProcessPoolExecutor(args.cp_workers, initializer=pr._init, initargs=initargs) as ex:
        for s in ("train", "val"):
            Xs, keys, rows = [], [], []
            for vid, X, t, o, _on in ex.map(pr.process, paths[s], chunksize=4):
                Xs.append(X)
                keys += [(vid, int(x)) if x >= 0 else None for x in o]
                rows += [(vid, int(x)) for x in t]
            X = np.concatenate(Xs)
            H[s] = {"X": np.concatenate([X, ~X[:, neg_src]], axis=1), "keys": keys, "rows": rows}
            Fv, Ft, FX, FQ, Qv = [], [], [], [], {}
            jobs = [(p, str(dataset / "meta" / "world"), args.cp_stride, str(cache_dir),
                     map_spec(dataset, Path(p).name[:-len("_gt.json")])) for p in paths[s]]
            for vid, t, X, Q in ex.map(video_pack, jobs, chunksize=4):
                Fv += [vid] * len(t); Ft.append(t); FX.append(X); FQ.append(Q[t]); Qv[vid] = Q
            FX = np.concatenate(FX)
            F[s] = {"X": np.concatenate([FX, ~FX[:, neg_src]], axis=1), "vid": np.array(Fv),
                    "t": np.concatenate(Ft), "Q": np.concatenate(FQ), "Qv": Qv}
            H[s]["Q"] = np.stack([Qv[v][t] if t < len(Qv[v]) else np.full(len(QUANT), np.nan)
                                  for v, t in H[s]["rows"]])
            print(f"[CP] {s}: {len(H[s]['X'])} head rows, {len(F[s]['X'])} frames; {time.time() - t0:.0f} s",
                  flush=True)
    w = pr.NEG_STRIDE / args.cp_neg_keep
    sargs = types.SimpleNamespace(pr_max_len=args.cp_max_len, pr_min_onsets=args.cp_min_onsets,
                                  pr_beam=args.cp_beam, pr_children=args.cp_children)
    cur_names = list(names)

    def keep_rules(rules, btr, bva, wt, min_prec):
        R = pr.pad(rules, args.cp_max_len, btr.K)
        vpc, vnc, vcov = bva.stats(R)
        vprec = vpc / np.maximum(vpc + wt * vnc, 1e-9)
        von = vcov.sum(1)
        vlb = pr.wilson(von, von / np.maximum(vprec, 1e-9))
        ok = (vprec >= min_prec) & (von >= args.cp_min_val_onsets) & (vlb >= min(args.cp_min_lb, min_prec - 0.2))
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return np.zeros(0, int), vprec
        vp, vn = bva.masks(R[idx])
        kept = idx[pr.prune([rules[i] for i in idx], vprec[idx], pr.wilson(vpc[idx], vpc[idx] + wt * vnc[idx]),
                            vp, vn, args.cp_jaccard)]
        return kept, vprec

    def head_round():
        btr = pr.Bits(H["train"]["X"], H["train"]["keys"], w)
        bva = pr.Bits(H["val"]["X"], H["val"]["keys"], w)
        rules = pr.search(btr, sargs)
        kept, vprec = keep_rules(rules, btr, bva, w, args.cp_min_prec)
        R = pr.pad([rules[i] for i in kept], args.cp_max_len, btr.K)
        _pc, _nc, cov = btr.stats(R)
        vpc, vnc, vcov = bva.stats(R)
        covered = cov.any(0) if len(kept) else np.zeros(len(btr.onsets), bool)
        vcovered = vcov.any(0) if len(kept) else np.zeros(len(bva.onsets), bool)
        return {"btr": btr, "rules": [rules[i] for i in kept], "covered": covered, "vcovered": vcovered,
                "vprec": vprec[kept]}

    def invent(best, rnd):
        """Rules of the primitives (+ earlier predicates) for the concept on strided frames -> predicate or None."""
        def concept_bits(Fs):
            z = concept_mask(Fs["Q"], best["cand"])
            pos, negr = np.nonzero(z)[0], np.nonzero(~z)[0]
            ps_ = rng.choice(pos, min(len(pos), args.cp_pos_rows), replace=False)
            ns_ = rng.choice(negr, min(len(negr), args.cp_neg_rows), replace=False)
            idx = np.sort(np.r_[ps_, ns_])
            kz = runs_keys(Fs["vid"][idx], Fs["t"][idx], z[idx], args.cp_stride * 2)
            wt = (len(negr) / max(len(ns_), 1)) / (len(pos) / max(len(ps_), 1))
            return pr.Bits(Fs["X"][idx], kz, wt), wt, z
        bct, _wct, _z = concept_bits(F["train"])
        bcv, wcv, zv = concept_bits(F["val"])
        crules = pr.search(bct, sargs)
        ckept, cvprec = keep_rules(crules, bct, bcv, wcv, args.cp_prec)
        if not len(ckept):
            return None, f"no rule reaches val precision {args.cp_prec}"
        Rk = pr.pad([crules[i] for i in ckept], args.cp_max_len, bct.K)
        _a, _b, ccov = bct.stats(Rk)
        pick = greedy_cover(ccov, cvprec[ckept], args.cp_inv_rules)
        prules = [[cur_names[a] for a in sorted(crules[ckept[i]])] for i in pick]
        ix = {n: i for i, n in enumerate(cur_names)}

        def pred_col(X):
            f = np.zeros(len(X), bool)
            for r_ in prules:
                m_ = np.ones(len(X), bool)
                for a in r_:
                    m_ &= X[:, ix[a]]
                f |= m_
            return f
        cols = {id(D): pred_col(D["X"]) for D in (H["train"], H["val"], F["train"], F["val"])}
        fv = cols[id(F["val"])]
        p_ = float((fv & zv).sum() / max(fv.sum(), 1))
        r_ = float((fv & zv).sum() / max(zv.sum(), 1))
        return {"name": f"inv{rnd}:{best['concept']}", "rules": prules, "concept": best["concept"],
                "val_precision": p_, "val_recall": r_, "_col": cols,
                "scores": {k: best.get(k) for k in ("share", "rel", "leak", "learn", "novel", "copy_of", "score")}}, ""

    log, preds = [], []
    hr = head_round()
    print(f"[CP] round 0: {len(hr['rules'])} head rules, train onsets covered {int(hr['covered'].sum())}/"
          f"{len(hr['covered'])}; {time.time() - t0:.0f} s", flush=True)
    log.append({"round": 0, "rules": len(hr["rules"]), "train_cov": int(hr["covered"].sum()),
                "train_on": len(hr["covered"]), "val_cov": int(hr["vcovered"].sum()), "val_on": len(hr["vcovered"])})
    reports = []
    for rnd in range(1, args.cp_rounds + 1):
        # residual rows: positives of the missed train onsets, a sample of negatives
        Xh, keys = H["train"]["X"], H["train"]["keys"]
        on_ix = {k: i for i, k in enumerate(hr["btr"].onsets)}
        miss = ~hr["covered"]
        ypos = np.array([k is not None and miss[on_ix[k]] for k in keys])
        yall = np.array([k is not None for k in keys])
        neg = np.nonzero(~yall)[0]
        neg = rng.choice(neg, min(len(neg), 25000), replace=False)
        rows = np.r_[np.nonzero(ypos)[0], neg]
        y = np.r_[np.ones(int(ypos.sum()), bool), np.zeros(len(neg), bool)]
        Xr, Qr = Xh[rows], H["train"]["Q"][rows]
        # cue pool (enriched before the missed onsets, no near copies)
        ps, ns = Xr[y].mean(0), Xr[~y].mean(0)
        sc = np.where((ps >= 0.15) & (ps > ns), ps * np.log((ps + 1e-3) / (ns + 1e-3)), -np.inf)
        pool = []
        for j in np.argsort(-sc):
            if not np.isfinite(sc[j]) or len(pool) >= args.cp_pool:
                break
            cj = Xr[:, j]
            if pool:
                P_ = Xr[:, pool]
                if ((P_ & cj[:, None]).sum(0) >= 0.8 * np.maximum((P_ | cj[:, None]).sum(0), 1)).any():
                    continue
            pool.append(int(j))
        C = Xr[:, pool]
        # candidates and their cheap scores
        excl = {q for q in args.cp_exclude.split(",") if q}
        cands = [c for c in candidates(Qr) if QUANT[c[1]] not in excl]
        Qh_all = H["train"]["Q"]
        tab = []
        for cd in cands:
            z = concept_mask(Qr, cd)
            if z.mean() < 0.01 or z[y].mean() < 0.05:
                continue
            zh = concept_mask(Qh_all, cd)
            pc_, nc_ = int((zh & yall).sum()), int((zh & ~yall).sum())
            leak = pc_ / max(pc_ + w * nc_, 1e-9)
            rel = 2 * lc.auc(y, z.astype(float)) - 1
            share = lc.explained_share(C, y, z.astype(np.int64))[0] - lc.explained_share(
                C, y, rng.permutation(z).astype(np.int64))[0]
            tab.append({"concept": cd[0], "cand": cd, "share": share, "rel": rel, "leak": leak,
                        "score0": max(share, 0) * max(rel, 0)})
        ok = [r for r in tab if r["leak"] < args.cp_leak]
        ok.sort(key=lambda r: -r["score0"])
        # learnability of the top ones (<= 2 cuts per quantity) on strided frames
        top, per_q = [], Counter()
        for r in ok:
            q = QUANT[r["cand"][1]]
            if per_q[q] >= 2:
                continue
            per_q[q] += 1
            top.append(r)
            if len(top) >= args.cp_top_learn:
                break
        Ftr, Fva = F["train"], F["val"]
        sub = rng.choice(len(Ftr["X"]), min(len(Ftr["X"]), 60000), replace=False)
        for r in top:
            ztr = concept_mask(Ftr["Q"][sub], r["cand"])
            zva = concept_mask(Fva["Q"], r["cand"])
            if ztr.all() or not ztr.any() or zva.all() or not zva.any():
                r["learn"] = float("nan")
                continue
            Xs_ = Ftr["X"][sub]
            mi = np.array([lc.mutual_info(Xs_[:, j].astype(np.int64), ztr.astype(np.int64))
                           for j in range(Xs_.shape[1])])
            cols = np.argsort(-mi)[:300]
            m = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(Xs_[:, cols], ztr)
            r["learn"] = lc.auc(zva, m.predict_proba(Fva["X"][:, cols])[:, 1])
            # novelty: a concept one atom already expresses is no invention
            inter = (Xs_ & ztr[:, None]).sum(0)
            union = (Xs_ | ztr[:, None]).sum(0)
            jac = inter / np.maximum(union, 1)
            r["copy_of"], r["novel"] = cur_names[int(np.argmax(jac))], float(1 - jac.max())
            r["score"] = r["score0"] * max(2 * r["learn"] - 1, 0) * r["novel"]
        top = [r for r in top if r.get("score", 0) > 0]
        top.sort(key=lambda r: -r["score"])
        rep = {"round": rnd, "missed": int(miss.sum()), "pool": [cur_names[j] for j in pool],
               "table": sorted(tab, key=lambda r: -r["score0"])[:25], "top": top}
        if not top:
            reports.append(rep)
            print(f"[CP] round {rnd}: no learnable concept; stop", flush=True)
            break
        rep["tries"] = []
        accepted = False
        if args.cp_force_top > 0:
            for best in top[:args.cp_force_top]:
                pd, info = invent(best, rnd)
                if pd is None:
                    rep["tries"].append({"concept": best["concept"], "result": info})
                    continue
                for D in (H["train"], H["val"], F["train"], F["val"]):
                    D["X"] = np.concatenate([D["X"], pd["_col"][id(D)][:, None]], axis=1)
                cur_names.append(pd["name"])
                pd.pop("_col")
                preds.append(pd)
                rep["tries"].append({"concept": best["concept"], "result": f"{len(pd['rules'])} rules, val P "
                                     f"{pd['val_precision']:.2f} R {pd['val_recall']:.2f} (forced)"})
                print(f"[CP] forced {best['concept']}: {rep['tries'][-1]['result']}; {time.time() - t0:.0f} s",
                      flush=True)
            reports.append(rep)
            break
        for best in top[:args.cp_tries]:
            pd, info = invent(best, rnd)
            if pd is None:
                rep["tries"].append({"concept": best["concept"], "result": info})
                continue
            for D in (H["train"], H["val"], F["train"], F["val"]):
                D["X"] = np.concatenate([D["X"], pd["_col"][id(D)][:, None]], axis=1)
            cur_names.append(pd["name"])
            prev_hr = hr
            hr = head_round()
            gain = int(hr["covered"].sum()) - int(prev_hr["covered"].sum())
            used = sum(any(a == pd["name"] for a in r) for r in hr["rules"])
            tr_ = {"concept": best["concept"], "result": f"{len(pd['rules'])} rules, val P {pd['val_precision']:.2f} "
                   f"R {pd['val_recall']:.2f}; head +{gain} train onsets, {used} rules use it"}
            rep["tries"].append(tr_)
            print(f"[CP] round {rnd}: try {best['concept']}: {tr_['result']}; {time.time() - t0:.0f} s", flush=True)
            if gain >= args.cp_min_gain and used > 0:     # a gain no rule owes to the predicate is search noise
                pd.pop("_col")
                preds.append(pd)
                rep["pred"] = pd
                log.append({"round": rnd, "rules": len(hr["rules"]), "train_cov": int(hr["covered"].sum()),
                            "train_on": len(hr["covered"]), "val_cov": int(hr["vcovered"].sum()),
                            "val_on": len(hr["vcovered"]), "gain": gain, "rules_with_pred": used,
                            "concept": best["concept"]})
                accepted = True
                break
            for D in (H["train"], H["val"], F["train"], F["val"]):     # withdraw it
                D["X"] = D["X"][:, :-1]
            cur_names.pop()
            hr = prev_hr
        reports.append(rep)
        if not accepted:
            print(f"[CP] round {rnd}: no candidate adds >= {args.cp_min_gain} onsets; stop", flush=True)
            break
    # report
    out = config.sync_dir(args, "concept_loop")
    spec = {"version": VERSION, "head": args.cp_head, "preds": [{k: v for k, v in p.items()} for p in preds]}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    md = [f"# Automatic concept selection and predicate invention ({VERSION}, {args.exp}, head {args.cp_head})", "",
          f"Candidates: SUMO world quantities of the ego's relations ({len(QUANT)}: {', '.join(QUANT)}) x their "
          f"deciles; scores: common cause (explained share of the residual cues' information, shuffle-corrected), "
          f"relevance (2 AUC - 1 on the residual rows), not a disguised head (P(head | concept) < {args.cp_leak}), "
          f"learnable from the primitives (val AUC). Time {time.time() - t0:.0f} s.", "",
          "## Head rules per round", "", "| round | head rules | train onsets covered | val onsets covered | "
          "gain | rules using the new predicate |", "|---|---|---|---|---|---|"]
    for l_ in log:
        md.append(f"| {l_['round']} | {l_['rules']} | {l_['train_cov']}/{l_['train_on']} | {l_['val_cov']}/"
                  f"{l_['val_on']} | {l_.get('gain', '-')} | {l_.get('rules_with_pred', '-')} |")
    for rep in reports:
        md += ["", f"## Round {rep['round']}: {rep['missed']} missed train onsets", "",
               "Residual cues: " + ", ".join(f"`{n}`" for n in rep["pool"][:20]), "",
               "Candidates by the cheap score (share x relevance; leak = P(head | concept)):", "",
               "| concept | share | relevance | leak | score |", "|---|---|---|---|---|"]
        md += [f"| {r['concept']} | {r['share']:.2f} | {r['rel']:.2f} | {r['leak']:.2f} | {r['score0']:.3f} |"
               for r in rep["table"][:15]]
        md += ["", "Learnability of the top candidates (val AUC from the primitives) and the final score:", "",
               "| concept | share | relevance | learnable | novelty (1 - Jaccard to the closest atom) | score |",
               "|---|---|---|---|---|---|"]
        md += [f"| {r['concept']} | {r['share']:.2f} | {r['rel']:.2f} | {f3(r.get('learn'))} | "
               f"{f3(r.get('novel'))} (`{r.get('copy_of', '-')}`) | {f3(r.get('score'))} |" for r in rep["top"]]
        md += ["", "Tried as sub-heads:", ""] + [f"- {t_['concept']}: {t_['result']}" for t_ in rep.get("tries", [])]
        if rep.get("pred"):
            p = rep["pred"]
            md += ["", f"**Sub-head {p['concept']} -> `{p['name']}`**: OR of {len(p['rules'])} rules, val precision "
                       f"{p['val_precision']:.2f}, recall {p['val_recall']:.2f} on the concept:", ""]
            md += [f"- {' & '.join(r)}" for r in p["rules"]]
    (out / "concept_loop.md").write_text("\n".join(md) + "\n")
    with open(out / "concept_loop.json", "w") as fh:
        json.dump({"version": VERSION, "log": log, "preds": preds,
                   "reports": [{k: (v if k not in ("table", "top") else
                                    [{kk: vv for kk, vv in r.items() if kk != "cand"} for r in v])
                                for k, v in rep.items()} for rep in reports]}, fh, indent=1, default=str)
    print("\n".join(md))
    print(f"[CP] {out}/concept_loop.md; spec {out}/spec.json")


if __name__ == "__main__":
    main()
