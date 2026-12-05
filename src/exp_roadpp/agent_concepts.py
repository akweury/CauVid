"""Agent concepts invented automatically and perceived from the boxes (2026-12-05; the user: the failure cases have
traces - a turning car, a car entering the junction, the lead before the stop line closing in - and must be
explained; concept_lag's five agent concepts were hand-defined thresholds, against the principle: predicates are
never given by hand).

Candidates, generated: per agent and frame the SUMO world quantities (`AQ`: speed, acceleration, yaw rate, heading
difference to the ego, lateral speed across the ego's heading, in a junction, on a crossing, distance to the ego,
closing speed, in the ego's lane ahead) x their deciles per class group (teacher only, tier C).
Scores (generic, no head in the concept itself):
  learnable  from the agent's own box track and the scene's (`concept_lag.track_features`, tier A inputs): one
             gradient-boosted regressor per (group, quantity), AUC of its prediction for each cut on val agents;
  novel      1 - the largest Jaccard with the agent's existing atom states (prim_rules' GEO states: size, offset,
             bottom, looming, lateral drift, tau; its labels and label families): no copy of what the grammar has;
  relevant   2 AUC - 1 of "some agent of the group has it" on the head's train rows, positives = the onsets the
             current rule set R misses (--ac_missed: prim_rules.json "missed_train"; all onsets without it).
The top --ac_top (one per quantity) become per-agent predicates: a gradient-boosted classifier on the box track,
threshold by val F1, written as agent labels "c:<quantity><op><cut>" for `prim_rules --pr_agent_concepts`, where
the grammar treats them like any label (selectors any / centre / largest, events, bound atoms); a rule needs a
literal that is not learned.

    ./run_roadpp_docker.sh --gpu none --agent_concepts -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_agent_concepts/agent_concepts.md / .json / spec.json / models.pkl.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import gzip
import json
import math
import pickle
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VERSION = "a2"       # a2: novelty vs every agent atom state, relevance on the missed onsets, 1 per quantity
FPS = 10
AQ = ["speed", "acc", "yaw_rate", "heading_diff", "lateral_speed", "in_junction", "on_crossing", "dist", "closing",
      "lane_ahead"]
GROUPS = ("veh", "ped")
DECILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# ---------------------------------------------------------------- world quantities of one agent (pure)
def agent_world(world, sid, T):
    """(T, len(AQ)) float32 of one agent (SUMO id) relative to the ego (nan: absent)."""
    out = np.full((T, len(AQ)), np.nan, dtype=np.float32)
    prev_d = {}
    for t in range(min(T, len(world))):
        fr = world[t]
        a = fr["veh"].get(sid) or fr["ped"].get(sid)
        e = fr["veh"].get("ego")
        if a is None or e is None:
            continue
        is_veh = sid in fr["veh"]
        hd = abs(((a["angle"] - e["angle"] + 180.0) % 360.0) - 180.0)
        d = math.hypot(a["x"] - e["x"], a["y"] - e["y"])
        yaw = float("nan")
        cl = float("nan")
        if t >= FPS:
            p = world[t - FPS]["veh"].get(sid) or world[t - FPS]["ped"].get(sid)
            pe = world[t - FPS]["veh"].get("ego")
            if p is not None:
                yaw = abs(((a["angle"] - p["angle"] + 180.0) % 360.0) - 180.0)
                if pe is not None:
                    cl = math.hypot(p["x"] - pe["x"], p["y"] - pe["y"]) - d
        road = a.get("road", "")
        ahead = float(is_veh and a.get("lane") == e.get("lane") and a.get("lane_pos", 0) > e.get("lane_pos", 0))
        out[t] = [a["speed"], a.get("acc", np.nan) if is_veh else np.nan, yaw, hd,
                  a["speed"] * abs(math.sin(math.radians(hd))), float(road.startswith(":")),
                  float(road.startswith(":") and "_c" in road), d, cl, ahead]
    return out


def candidates(Q, deciles=DECILES):
    """[(name, quantity index, op, cut)] "q<c" / "q>c" at the deciles of the finite values (binary: one cut)."""
    out = []
    for j, q in enumerate(AQ):
        x = Q[:, j]
        x = x[np.isfinite(x)]
        u = np.unique(x)
        if len(u) < 2:
            continue
        cuts = [0.5] if set(u) <= {0.0, 1.0} else sorted({float(f"{v:.2g}") for v in np.quantile(x, deciles)})
        for c in cuts:
            out += [(f"{q}<{c:g}", j, "<", c), (f"{q}>{c:g}", j, ">", c)]
    return out


def cmask(Q, cand):
    _n, j, op, c = cand
    with np.errstate(invalid="ignore"):
        return (Q[:, j] < c) if op == "<" else (Q[:, j] > c)


# ---------------------------------------------------------------- workers
_W = {}


def _winit(cfg):
    _W.update(cfg)
    from src.exp_roadpp import prim_rules as pr
    pr._init(cfg["labels"], {}, [], cfg["head"], cfg["neg_keep"], [])


def agent_rows(path):
    """Agent rows of one video (every 5th frame with a box and truth): features, quantities, group, label matrix
    names; and per head row (prim_rules' rows) the per-frame agent quantities for the aggregate relevance."""
    from src.exp_roadpp import concept_lag as cl, prim_rules as pr
    vid = Path(path).name[:-len("_gt.json")]
    wpath = Path(_W["dataset"]) / "meta" / "world" / f"{vid}.json.gz"
    if not wpath.exists():
        return None
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, pr._G["labels"])
    with gzip.open(wpath, "rt") as fh:
        world = json.load(fh)
    feats, _qs, _sc = cl.video_features(agents, T)
    rows = {g: {"F": [], "Q": [], "L": []} for g in GROUPS}
    perframe = {g: [] for g in GROUPS}           # (T, AQ) per agent: the frame aggregate
    labs = {g: _W["labs"].get(g, []) for g in GROUPS}
    for u, (g, F) in feats.items():
        if g not in GROUPS:
            continue
        sid = str(u)[len(vid) + 1:] if str(u).startswith(vid + "-") else str(u)
        Q = agent_world(world, sid, T)
        present = ~np.isnan(F[:, 3])
        Qp = np.where(present[:, None], Q, np.nan)
        perframe[g].append(Qp)
        ts = np.arange(10, T, 5)
        ts = ts[present[ts] & ~np.isnan(Q[ts, 0])]
        if not len(ts):
            continue
        voc = labs[g]
        L = pr.agent_state(agents[u], pr.agent_quantities(agents[u]["box"]), voc, pr.families(voc), T)[ts]
        rows[g]["F"].append(F[ts]); rows[g]["Q"].append(Q[ts]); rows[g]["L"].append(L)
    for g in GROUPS:
        for k in ("F", "Q", "L"):
            rows[g][k] = np.concatenate(rows[g][k]) if rows[g][k] else None
    onsets = pr.head_onsets(ego, pr._G["head"], T)
    active = np.array([pr._G["head"] in ego[t] for t in range(T)])
    rng = np.random.default_rng(zlib.crc32(vid.encode()))
    t, o = pr.rows_of(T, onsets, active, pr._G["neg_keep"], rng)
    agg = {g: (np.stack(perframe[g])[:, t] if perframe[g] else None) for g in GROUPS}     # (agents, rows, AQ)
    return vid, rows, agg, o


# ---------------------------------------------------------------- main
def main():
    from concurrent.futures import ProcessPoolExecutor

    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    from src.exp_roadpp import concept_lag as cl, config, prim_rules as pr, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--ac_head", type=str, default="AV-Brake")
    parser.add_argument("--ac_videos", type=int, default=600, help="train videos (val: half)")
    parser.add_argument("--ac_workers", type=int, default=16)
    parser.add_argument("--ac_top", type=int, default=8, help="concepts kept")
    parser.add_argument("--ac_max_rows", type=int, default=200000)
    parser.add_argument("--ac_missed", type=str, default="", help="prim_rules.json with missed_train (the residual)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    t0 = time.time()
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    gp = lambda v: str(dataset / "gt" / f"{v}_gt.json")
    vids = {s: [v for v in sorted(split[s]) if Path(gp(v)).exists()] for s in ("train", "val")}
    n = {"train": args.ac_videos, "val": args.ac_videos // 2}
    pr._init(labels_json, {}, [], args.ac_head, 0.25, [])
    with ProcessPoolExecutor(args.ac_workers, initializer=pr._init,
                             initargs=(labels_json, {}, [], args.ac_head, 0.25, [])) as ex:
        cnt = sum(ex.map(pr.label_counts, [gp(v) for v in vids["train"][:300]], chunksize=8), Counter())
    labs = {g: sorted(nm for (gg, nm), c in cnt.items() if gg == g and c >= pr.MIN_LABEL_FRAMES) for g in GROUPS}
    state_names = {g: pr.group_states(labs[g]) for g in GROUPS}
    missed = None
    if args.ac_missed:
        mj = json.loads(Path(args.ac_missed).read_text()).get("missed_train")
        missed = {(v, int(o)) for v, o in mj} if mj else None
    cfg = {"labels": labels_json, "head": args.ac_head, "neg_keep": 0.25, "dataset": str(dataset), "labs": labs}
    D = {}
    with ProcessPoolExecutor(args.ac_workers, initializer=_winit, initargs=(cfg,)) as ex:
        for s in ("train", "val"):
            acc = {g: {"F": [], "Q": [], "L": []} for g in GROUPS}
            aggs = {g: [] for g in GROUPS}
            ys = []
            for res in ex.map(agent_rows, [gp(v) for v in vids[s][:n[s]]], chunksize=4):
                if res is None:
                    continue
                vid_, rows, agg, o = res
                # positives: the onsets R misses (train, --ac_missed) or every onset; the others' rows are dropped
                if s == "train" and missed is not None:
                    keep = np.array([x < 0 or (vid_, int(x)) in missed for x in o], bool)
                else:
                    keep = np.ones(len(o), bool)
                y = (o >= 0)[keep]
                agg = {g: (a[:, keep] if a is not None else None) for g, a in agg.items()}
                for g in GROUPS:
                    for k in ("F", "Q", "L"):
                        if rows[g][k] is not None:
                            acc[g][k].append(rows[g][k])
                    aggs[g].append(agg[g] if agg[g] is not None else np.zeros((0, len(y), len(AQ)), np.float32))
                ys.append(y)
            D[s] = {g: {k: np.concatenate(v) if v else None for k, v in acc[g].items()} for g in GROUPS}
            D[s]["agg"] = aggs
            D[s]["y"] = ys
            print(f"[AC] {s}: " + ", ".join(f"{g} {0 if D[s][g]['F'] is None else len(D[s][g]['F'])} agent rows"
                                            for g in GROUPS) + f"; {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(0)
    table = []
    for g in GROUPS:
        tr, va = D["train"][g], D["val"][g]
        if tr["F"] is None or va["F"] is None:
            continue
        if len(tr["F"]) > args.ac_max_rows:
            k = rng.choice(len(tr["F"]), args.ac_max_rows, replace=False)
            tr = {kk: v[k] for kk, v in tr.items()}
        cands = candidates(tr["Q"])
        preds = {}
        for j, q in enumerate(AQ):
            ok = np.isfinite(tr["Q"][:, j])
            if ok.sum() < 200 or len(np.unique(tr["Q"][ok, j])) < 2:
                continue
            m = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(tr["F"][ok], tr["Q"][ok, j])
            preds[j] = m.predict(va["F"])
        for cd in cands:
            _nm, j, op, c = cd
            if j not in preds:
                continue
            zt = cmask(va["Q"], cd)
            okv = np.isfinite(va["Q"][:, j])
            if zt[okv].mean() < 0.02 or zt[okv].mean() > 0.98:
                continue
            score = preds[j] if op == ">" else -preds[j]
            learn = cl.auc(zt[okv], score[okv])
            ztr = cmask(tr["Q"], cd)
            L = tr["L"]
            jac = ((L & ztr[:, None]).sum(0) / np.maximum((L | ztr[:, None]).sum(0), 1)) if L.shape[1] else np.zeros(1)
            copy_of = state_names[g][int(np.argmax(jac))] if L.shape[1] else "-"
            # relevance: "some agent of the group has it" on the head rows (val)
            zs, ys = [], []
            for A, y in zip(D["train"]["agg"][g], D["train"]["y"]):
                if len(y) == 0:
                    continue
                if len(A):
                    with np.errstate(invalid="ignore"):
                        z = ((A[:, :, j] < c) if op == "<" else (A[:, :, j] > c)).any(0)
                else:
                    z = np.zeros(len(y), bool)
                zs.append(z); ys.append(y)
            zz, yy = np.concatenate(zs), np.concatenate(ys)
            rel = 2 * cl.auc(yy, zz.astype(float)) - 1 if yy.any() and (~yy).any() else 0.0
            table.append({"group": g, "concept": cd[0], "cand": cd, "learn": learn, "novel": float(1 - jac.max()),
                          "copy_of": copy_of, "rel": rel, "share": float(zt[okv].mean()),
                          "score": max(2 * learn - 1, 0) * float(1 - jac.max()) * max(rel, 0)})
    table.sort(key=lambda r: -r["score"])
    picked, per_q = [], Counter()
    for r in table:
        key = (r["group"], AQ[r["cand"][1]])
        if per_q[key] >= 1 or r["score"] <= 0:
            continue
        per_q[key] += 1
        picked.append(r)
        if len(picked) >= args.ac_top:
            break
    # final per-agent classifiers
    models = {}
    for r in picked:
        g = r["group"]
        tr, va = D["train"][g], D["val"][g]
        k = rng.choice(len(tr["F"]), min(len(tr["F"]), args.ac_max_rows), replace=False)
        ztr = cmask(tr["Q"][k], r["cand"])
        m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(tr["F"][k], ztr)
        pv = m.predict_proba(va["F"])[:, 1]
        zv = cmask(va["Q"], r["cand"])
        grid = np.linspace(0.05, 0.95, 19)
        f1s = [cl.f1_of(pv >= th, zv) for th in grid]
        b = int(np.argmax([f[0] for f in f1s]))
        r.update(thr=float(grid[b]), f1=f1s[b][0], p=f1s[b][1], r_=f1s[b][2], auc=cl.auc(zv, pv))
        label = f"c:{r['concept']}"
        models[label] = {"group": g, "model": m, "thr": float(grid[b])}
    out = config.sync_dir(args, "agent_concepts")
    with open(out / "models.pkl", "wb") as fh:
        pickle.dump({"version": VERSION, "models": models}, fh)
    spec = {"version": VERSION, "models": str(out / "models.pkl"),
            "labels": [{"label": f"c:{r['concept']}", "group": r["group"]} for r in picked]}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    md = [f"# Agent concepts invented and perceived from the boxes ({VERSION}, {args.exp}, head {args.ac_head})", "",
          f"Candidates: agent world quantities ({', '.join(AQ)}) x deciles per group; score = (2 learnable AUC - 1) x "
          f"novelty (1 - Jaccard to the closest existing agent atom state: GEO and labels) x relevance (2 AUC - 1 of "
          f"'some agent has it' on the train rows; positives: "
          f"{'the ' + str(len(missed)) + ' onsets R misses' if missed else 'every onset'}); one per quantity. "
          f"Time {time.time() - t0:.0f} s.", "",
          "## Kept concepts (per-agent predicates, labels c:...)", "",
          "| group | concept | learnable AUC | novelty (closest label) | relevance | share of agent rows | classifier "
          "val AUC | P / R / F1 at thr |", "|---|---|---|---|---|---|---|---|"]
    for r in picked:
        md.append(f"| {r['group']} | {r['concept']} | {r['learn']:.3f} | {r['novel']:.2f} (`{r['copy_of']}`) | "
                  f"{r['rel']:.2f} | {r['share']:.2f} | {f3(r.get('auc'))} | {r['p']:.2f} / {r['r_']:.2f} / "
                  f"{r['f1']:.2f} |")
    md += ["", "## Top 30 candidates", "", "| group | concept | learnable | novelty | relevance | score |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r['group']} | {r['concept']} | {r['learn']:.3f} | {r['novel']:.2f} (`{r['copy_of']}`) | "
           f"{r['rel']:.2f} | {r['score']:.3f} |" for r in table[:30]]
    (out / "agent_concepts.md").write_text("\n".join(md) + "\n")
    with open(out / "agent_concepts.json", "w") as fh:
        json.dump({"version": VERSION, "picked": [{k: v for k, v in r.items() if k != "cand"} for r in picked],
                   "table": [{k: v for k, v in r.items() if k != "cand"} for r in table[:200]]}, fh, indent=1,
                  default=str)
    print("\n".join(md))
    print(f"[AC] {out}/agent_concepts.md; spec {out}/spec.json")


if __name__ == "__main__":
    main()
