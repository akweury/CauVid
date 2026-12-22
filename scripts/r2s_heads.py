#!/usr/bin/env python3
"""(2026-12-22) Real to sim, G4: does a head mean the same on ROAD++ and on SUMO? Per dataset and head, with the onset
definitions of prim_rules (head_onsets: ego heads; agent_onsets: target-agent tracks of >= MIN_TRACK visible frames,
AGENT_SEEN frames seen before; the label itself, no --pr_label_delay shift) and the 3D npz of both sides
(scripts/wod3d.py / scripts/sumo_wod3d.py: same columns):
  frequency   onsets per minute (ego: video minutes; agent: visible track minutes), per 100 tracks, tracks with one
  duration    median length of the label run starting at the onset (s)
  kinematics  median at o - 2 s, o, o + 2 s and over all frames (every 5th) of: ego speed / acc (ego heads), the
              target's speed / acc / yaw rate / distance / closing speed (agent heads); share of onsets with 3D
Compute (server, docker, numpy):
  python scripts/r2s_heads.py --data roadpp=/storage-01/ml-jsha/CauVid_Data/roadpp:/storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c \
      --data sumo_ped_l2=/storage-01/ml-jsha/CauVid_Data/synthetic/sumo_ped_l2 --out <dir>
  (sumo: the npz default <data>/meta/wod3d); writes <dir>/r2s_heads.json
Render (local, standard library):  python3 scripts/r2s_heads.py --render <r2s_heads.json> [--md docs/paper/r2s_heads.md]
"""
import argparse
import glob
import json
import os
import sys

HEADS = ["AV-Stop", "AV-Mov", "Car:Stop", "Car:MovAway", "Car:MovTow", "Car:TurRht", "Car:TurLft", "Car:Brake"]
EGO_Q = ["ego_speed", "ego_acc"]
AG_Q = ["speed", "acc", "yaw", "dist", "closing"]
OFFS = (-20, 0, 20)             # frames (10 fps): o - 2 s, o, o + 2 s
_G = {}


def _init(labels, w3d, min_box_h):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from src.exp_roadpp import prim_rules as P
    P.MIN_BOX_H = min_box_h
    _G.update(P=P, labels=labels, w3d=w3d)


def _video(path):
    import numpy as np
    P = _G["P"]
    vid = os.path.basename(path)[:-len("_gt.json")]
    with open(path) as fh:
        data = json.load(fh)["data"]
    T, agents, ego = P.parse_video(data, _G["labels"])
    ego3, obj, ix = None, None, {}
    f = os.path.join(_G["w3d"], f"{vid}.npz") if _G["w3d"] else ""
    if f and os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        if len(z["ego"]) == T:
            ego3, obj = z["ego"].astype(float), z["obj"].astype(float)
            ix = {str(u): i for i, u in enumerate(z["tube_uids"])}

    def at(x, t):
        return float(x[t]) if x is not None and 0 <= t < len(x) and np.isfinite(x[t]) else None

    def run_len(act, o):
        k = o
        while k < len(act) and act[k]:
            k += 1
        return k - o
    out = {}
    for H in HEADS:
        ah = P.agent_head(H)
        rec = {"units": 0, "frames": 0, "onsets": 0, "with_onset": 0, "dur": [], "has3d": 0,
               "at": {q: {str(d): [] for d in OFFS} for q in (EGO_Q if ah is None else AG_Q)},
               "all": {q: [] for q in (EGO_Q if ah is None else AG_Q)}}
        if ah is None:
            ons = P.head_onsets(ego, H, T)
            act = np.array([H in ego[t] for t in range(T)])
            Q = {"ego_speed": ego3[:, 0] if ego3 is not None else None,
                 "ego_acc": ego3[:, 1] if ego3 is not None else None}
            rec.update(units=1, frames=T, onsets=len(ons), with_onset=int(bool(ons)))
            series = [(ons, act, Q, np.arange(0, T, 5))]
        else:
            series = []
            for uid in sorted(agents):
                r = agents[uid]
                if not P.is_target(r, ah):
                    continue
                present = ~np.isnan(r["box"][:, 3])
                if present.sum() < P.MIN_TRACK:
                    continue
                lab = r["lab"].get(ah[1], np.zeros(T, bool)) & present
                ons = P.agent_onsets(lab, present)
                Q = {q: None for q in AG_Q}
                i = ix.get(str(uid))
                if i is not None:
                    o_ = obj[i]
                    Q.update(speed=o_[:, 5], acc=o_[:, 6], dist=o_[:, 3], closing=o_[:, 4])
                    Q["yaw"] = P.agent_yaw(o_[:, 7], ego3[:, 2])[1]
                rec["units"] += 1
                rec["frames"] += int(present.sum())
                rec["onsets"] += len(ons)
                rec["with_onset"] += int(bool(ons))
                series.append((ons, lab, Q, np.nonzero(present)[0][::5]))
        for ons, act, Q, base in series:
            for o in ons:
                rec["dur"].append(run_len(act, o))
                rec["has3d"] += int(any(at(x, o) is not None for x in Q.values()))
                for q, x in Q.items():
                    for d in OFFS:
                        v = at(x, o + d)
                        if v is not None:
                            rec["at"][q][str(d)].append(v)
            for q, x in Q.items():
                if x is not None:
                    v = x[base]
                    rec["all"][q] += [float(a) for a in v[np.isfinite(v)]]
        out[H] = rec
    return out


def compute(a):
    import numpy as np
    from multiprocessing import Pool
    res = {"heads": HEADS, "offsets_frames": list(OFFS), "fps": 10, "datasets": {}}
    for spec in a.data:
        name, _s, rest = spec.partition("=")
        root, _s, w3d = rest.partition(":")
        w3d = w3d or os.path.join(root, "meta", "wod3d")
        labels = json.load(open(os.path.join(root, "gt", "label.json")))
        paths = sorted(glob.glob(os.path.join(root, "gt", "*_gt.json")))
        if a.max_videos:
            paths = paths[:a.max_videos]
        agg = {}
        with Pool(a.workers, initializer=_init, initargs=(labels, w3d if os.path.isdir(w3d) else "", a.min_box_h)) as pool:
            for k, out in enumerate(pool.imap_unordered(_video, paths, chunksize=4)):
                for H, r in out.items():
                    g = agg.setdefault(H, {"units": 0, "frames": 0, "onsets": 0, "with_onset": 0, "dur": [],
                                           "has3d": 0, "at": {}, "all": {}})
                    for key in ("units", "frames", "onsets", "with_onset", "has3d"):
                        g[key] += r[key]
                    g["dur"] += r["dur"]
                    for q, d_ in r["at"].items():
                        for d, v in d_.items():
                            g["at"].setdefault(q, {}).setdefault(d, []).extend(v)
                    for q, v in r["all"].items():
                        g["all"].setdefault(q, []).extend(v)
                if (k + 1) % 200 == 0:
                    print(f"[r2s_heads] {name}: {k + 1}/{len(paths)} videos", flush=True)
        med = lambda v: round(float(np.median(v)), 3) if len(v) else None
        summ = {}
        for H, g in agg.items():
            mins = g["frames"] / 10 / 60
            summ[H] = {"units": g["units"], "minutes": round(mins, 1), "onsets": g["onsets"],
                       "per_min": round(g["onsets"] / max(mins, 1e-9), 3),
                       "per_100_units": round(100 * g["onsets"] / max(g["units"], 1), 2),
                       "units_with_onset": g["with_onset"], "dur_s_median": med([d / 10 for d in g["dur"]]),
                       "has3d": round(g["has3d"] / max(g["onsets"], 1), 3),
                       "at": {q: {d: {"median": med(v), "n": len(v)} for d, v in dd.items()} for q, dd in g["at"].items()},
                       "all": {q: {"median": med(v), "q25": round(float(np.quantile(v, .25)), 3) if v else None,
                                   "q75": round(float(np.quantile(v, .75)), 3) if v else None, "n": len(v)}
                               for q, v in g["all"].items()}}
        res["datasets"][name] = {"root": root, "wod3d": w3d, "videos": len(paths), "heads": summ}
        print(f"[r2s_heads] {name}: {len(paths)} videos done", flush=True)
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, "r2s_heads.json")
    with open(f, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[r2s_heads] {f}")
    return f


def render(path, md_path):
    R = json.load(open(path))
    names = list(R["datasets"])
    fmt = lambda x: "-" if x is None else f"{x:.2f}"
    md = [f"# Real to sim G4: head semantics ({' vs '.join(names)})", "",
          "Onsets as prim_rules defines them (label onsets, no label delay). Per min: ego video minutes / visible "
          "target-track minutes. Kinematics: median at o - 2 s / o / o + 2 s (all frames: median [q25, q75]).", "",
          "| head | dataset | units | onsets | per min | per 100 units | units with onset | median dur s | 3D at onset |",
          "|---|---|---|---|---|---|---|---|---|"]
    for H in R["heads"]:
        for n in names:
            s = R["datasets"][n]["heads"].get(H)
            if s:
                md.append(f"| {H} | {n} | {s['units']} | {s['onsets']} | {s['per_min']:.3f} | {s['per_100_units']:.1f}"
                          f" | {s['units_with_onset']} | {fmt(s['dur_s_median'])} | {s['has3d']:.2f} |")
    md += ["", "| head | quantity | " + " | ".join(f"{n} -2 s / 0 / +2 s | {n} all" for n in names) + " |",
           "|---|---|" + "---|---|" * len(names)]
    for H in R["heads"]:
        qs = (EGO_Q if ":" not in H else AG_Q)
        for q in qs:
            cells = []
            for n in names:
                s = R["datasets"][n]["heads"].get(H)
                if not s or q not in s["at"]:
                    cells += ["-", "-"]
                    continue
                cells.append(" / ".join(fmt(s["at"][q][str(d)]["median"]) for d in R["offsets_frames"]))
                al = s["all"].get(q) or {}
                cells.append(f"{fmt(al.get('median'))} [{fmt(al.get('q25'))}, {fmt(al.get('q75'))}]")
            md.append(f"| {H} | {q} | " + " | ".join(cells) + " |")
    with open(md_path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", default=[], help="name=<dataset root>[:<wod3d npz folder>]")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--min_box_h", type=float, default=0.03, help="as the runs' --pr_min_box_h")
    ap.add_argument("--max_videos", type=int, default=0, help="debug: the first N videos per dataset")
    ap.add_argument("--render", default="")
    ap.add_argument("--md", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "paper",
                                                 "r2s_heads.md"))
    a = ap.parse_args()
    if a.render:
        render(a.render, a.md)
        return
    if not a.data or not a.out:
        ap.error("--data and --out (or --render)")
    f = compute(a)
    render(f, os.path.join(a.out, "r2s_heads.md"))


if __name__ == "__main__":
    main()
