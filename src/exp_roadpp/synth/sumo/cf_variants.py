"""Paired variants of the lead scene's test videos (2026-12-07; the user: the same situation, the same route, the ego's
speed and brakes all identical - once with the other vehicle, once without it, once with it in another lane, once in
the ego's lane - does the model's prediction change?). The ego is untouched (its labels are the ground truth of the
original video); only the other vehicle's box track ("<vid>-lead") is edited in the ground truth:
  orig       unchanged
  nocar      the lead removed (= the ego alone)
  otherlane  the lead's track moved sideways to the next lane: lateral offset X - median(X) + LANE_SHIFT m (depth,
             size and its own motion kept; the location label VehLane / OutgoLane -> OutgoLane)
  samelane   the lead's track centred in the ego's lane: X - median(X) (location label -> VehLane)
The SUMO camera has no pitch, so the horizon is the image centre and the depth of a box is exact from its bottom
(Z = F_Y * CAM_H / (y2 - 0.5)); a box moves by dX * F_X / Z (normalised image width). Train / val videos are the
source's unchanged; every test video gets the four variants "<vid>__<variant>" (world states, results and map entry
shared). The split goes to <output_dir>/step_dataset_output/atoms/split.json (prim_rules reads only that).

    build:      python -m src.exp_roadpp.synth.sumo.cf_variants --mode build --src <dataset> --src_split <split.json>
                    --out <dataset> --out_split <split.json>
    summarize:  python -m src.exp_roadpp.synth.sumo.cf_variants --mode summarize --prim <prim_rules.json> --out <dir>
                    [--causes <brake_causes.json of the source>]
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VARIANTS = ("orig", "nocar", "otherlane", "samelane")
LANE_SHIFT = 3.5          # m to the left


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def edit_video(data, vid, variant, labels):
    """The ground truth of one variant (data: the source's "data" dict; edited in place)."""
    from src.exp_roadpp.geo3d import CAM_H, F_X, F_Y
    if variant == "orig":
        return data
    uid = f"{vid}-lead"
    loc = {n: i for i, n in enumerate(labels["loc_labels"])}
    lane_ids = {loc[n] for n in ("VehLane", "OutgoLane", "IncomLane") if n in loc}
    new_loc = loc.get("VehLane" if variant == "samelane" else "OutgoLane")
    annos = [(f, k, a) for f, fr in data["frames"].items() for k, a in (fr.get("annos") or {}).items()
             if a.get("tube_uid") == uid]
    if variant == "nocar":
        for f, k, _a in annos:
            del data["frames"][f]["annos"][k]
        return data
    Zs, Xs = {}, {}
    for f, k, a in annos:
        x1, _y1, x2, y2 = a["box"]
        d = y2 - 0.5
        if d > 1e-3:
            Z = F_Y * CAM_H / d
            Zs[(f, k)], Xs[(f, k)] = Z, (0.5 - (x1 + x2) / 2) * Z / F_X
    if not Xs:
        return data
    med = float(np.median(list(Xs.values())))
    shift = (LANE_SHIFT if variant == "otherlane" else 0.0) - med
    for f, k, a in annos:
        if (f, k) not in Zs:                     # at / above the horizon: no depth, leave the box out
            del data["frames"][f]["annos"][k]
            continue
        Z, X = Zs[(f, k)], Xs[(f, k)]
        x1, y1, x2, y2 = a["box"]
        du = -shift * F_X / Z
        nx1, nx2 = x1 + du, x2 + du
        if nx2 <= 0 or nx1 >= 1:
            del data["frames"][f]["annos"][k]
            continue
        a["box"] = [max(0.0, nx1), y1, min(1.0, nx2), y2]
        if new_loc is not None:
            a["loc_ids"] = [new_loc if i in lane_ids else i for i in a.get("loc_ids", [])]
    return data


def build(args):
    src, out = Path(args.src), Path(args.out)
    labels = json.loads((src / "gt" / "label.json").read_text())
    split = json.loads(Path(args.src_split).read_text())["splits"]
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "gt" / "label.json").write_text(json.dumps(labels))
    maps = json.loads((src / "meta" / "maps.json").read_text())
    vmap, var = {}, {}
    for s in ("train", "val"):
        for vid in split[s]:
            _link(src / "gt" / f"{vid}_gt.json", out / "gt" / f"{vid}_gt.json")
            _link(src / "meta" / "world" / f"{vid}.json.gz", out / "meta" / "world" / f"{vid}.json.gz")
            if (src / "meta" / "results" / f"{vid}.json").exists():
                _link(src / "meta" / "results" / f"{vid}.json", out / "meta" / "results" / f"{vid}.json")
            vmap[vid] = maps["videos"].get(vid)
    test = []
    for vid in split["test"]:
        raw = json.loads((src / "gt" / f"{vid}_gt.json").read_text())
        for v in VARIANTS:
            nv = f"{vid}__{v}"
            data = edit_video(json.loads(json.dumps(raw["data"])), vid, v, labels)
            (out / "gt" / f"{nv}_gt.json").write_text(json.dumps({"vid": nv, "data": data}))
            _link(src / "meta" / "world" / f"{vid}.json.gz", out / "meta" / "world" / f"{nv}.json.gz")
            if (src / "meta" / "results" / f"{vid}.json").exists():
                _link(src / "meta" / "results" / f"{vid}.json", out / "meta" / "results" / f"{nv}.json")
            vmap[nv] = maps["videos"].get(vid)
            var[nv] = {"source": vid, "variant": v}
            test.append(nv)
    (out / "meta" / "maps.json").write_text(json.dumps({"maps": maps["maps"], "videos": vmap}))
    (out / "meta" / "cf_variants.json").write_text(json.dumps(var))
    Path(args.out_split).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_split).write_text(json.dumps({"splits": {"train": list(split["train"]), "val": list(split["val"]),
                                                           "test": test}}))
    print(f"[cf] {len(split['test'])} test videos x {len(VARIANTS)} variants -> {out}; split {args.out_split}")


def summarize(args):
    d = json.loads(Path(args.prim).read_text())
    causes = {}
    if args.causes and Path(args.causes).exists():
        for r in json.loads(Path(args.causes).read_text())["rows"]:
            causes[(r["vid"], int(r["onset"]) - 1)] = r["category"]
    cause = lambda vid, o: next((causes[(vid, o + dd)] for dd in (0, -1, 1, -2, 2) if (vid, o + dd) in causes),
                                "unknown")
    by = defaultdict(lambda: defaultdict(dict))          # source onset -> variant -> {system: detected}
    for c in d["onset_cases"]:
        if "__" not in c["vid"]:
            continue
        src, v = c["vid"].rsplit("__", 1)
        by[(src, c["onset"])][v] = {"R": bool(c["det_R"]), "T": bool(c.get("det_T")), "gbm": bool(c.get("det_gbm"))}
    ev = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))
    for vid, e in (d.get("video_events") or {}).items():
        if "__" not in vid:
            continue
        v = vid.rsplit("__", 1)[1]
        for sysn, cnt in e.items():
            ev[v][sysn] += np.asarray(cnt, float)
    md = ["# Paired variants of the lead scene: does the prediction change with the other vehicle?", "",
          "The ego (labels, speed, brakes) is identical in every variant; only the other vehicle's box track differs "
          "(orig / nocar: removed / otherlane: one lane to the left / samelane: centred in the ego's lane).", "",
          "## Events per variant (recall / event precision / false alarms per minute)", "",
          "| variant | onsets | R | R + timing | GBM |", "|---|---|---|---|---|"]
    f_ = lambda a: "-" if a[3] == 0 else (f"{a[2] / a[3]:.3f} / {a[0] / max(a[0] + a[1], 1):.3f} / "
                                         f"{a[1] / max(a[4] / 10 / 60, 1e-9):.2f}")
    for v in VARIANTS:
        e = ev.get(v, {})
        n = int(e["R"][3]) if "R" in e else 0
        md.append(f"| {v} | {n} | {f_(e['R']) if 'R' in e else '-'} | {f_(e['T']) if 'T' in e else '-'} | "
                  f"{f_(e['gbm']) if 'gbm' in e else '-'} |")
    md += ["", "## Paired onsets: the same ego brake, detected in one variant but not in another", "",
           "| system | orig vs nocar: only orig / only nocar | orig vs otherlane | orig vs samelane | "
           "nocar vs samelane |", "|---|---|---|---|---|"]
    pairs = (("orig", "nocar"), ("orig", "otherlane"), ("orig", "samelane"), ("nocar", "samelane"))
    for sysn in ("R", "T", "gbm"):
        cells = []
        for a, b in pairs:
            ca = sum(1 for k, x in by.items() if a in x and b in x and x[a][sysn] and not x[b][sysn])
            cb = sum(1 for k, x in by.items() if a in x and b in x and x[b][sysn] and not x[a][sysn])
            cells.append(f"{ca} / {cb}")
        md.append(f"| {sysn} | " + " | ".join(cells) + " |")
    md += ["", "## Recall per cause and variant (R + timing / GBM)", "",
           "| cause | onsets | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
    tab = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for (src, o), x in by.items():
        cz = cause(src, o)
        for v, r in x.items():
            t = tab[cz][v]
            t[0] += 1
            t[1] += r["T"]
            t[2] += r["gbm"]
    for cz in sorted(tab, key=lambda k: -max(t[0] for t in tab[k].values())):
        n = max(t[0] for t in tab[cz].values())
        md.append(f"| {cz} | {n} | " + " | ".join(
            f"{tab[cz][v][1] / max(tab[cz][v][0], 1):.2f} / {tab[cz][v][2] / max(tab[cz][v][0], 1):.2f}"
            if v in tab[cz] else "-" for v in VARIANTS) + " |")
    flips = [(k, x) for k, x in by.items() if "orig" in x and "nocar" in x and x["orig"]["T"] != x["nocar"]["T"]]
    md += ["", f"## Onsets whose R + timing detection differs between orig and nocar ({len(flips)})", ""]
    md += [f"- {src} f{o + 1} ({cause(src, o)}): orig {x['orig']['T']}, nocar {x['nocar']['T']}, "
           f"otherlane {x.get('otherlane', {}).get('T')}, samelane {x.get('samelane', {}).get('T')}"
           for (src, o), x in sorted(flips)[:40]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cf_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def why_eval(args):
    """The test brakes of a prim_rules run split by their but-for cause (sumo_gen --why_from: the source video
    re-simulated without each candidate): caused by the other vehicle / the other vehicle present but no cause (a
    distractor) / the red light / unverified; per group the recall of R, R + timing and the GBM."""
    d = json.loads(Path(args.prim).read_text())
    why = json.loads(Path(args.why).read_text())["events"]
    lab = {}
    for e in why:
        key = (e["vid"], int(e["t_brake"]) - 1)
        if e["status"] != "ok":
            lab[key] = "unverified (re-simulation differs)"
            continue
        ids = {c["id"] for c in e["causes"]}
        veh = [c for c in e["candidates"] if c["kind"] in ("lead", "junction_vehicle", "other_vehicle")]
        if any(c["kind"] in ("lead", "junction_vehicle", "other_vehicle") for c in e["causes"]):
            lab[key] = "caused by the other vehicle"
        elif "tl" in ids:
            lab[key] = "red light (other vehicle no cause)" if veh else "red light"
        elif veh:
            lab[key] = "other vehicle present, no cause (distractor)"
        else:
            lab[key] = "no other vehicle (junction only)"
    tab = defaultdict(lambda: [0, 0, 0, 0])
    miss = defaultdict(list)
    for c in d["onset_cases"]:
        k = next((lab[(c["vid"], c["onset"] + dd)] for dd in (0, -1, 1, -2, 2) if (c["vid"], c["onset"] + dd) in lab),
                 "no why record")
        t = tab[k]
        t[0] += 1
        t[1] += bool(c["det_R"])
        t[2] += bool(c.get("det_T"))
        t[3] += bool(c.get("det_gbm"))
        if c.get("det_gbm") and not c.get("det_T"):
            miss[k].append(f"{c['vid']} f{c['onset'] + 1}")
    md = ["# Brakes by their but-for cause: is the other vehicle a cause or a distractor?", "",
          f"prim_rules: {args.prim}; but-for causes: {args.why}.", "",
          "| group | onsets | R | R + timing | GBM | GBM only (R + timing missed) |", "|---|---|---|---|---|---|"]
    for k, (n, a, b, g) in sorted(tab.items(), key=lambda x: -x[1][0]):
        md.append(f"| {k} | {n} | {a / n:.2f} | {b / n:.2f} | {g / n:.2f} | {len(miss[k])} |")
    md += ["", "Onsets the GBM detects and R + timing misses, per group:", ""]
    md += [f"- {k}: " + ", ".join(v) for k, v in miss.items()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "why_eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("build", "summarize", "why_eval"))
    ap.add_argument("--why", default="", help="why_eval: meta/why_events.json of sumo_gen --why_from")
    ap.add_argument("--src", default="")
    ap.add_argument("--src_split", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--out_split", default="")
    ap.add_argument("--prim", default="")
    ap.add_argument("--causes", default="")
    args, _rest = ap.parse_known_args()
    {"build": build, "summarize": summarize, "why_eval": why_eval}[args.mode](args)


if __name__ == "__main__":
    main()
