"""Failure cases of the junction-approach brakes, for checking by eye (2026-12-05; the user: visualise the failures).
After event_keep: the perception predicate inv1:t_junction<2 (invented from the boxes) fires near signalised
junctions but hardly before the approach brakes, which happen at unsignalised junctions (all-way stop, side road).

Per test onset of the head (default AV-Brake) with its cause (`brake_causes`): the SUMO truth (time / distance to
the stop line, the junction control, the main / side road, must yield), the perception predicates of --fv_spec
(concept_loop spec; e.g. inv1:t_junction<2) and the traffic light box. Counts per cause x control x "the perception
predicate fired in the 3 s before the onset". Cases: up to --fv_num per group (missed = the predicate silent before
the onset; controls = fired), each one image: keyframes 3 / 2 / 1 / 0.5 s before and at the onset (top view and
camera view with the GT boxes, `synth/sumo/render.render`; under the title the truth and the predicates, red =
false) and a timeline of the last 6 s (truth time to the junction, the predicates, a light box, must yield, speed,
the brake). Optionally an mp4 per case (--fv_video True).

    ./run_roadpp_docker.sh --gpu none --fail_viz -- --exp sumo_ped_l1 --machine dgx-jing --fv_spec <spec.json>
Writes <output_dir>/sync/<time>_fail_viz/fail_viz.md, cases/*.png (and *.mp4).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import gzip
import json
import random
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TARGET = ("approach, turning", "pedestrian ahead (no R1)", "approach, straight", "in junction, turning",
          "red / amber light", "slower lead", "car following", "R3 lead brakes (injected)", "R1 pedestrian (injected)",
          "open road", "in junction, straight", "after junction")
KEYS_S = (3.0, 2.0, 1.0, 0.5, 0.0)
LOOK = 30                                   # frames before the onset the perception predicate may fire


# ---------------------------------------------------------------- per video (worker)
_W = {}


def _winit(cfg):
    _W.update(cfg)
    from src.exp_roadpp import prim_rules as pr
    pr._init(cfg["labels"], cfg["vocab"], cfg["ego_labels"], cfg["head"], 1.0, cfg["names"], (), None, cfg["inv"],
             cfg["names_prim"], cfg.get("truth"), bool(cfg.get("truth")))


def video_cases(path):
    """Onsets of one video with their truth and predicate series (around each onset)."""
    from src.exp_roadpp import concept_loop as cl, prim_rules as pr
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, pr._G["labels"])
    onsets = pr.head_onsets(ego, pr._G["head"], T)
    if not onsets:
        return []
    lead_ttc = np.full(T, np.nan)            # perceived (p6): the TTC of the nearest vehicle in the ego's lane
    if pr._G.get("truth"):
        pr.add_headway(vid, T, agents)
        recs = [r for r in agents.values() if r["group"] == "veh" and "dq" in r]
        if recs:
            qs = [{**pr.agent_quantities(r["box"]), **r["dq"]} for r in recs]
            present = np.stack([~np.isnan(q["h"]) for q in qs])
            idx = pr.select_index(qs, present, "lead")
            for t_ in np.nonzero(idx >= 0)[0]:
                lead_ttc[t_] = qs[idx[t_]]["ttc"][t_]
    X = pr.video_atoms(T, agents, ego, pr._G["vocab"], pr._G["ego_labels"])
    P = pr.inv_cols(X, pr._G["names_prim"], pr._G["inv"]) if pr._G["inv"] else np.zeros((T, 0), bool)
    tl = np.zeros(T, bool)
    for r in agents.values():
        if r["group"] == "tl":
            tl |= ~np.isnan(r["box"][:, 3])
    wpath = Path(_W["dataset"]) / "meta" / "world" / f"{vid}.json.gz"
    spec = cl.map_spec(_W["dataset"], vid)
    if wpath.exists():
        with gzip.open(wpath, "rt") as fh:
            Q = cl.world_quantities(json.load(fh), spec, cl.ego_route(_W["dataset"], vid))
    else:
        Q = np.full((T, len(cl.QUANT)), np.nan, dtype=np.float32)
    Qf = np.full((T, len(cl.QUANT)), np.nan, dtype=np.float32)
    Qf[:min(T, len(Q))] = Q[:T]
    q = lambda n: Qf[:, cl.QUANT.index(n)]
    with np.errstate(invalid="ignore"):
        must = (q("jc_allway") > 0.5) | ((q("jc_priority") > 0.5) & (q("ego_main_road") < 0.5)) | (q("tl_red") > 0.5)
    active = np.array([pr._G["head"] in ego[t] for t in range(T)])
    out = []
    for o in onsets:
        lo, hi = max(0, o - 60), min(T, o + 21)
        ctrl = spec.get("control") if spec else None
        main = q("ego_main_road")[o]
        out.append({"vid": vid, "onset": int(o), "T": T, "control": ctrl,
                    "road": "-" if main != main else ("main" if main > 0.5 else "side"),
                    "fired": {pd["name"]: bool(P[max(0, o - LOOK):o, j].any()) for j, pd in enumerate(pr._G["inv"])},
                    "series": {"t": list(range(lo, hi)), "t_junction": q("t_junction")[lo:hi].tolist(),
                               "to_junction": q("to_junction")[lo:hi].tolist(), "speed": q("speed")[lo:hi].tolist(),
                               "must_yield": must[lo:hi].astype(int).tolist(), "tl_box": tl[lo:hi].astype(int).tolist(),
                               "turn_deg": q("ego_turn_deg")[lo:hi].tolist(),
                               "ttc_truth": q("lead_ttc")[lo:hi].tolist(), "ttc_lead": lead_ttc[lo:hi].tolist(),
                               "turn_next": np.nan_to_num(q("ego_turn_next")[lo:hi], nan=0).astype(int).tolist(),
                               "brake": active[lo:hi].astype(int).tolist(),
                               **{pd["name"]: P[lo:hi, j].astype(int).tolist()
                                  for j, pd in enumerate(pr._G["inv"])}}})
    return out


def keyframe_lines(case, frame0):
    """title_rich lines of one keyframe (0-based frame0): the truth and the predicates, red = false."""
    s = case["series"]
    i = s["t"].index(frame0) if frame0 in s["t"] else None
    if i is None:
        return []
    g, r, k = "#2ca02c", "#d62728", "#222222"
    tj = s["t_junction"][i]
    dj = s["to_junction"][i]
    lines = [[("truth: ", k), (f"{tj:.1f} s / {dj:.0f} m to the stop line" if tj == tj else "not approaching", k),
              (f", speed {s['speed'][i]:.1f} m/s", k)],
             [("junction: ", k), (f"{case['control']}, {case['road']} road", k), (" -> must yield" if
              s["must_yield"][i] else " -> has way", r if s["must_yield"][i] else g)],
             [("light box: ", k), ("visible" if s["tl_box"][i] else "none", g if s["tl_box"][i] else r)]]
    td = s["turn_deg"][i] if "turn_deg" in s else float("nan")
    lines.append([("route: ", k), ("straight" if td == td and abs(td) <= 30 else ("turn left" if td == td and td > 0
                  else "turn right" if td == td else "-"), k)])
    for n in case["fired"]:
        v = s[n][i]
        lines.append([(f"{n}: ", k), ("TRUE" if v else "false", g if v else r)])
    if "rules_R" in s:
        v = s["rules_R"][i]
        lines.append([("rules R: ", k), ("ALARM" if v else "silent", g if v else r)])
    if "rules_R+timing" in s:
        v = s["rules_R+timing"][i]
        lines.append([("rules R + timing: ", k), ("ALARM" if v else "silent", g if v else r)])
    if "gbm" in s and s["gbm"]:
        sc = s["gbm"][i] if i < len(s["gbm"]) else float("nan")
        on = sc == sc and sc >= case.get("gbm_thr", 1.0)
        lines.append([("GBM: ", k), (f"{sc:.2f} ({'ALARM' if on else 'silent'})", g if on else r)])
    if s["brake"][i]:
        lines.append([("AV-Brake active", r)])
    return lines


FONT = 1.4          # text scale of the rendered views (readable at full size)


def timeline_image(case, width):
    """(PIL image of the case's timeline at the given width, function t (frame, 0-based) -> x pixel)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    s = case["series"]
    o = case["onset"]
    t = (np.array(s["t"]) - o) / 10
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#e377c2", "#8c564b"]
    rule_rows = []                       # (series key, label, colour) of every literal of the rules that alarmed
    for k, rf in enumerate(case.get("rules_fired", [])):
        col = palette[k % len(palette)]
        for key, nm in rf["atoms"]:
            rule_rows.append((key, (nm if len(nm) <= 48 else nm[:45] + "..."), col))
    rows = [("brake onset (GT)", "#d62728")] \
        + ([("rules_R", "#17becf")] if "rules_R" in s else []) \
        + ([("rules_R+timing", "#0b6e78")] if "rules_R+timing" in s else []) \
        + ([("gbm_alarm", "#8c564b")] if "rules_R" in s else []) \
        + [(key, col) for key, _l, col in rule_rows] \
        + [(n, "#7f7f7f") for n in case["fired"]] + [("tl_box", "#7f7f7f"), ("must_yield", "#7f7f7f")] \
        + ([("turn_next", "#7f7f7f")] if "turn_next" in s else [])          # inputs in grey: colour = a rule's literal
    labels = {key: lab for key, lab, _c in rule_rows}
    colours = {key: col for key, _l, col in rule_rows}
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(18, 3.0 + 0.28 * len(rows)), sharex=True,
                                  gridspec_kw={"height_ratios": [0.35 * len(rows), 2.2]})
    for k_, (n, col) in enumerate(rows):
        if n == "brake onset (GT)":      # an event: one key frame at its start, no range
            b = np.array(s["brake"], int)
            starts = np.nonzero(np.diff(np.r_[0, b]) == 1)[0]
            ax0.scatter(t[starts], np.full(len(starts), k_), marker="v", s=90, color=col, zorder=3)
            for x in t[starts]:
                ax0.axvline(x, color=col, lw=0.8, alpha=0.4)
            continue
        v = np.array(s[n], bool)
        ax0.fill_between(t, k_ - 0.3, k_ + 0.3, where=v, color=col, step="mid")
    ax0.set_yticks(range(len(rows)))
    ax0.set_yticklabels([labels.get(n, n) for n, _c in rows], fontsize=9)
    for tick, (n, _c) in zip(ax0.get_yticklabels(), rows):
        if n in colours:
            tick.set_color(colours[n])
    ax0.set_ylim(-0.6, len(rows) - 0.4)
    ax0.invert_yaxis()
    ax0.axvline(0, color="k", ls="--", lw=1)
    ax0.set_title(f"{case['vid']} onset f{o + 1} | cause: {case['cause']} | control: {case['control']}, "
                  f"{case['road']} road | group: {case['group']}", fontsize=12)
    tj = np.clip(np.array(s["t_junction"], float), 0, 8)
    ax.plot(t, tj, color="#1f77b4", lw=2, label="truth: s to the stop line (clip 8)")
    ax.plot(t, np.array(s["speed"], float) / 2, color="#7f7f7f", lw=1, label="speed / 2 (m/s)")
    if "ttc_truth" in s:                 # closing in on the lead: truth vs perceived (box depth, p6)
        ax.plot(t, np.clip(np.array(s["ttc_truth"], float), 0, 8), color="#2ca02c", lw=1.8,
                label="truth: TTC to the lead (s, clip 8)")
        ax.plot(t, np.clip(np.array(s["ttc_lead"], float), 0, 8), color="#2ca02c", lw=1.2, ls="--",
                label="perceived: TTC veh.lead (s, clip 8)")
    if s.get("gbm"):
        gs = np.array(s["gbm"], float)
        ax.plot(t[:len(gs)], gs * 8, color="#8c564b", lw=1.5, label="GBM score x 8")
        ax.axhline(case.get("gbm_thr", 0) * 8, color="#8c564b", ls=":", lw=1)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("s relative to the onset")
    ax.set_ylim(0, 8.5)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    W0 = fig.canvas.get_width_height()[0]
    x0 = ax.transData.transform((t[0], 0))[0]
    x1 = ax.transData.transform((t[-1], 0))[0]
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    im = Image.fromarray(buf)
    sc = width / W0
    im = im.resize((width, int(im.height * sc)))
    tt0, tt1 = s["t"][0], s["t"][-1]
    to_x = lambda f: int(round((x0 + (x1 - x0) * (f - tt0) / max(tt1 - tt0, 1)) * sc))
    return im, to_x


def render_case(job):
    """One case: the overview image (keyframes in a grid + the timeline), every keyframe at full size, and (video)
    an mp4 of 4 s before .. 1.5 s after the onset at full size, the timeline under every frame with a cursor."""
    case, out_png, dataset, video = job
    from PIL import Image, ImageDraw

    from src.exp_roadpp.synth.sumo import render as sr
    dataset = Path(dataset)
    o = case["onset"]
    stem = Path(out_png).with_suffix("")
    stem.mkdir(parents=True, exist_ok=True)
    tiles = []
    for ks in KEYS_S:
        f0 = o - int(round(ks * 10))
        if f0 < 0:
            continue
        fn = stem / f"key_{'onset' if ks == 0 else f'm{ks:.1f}s'}_f{f0 + 1}.png"
        title = [[(f"{case['vid']} f{f0 + 1}: " + ("ONSET" if ks == 0 else f"onset - {ks:.1f} s"), "#000000")]]
        sr.render(dataset, case["vid"], f0 + 1, fn, title_rich=title + keyframe_lines(case, f0), font_scale=FONT)
        tiles.append(Image.open(fn).convert("RGB"))
    # overview: keyframes 2 per row, each 1600 px wide, the timeline under them
    TW, cols = 1600, 2
    tiles = [im.resize((TW, int(im.height * TW / im.width))) for im in tiles]
    H = max((im.height for im in tiles), default=0)
    nrow = (len(tiles) + cols - 1) // cols
    tl_im, _to_x = timeline_image(case, TW * cols)
    canvas = Image.new("RGB", (TW * cols, H * nrow + tl_im.height), "white")
    for i, im in enumerate(tiles):
        canvas.paste(im, (TW * (i % cols), H * (i // cols)))
    canvas.paste(tl_im, (0, H * nrow))
    canvas.save(out_png)
    if video:
        with tempfile.TemporaryDirectory() as tmp:
            lo, hi = max(0, o - 40), min(case["T"] - 1, o + 15)
            tl_cache = {}
            for i, f0 in enumerate(range(lo, hi + 1)):
                fn = Path(tmp) / f"r{i:05d}.png"
                note = "ONSET" if f0 == o else f"onset {(f0 - o) / 10:+.1f} s"
                sr.render(dataset, case["vid"], f0 + 1, fn, note=note, title_rich=keyframe_lines(case, f0),
                          font_scale=FONT)
                fr = Image.open(fn).convert("RGB")
                if fr.width not in tl_cache:
                    tl_cache[fr.width] = timeline_image(case, fr.width)
                tim, to_x = tl_cache[fr.width]
                tim = tim.copy()
                x = to_x(f0)
                ImageDraw.Draw(tim).line([(x, 0), (x, tim.height)], fill=(220, 0, 0), width=4)
                out = Image.new("RGB", (fr.width, fr.height + tim.height), "white")
                out.paste(fr, (0, 0))
                out.paste(tim, (0, fr.height))
                out.save(Path(tmp) / f"v{i:05d}.png")
            subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-framerate", "5",
                            "-i", str(Path(tmp) / "v%05d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(stem / "clip.mp4")], check=True)
    return str(out_png)


# ---------------------------------------------------------------- main
def main():
    import glob
    from concurrent.futures import ProcessPoolExecutor

    from src.exp_roadpp import config, prim_rules as pr, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--fv_head", type=str, default="AV-Brake")
    parser.add_argument("--fv_spec", type=str, default="", help="concept_loop spec.json (perception predicates)")
    parser.add_argument("--fv_split", type=str, default="test")
    parser.add_argument("--fv_num", type=int, default=4, help="cases per group (cause x control x fired)")
    parser.add_argument("--fv_workers", type=int, default=12)
    parser.add_argument("--fv_video", type=str, default="True", help="an mp4 per case (full size, timeline cursor)")
    parser.add_argument("--fv_seed", type=int, default=0)
    parser.add_argument("--fv_controls", type=int, default=0,
                        help="detected onsets (R hit / fired) drawn per cause as controls (default: failures only)")
    parser.add_argument("--fv_by", type=str, default="timed", choices=("timed", "rules"),
                        help="failures of the final system R + timing corrector (timed, default) or of R alone")
    parser.add_argument("--fv_prim", type=str, default="",
                        help="prim_rules.json with onset_cases: groups by rule set R / GBM detection (else by --fv_spec)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    t0 = time.time()
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    split = json.loads((args.output_dir / "step_dataset_output" / "atoms" / "split.json").read_text())["splits"]
    paths = [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split[args.fv_split])
             if (dataset / "gt" / f"{v}_gt.json").exists()]
    ego_labels = [a for a in labels_json["av_action_labels"] if a != args.fv_head]
    train = [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split["train"])[:300]]
    with ProcessPoolExecutor(args.fv_workers, initializer=pr._init,
                             initargs=(labels_json, {}, ego_labels, args.fv_head, 1.0, [])) as ex:
        cnt = sum(ex.map(pr.label_counts, [p for p in train if Path(p).exists()], chunksize=8), Counter())
    vocab = {g: sorted(n for (gg, n), c in cnt.items() if gg == g and c >= pr.MIN_LABEL_FRAMES) for g in pr.GROUPS}
    names, neg_of = pr.atom_names(vocab, ego_labels)
    names_prim = names[:len(names) - len(neg_of)]
    inv = json.loads(Path(args.fv_spec).read_text())["preds"] if args.fv_spec else []
    causes = {}
    bc = sorted(glob.glob(str(args.output_dir / "sync" / "*_brake_causes" / "brake_causes.json")))
    if bc:
        for r in json.loads(Path(bc[-1]).read_text())["rows"]:
            causes[(r["vid"], int(r["onset"]) - 1)] = r["category"]

    def cause(vid, o):
        for d in (0, -1, 1, -2, 2):
            if (vid, o + d) in causes:
                return causes[(vid, o + d)]
        return "unknown"
    truth = None
    if (dataset / "meta" / "world").exists():      # the ego's speed (odometry) for the perceived TTC (p6)
        from src.exp_roadpp import concept_loop as cl_
        truth = {"world_dir": str(dataset / "meta" / "world"), "dataset": str(dataset),
                 "cache_dir": str(args.output_dir.parent / "concept_truth_cache" / cl_.VERSION / args.exp)}
        Path(truth["cache_dir"]).mkdir(parents=True, exist_ok=True)
    cfg = {"labels": labels_json, "vocab": vocab, "ego_labels": ego_labels, "head": args.fv_head, "names": names,
           "names_prim": names_prim, "inv": inv, "dataset": str(dataset), "truth": truth}
    cases = []
    with ProcessPoolExecutor(args.fv_workers, initializer=_winit, initargs=(cfg,)) as ex:
        for cs in ex.map(video_cases, paths, chunksize=4):
            cases += cs
    main_pred = inv[0]["name"] if inv else None
    pc = {}
    if args.fv_prim:
        for c in json.loads(Path(args.fv_prim).read_text()).get("onset_cases") or []:
            pc[(c["vid"], int(c["onset"]))] = c
    for c in cases:
        c["cause"] = cause(c["vid"], c["onset"])
        c["group"] = ("fired" if c["fired"].get(main_pred) else "missed") if main_pred else "-"
        p_ = pc.get((c["vid"], c["onset"]))
        if pc:
            if p_ is None:
                c["group"] = "-"
                continue
            dr, dg = p_.get("det_R"), p_.get("det_gbm")
            if args.fv_by == "timed" and p_.get("det_T"):        # the final system detects it: no failure
                dr = True
            o_ = c["onset"]
            br_s = np.array(c["series"]["brake"], int)               # other onsets in the window: an alarm in the
            others = [c["series"]["t"][i] for i in np.nonzero(np.diff(np.r_[0, br_s]) == 1)[0]]   # 2 s before one of
            others = [x for x in others if x != o_]                   # them is for it, not too early for this one
            early_ = any(o_ - 60 <= a < o_ - 20 and not any(a < x <= a + 20 for x in others)
                         for a in p_.get("alarm_R", []))
            c["group"] = "R hit" if dr else ("R late" if p_.get("late_R") else ("R early" if early_ else
                                             ("R missed, GBM hit" if dg else "both missed")))
            if "alarm_T" in p_:
                alT = set(p_["alarm_T"])
                c["series"]["rules_R+timing"] = [int(t in alT) for t in c["series"]["t"]]
            al = set(p_.get("alarm_R", []))
            c["series"]["rules_R"] = [int(t in al) for t in c["series"]["t"]]
            g_ = p_.get("gbm") or []
            c["series"]["gbm"] = g_[:len(c["series"]["t"])]
            c["gbm_thr"] = p_.get("gbm_thr", 1.0)
            br_ = c["series"]["brake"]
            c["series"]["gbm_alarm"] = [int(x >= c["gbm_thr"] and not br_[i]) for i, x in enumerate(c["series"]["gbm"])] \
                + [0] * (len(c["series"]["t"]) - len(c["series"]["gbm"]))     # no alarm while the head is active (as R)
            c["cands"], c["n_cands"] = p_.get("cands"), p_.get("n_cands")
            c["rules_fired"] = []
            for k, rf in enumerate(p_.get("rules_fired") or []):
                names_ = []
                for i, at in enumerate(rf["atoms"]):
                    key = f"rf{k}_{i}"
                    on_ = set(at["on"])
                    c["series"][key] = [int(t in on_) for t in c["series"]["t"]]
                    names_.append((key, at["name"]))
                c["rules_fired"].append({"rule": rf["rule"], "atoms": names_, "form": rf.get("form"),
                                         "theta": rf.get("theta"), "n_ev": rf.get("n_ev", 0)})
    print(f"[FV] {len(cases)} onsets on {len(paths)} {args.fv_split} videos; {time.time() - t0:.0f} s", flush=True)
    # counts
    tab = defaultdict(Counter)
    for c in cases:
        td_ = [x for x, b in zip(c["series"]["turn_deg"], c["series"]["t"]) if b == c["onset"] and x == x]
        route = "-" if not td_ else ("straight" if abs(td_[0]) <= 30 else "left" if td_[0] > 0 else "right")
        c["route"] = route
        tab[(c["cause"], c["control"], route)][c["group"]] += 1
    # sample cases per group (target causes)
    rng = random.Random(args.fv_seed)
    groups = defaultdict(list)
    for c in cases:
        if c["cause"] in TARGET and c["group"] != "-":
            groups[(c["cause"], c["group"]) if pc else (c["cause"], c["control"], c["group"])].append(c)
    picked = []
    hit_groups = ("R hit", "fired")              # detected: controls only on request (--fv_controls)
    for key in sorted(groups, key=lambda k: (TARGET.index(k[0]),) + tuple(str(x) for x in k[1:])):
        lst = groups[key]
        rng.shuffle(lst)
        is_hit = key[-1] in hit_groups
        picked += lst[:args.fv_controls if is_hit else args.fv_num]
    out = config.sync_dir(args, "fail_viz")
    (out / "cases").mkdir(exist_ok=True)
    jobs = []
    for i, c in enumerate(picked):
        tag = (f"{c['cause'].split(',')[0].split(' ')[0]}_{c['control']}_{c.get('route', '-')}_"
               f"{c['group'].replace(' ', '').replace(',', '_')}")
        jobs.append((c, str(out / "cases" / f"{i:03d}_{tag}_{c['vid']}_f{c['onset'] + 1}.png"), str(dataset),
                     args.fv_video == "True"))
    done = []
    with ProcessPoolExecutor(args.fv_workers) as ex:
        for p in ex.map(render_case, jobs):
            done.append(p)
    print(f"[FV] {len(done)} case images; {time.time() - t0:.0f} s", flush=True)
    md = [f"# Failure cases of the junction-approach brakes ({args.exp}, {args.fv_split}, head {args.fv_head})", "",
          f"Perception predicates (concept_loop, from the boxes): {', '.join(p['name'] for p in inv) or 'none'}. "
          f"Group: `fired` = {main_pred} true in the {LOOK / 10:.0f} s before the onset, `missed` = silent.", "",
          "## Onsets per cause x junction control x route", "",
          ("Groups: rule set R (" + args.fv_prim + ") / the GBM at R's FA/min detect the onset (2 s before)."
           if pc else ""), "",
          "| cause | control | route | onsets | " + " | ".join(sorted({g for v in tab.values() for g in v})) + " |",
          "|---|---|---|---|" + "---|" * len({g for v in tab.values() for g in v})]
    gnames = sorted({g for v in tab.values() for g in v})
    for key in sorted(tab, key=lambda k: (-sum(tab[k].values()))):
        n = sum(tab[key].values())
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {n} | " + " | ".join(str(tab[key][g]) for g in gnames) + " |")
    md += ["", f"## Cases ({len(done)}): keyframes 3 / 2 / 1 / 0.5 s before and at the onset, timeline of the last "
               f"6 s", ""]
    for c, (_c, p, _d, _v) in zip(picked, jobs):
        st = Path(p).with_suffix("").name
        md += [f"### {c['cause']} | {c['control']}, {c['road']} road, route {c.get('route', '-')} | {c['group']} | "
               f"{c['vid']} f{c['onset'] + 1}",
               "", f"![](cases/{Path(p).name})", ""]
        if c.get("cands") is not None:
            md += [f"Candidate rules holding in the 2 s before the onset: {c.get('n_cands', 0)}"
                   + (" (the best by val precision):" if c["cands"] else " - none."), ""]
            md += [f"- `{x['rule']}`: val P {x['val_precision']:.2f}, {x['val_onsets']} val onsets, LB "
                   f"{x['val_lb']:.2f} - {x['why']}" for x in c["cands"]]
            md.append("")
        md += [
               f"Full size: `cases/{st}/key_*.png`" + (f"; video (5 fps, 4 s before .. 1.5 s after): "
                                                      f"`cases/{st}/clip.mp4`" if args.fv_video == "True" else ""), ""]
    (out / "fail_viz.md").write_text("\n".join(md) + "\n")
    with open(out / "fail_viz.json", "w") as fh:
        json.dump([{k: v for k, v in c.items() if k != "series"} for c in cases], fh, indent=1)
    print("\n".join(md[:40]))
    print(f"[FV] {out}/fail_viz.md")


if __name__ == "__main__":
    main()
