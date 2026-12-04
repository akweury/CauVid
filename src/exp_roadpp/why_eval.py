"""Why did the ego brake? Which object each model blames, against the but-for causes of the simulation (2026-12-02,
the user: a structured causal attribution task, not VQA; the truth from SUMO, `synth/sumo/run.py --why_from`).

Truth (--we_truth): "injected" (default, 2026-12-02: the removal test of v1 mixed timing shifts into its causes, only
37% agreed with the rule log): the agents whose injected rule fired toward the brake (R1: each pedestrian that started
crossing in view, R3: the lead that started braking), several sufficient causes allowed, exact; "butfor": the
removal test below. With several causes, also the share of them among the first k blamed (k = their number).

Events: the ego's AV-Brake onsets of the source exp's test videos (<why dataset>/meta/why_events.json), with their
candidate objects (the lead, a junction vehicle, up to two pedestrians, the red light) and the but-for causes (the
brake is gone in the simulation without it). Main set: events with exactly one cause ("single"); also "several"
(a hit if the blamed object is any of the causes).

Attribution, the same for every model (the models trained on the source exp, never on this task): the model's
P(AV-Brake within 2 s) on the ego's rows of the --we_frames frames before the onset, with the candidate taken out
of the input (a vehicle / pedestrian: every atom of that agent removed and the roles pointing to it cleared; the red
light: its Red / Amber atoms turned Green, as the simulation's intervention; with box predicate atoms, `box_preds`,
the ego's are recomputed from the boxes without the removed agent's box, 2026-12-04: "the gap to the lead closes"
is the lead's evidence): the blamed object = the largest drop of
the mean probability. For the rules this is exact: the drop is the rules whose bodies the object made true.
Baselines: the lead if there is one (else the nearest), the nearest candidate, a random one.
Reported: top-1 accuracy per model and baseline, by cause kind; the share of causes the models can see (the agent is
in the labels); the models' P(brake) before the onset (did they predict the brake at all).

    ./run_roadpp_docker.sh --gpu 3 --why_eval -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --we_dataset sumo_maps_v8_why
Writes <output_dir>/sync/<time>_why_eval/why_eval.md / .json.
"""
import glob
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import config, rtpt_utils, rule_lab, rule_paper, step05, utils_data, utils_pipe
from src.exp_roadpp.baselines import atom_former
from src.exp_roadpp.synth.sumo import labels as sumo_labels

TMP = "__why__"


LOGIT_EPS = 1e-6
MODEL_METHODS = ("former", "rules", "former_logit", "rules_logit")
# paired comparisons of the significance section (a, b): a's top-1 against b's on the same events
PAIRS = (("rules", "former"), ("rules_logit", "former_logit"), ("rules", "lead_first"), ("former", "lead_first"),
         ("rules", "random"), ("former", "random"))
BOOT = 2000


def mcnemar(a, b):
    """Exact two-sided McNemar test of two paired 0/1 lists: (b01, b10, p) with b10 = a hit and b miss, b01 = the
    reverse; p = the two-sided binomial test of the discordant pairs (log space, safe for large n)."""
    b10 = sum(x and not y for x, y in zip(a, b))
    b01 = sum(y and not x for x, y in zip(a, b))
    n, k = b10 + b01, min(b10, b01)
    if n == 0:
        return b01, b10, 1.0
    log_c = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
    tail = sum(math.exp(log_c(i)) for i in range(k + 1))
    return b01, b10, min(1.0, 2 * tail)


def paired_ci(a, b, boot=BOOT, seed=0):
    """Accuracy difference mean(a) - mean(b) of two paired 0/1 lists and its 95% bootstrap interval (events
    resampled)."""
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    d = [int(x) - int(y) for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    return sum(d) / n, means[int(0.025 * boot)], means[int(0.975 * boot) - 1]


NEAR_M = 50.0          # the scene around the ego: agents within this distance (the candidates' pedestrian range)
DIAG_MODELS = ("rules", "former")
# bins of the complexity diagnosis: (field, label, [(lo, hi, text)]) with lo <= value <= hi
DIAG_BINS = (("n_cands", "candidates", [(1, 2, "1-2"), (3, 3, "3"), (4, 4, "4"), (5, 99, "5+")]),
             ("n_ped_cands", "pedestrian candidates", [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 99, "3+")]),
             ("n_ped_near", f"persons within {NEAR_M:.0f} m", [(0, 1, "0-1"), (2, 3, "2-3"), (4, 7, "4-7"),
                                                                (8, 999, "8+")]),
             ("n_veh_near", f"vehicles within {NEAR_M:.0f} m", [(0, 2, "0-2"), (3, 5, "3-5"), (6, 9, "6-9"),
                                                                 (10, 999, "10+")]))


def add_complexity(results, src):
    """Per event: the number of candidates / pedestrian candidates, and the persons / vehicles within NEAR_M of the
    ego 1 s before the onset (world state; None if it cannot be read)."""
    for r in results:
        r["n_cands"] = len(r["candidates"])
        r["n_ped_cands"] = sum(c["kind"] == "pedestrian" for c in r["candidates"])
        if "n_ped_near" in r:
            continue
        r["n_ped_near"] = r["n_veh_near"] = None
        try:
            with gzip.open(src / "meta" / "world" / f"{r['vid']}.json.gz", "rt") as fh:
                fr = json.load(fh)[max(0, r["t_brake"] - 11)]
            ego = fr["veh"]["ego"]
            near = lambda a: math.hypot(a["x"] - ego["x"], a["y"] - ego["y"]) <= NEAR_M
            r["n_ped_near"] = sum(near(a) for a in fr["ped"].values())
            r["n_veh_near"] = sum(near(a) for k, a in fr["veh"].items() if k != "ego")
        except (OSError, KeyError, IndexError, ValueError):
            pass


def diagnose(results, ranking, pick, eps=0.01):
    """Is a cause kind hard because the scene is complex (accuracy falls with the number of objects, fine with few)
    or because the models miss the concept (poor even with one candidate, the cause barely moves P)? On the
    single-cause events per cause kind (pedestrian, lead): top-1 per complexity bin with the chance level
    mean(1 / candidates); whom the misses blame; how often removing the true cause moves P(brake) by more than eps
    and its mean rank."""
    md, out = ["", "## Diagnosis: scene complexity or a missing concept? (single-cause events)", ""], {}
    for kind in ("pedestrian", "lead"):
        ev = [r for r in results if r["label"] == "single"
              and [c["kind"] for c in r["candidates"] if c["cause"]] == [kind]]
        if not ev:
            continue
        hit = {m: [bool((p := pick(r, m)) is not None and p["cause"]) for r in ev] for m in DIAG_MODELS}
        o = out[kind] = {"n": len(ev), "bins": {}, "miss_blames": {}, "reacts": {}, "mean_rank": {}}
        md += [f"### cause = {kind} ({len(ev)} events)", "",
               "| by | bin | n | rules | former | chance |", "|---|---|---|---|---|---|"]
        for field, label, bins in DIAG_BINS:
            for lo, hi, text in bins:
                idx = [i for i, r in enumerate(ev) if r.get(field) is not None and lo <= r[field] <= hi]
                if not idx:
                    continue
                acc = {m: sum(hit[m][i] for i in idx) / len(idx) for m in DIAG_MODELS}
                chance = sum(1 / max(ev[i]["n_cands"], 1) for i in idx) / len(idx)
                md.append(f"| {label} | {text} | {len(idx)} | {acc['rules']:.3f} | {acc['former']:.3f} | "
                          f"{chance:.3f} |")
                o["bins"][f"{field}={text}"] = {"n": len(idx), **acc, "chance": chance}
        md += ["", "| model | misses | the miss blames (kind: share) | the cause moves P by > "
               f"{eps} | mean rank of the cause |", "|---|---|---|---|---|"]
        for m in DIAG_MODELS:
            misses = [r for r, h in zip(ev, hit[m]) if not h]
            blamed = Counter()
            for r in misses:
                p = pick(r, m)
                blamed["none" if p is None else ("another " + p["kind"]) if p["kind"] == kind else p["kind"]] += 1
            cause = [next(c for c in r["candidates"] if c["cause"]) for r in ev]
            reacts = [c.get("drop") is not None and c["drop"][m] > eps for c in cause]
            ranks = [1 + next(i for i, c in enumerate(ranking(r, m)) if c["cause"]) for r in ev]
            share = ", ".join(f"{k} {v / max(len(misses), 1):.2f}" for k, v in blamed.most_common())
            md.append(f"| {m} | {len(misses)} | {share} | {sum(reacts) / len(ev):.3f} | {sum(ranks) / len(ev):.2f} |")
            o["miss_blames"][m] = dict(blamed)
            o["reacts"][m] = sum(reacts) / len(ev)
            o["mean_rank"][m] = sum(ranks) / len(ev)
        unseen = sum(not next(c for c in r["candidates"] if c["cause"])["seen"] for r in ev)
        md += ["", f"Causes not in the model input (no labels, cannot be blamed): {unseen}/{len(ev)}.", ""]
    md += ["Reading: accuracy high with few objects and falling with more -> complexity (start simple, a curriculum); "
           "poor already with 1-2 candidates and the cause rarely moving P -> the concept is missing (invent "
           "predicates)."]
    return md, out


def significance(results, pick):
    """Paired tests of the top-1 hits (McNemar + bootstrap CI of the difference) on the single-cause events, the
    single-cause events without a lead cause, and per cause kind (home advantage: is the gap one rule's)."""
    subsets = {"single": lambda r, kinds: r["label"] == "single",
               "single, no lead cause": lambda r, kinds: r["label"] == "single" and "lead" not in kinds}
    kinds_all = sorted({c["kind"] for r in results for c in r["candidates"] if c["cause"]})
    for k in kinds_all:
        subsets[f"single, cause {k}"] = lambda r, kinds, k=k: r["label"] == "single" and k in kinds
    md = ["", "Paired tests of the top-1 hits (same events): b10 = a right and b wrong, b01 = the reverse; exact "
          f"McNemar p (two-sided); difference a - b with a 95% bootstrap interval ({BOOT} resamples of the events).",
          "", "| subset | a | b | n | acc a | acc b | diff [95% CI] | b10 | b01 | McNemar p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for name, keep in subsets.items():
        rows = [r for r in results if keep(r, {c["kind"] for c in r["candidates"] if c["cause"]})]
        if not rows:
            continue
        hits = {m: [bool((p := pick(r, m)) is not None and p["cause"]) for r in rows]
                for m in {x for pair in PAIRS for x in pair}}
        for a, b in PAIRS:
            if name != "single" and (a, b) not in PAIRS[:2]:
                continue                        # subsets: the model pairs only
            b01, b10, p = mcnemar(hits[a], hits[b])
            d, lo, hi = paired_ci(hits[a], hits[b])
            n = len(rows)
            acc_a, acc_b = sum(hits[a]) / n, sum(hits[b]) / n
            md.append(f"| {name} | {a} | {b} | {n} | {acc_a:.3f} | {acc_b:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                      f"| {b10} | {b01} | {p:.2g} |")
            out.append({"subset": name, "a": a, "b": b, "n": n, "acc_a": acc_a, "acc_b": acc_b, "diff": d,
                        "ci": [lo, hi], "b10": b10, "b01": b01, "p": p})
    return md, out


def occluded(video, agent, tl_swap=None, tl_drop=()):
    """A copy of a stored video (`_video_cells` + roles / groups) without agent n (its cells; roles pointing to it
    cleared), or with tl_swap = (agent, {from atom: to atom}) applied to that agent's cells instead; tl_drop: atoms
    of that agent removed with the swap (its Red / Amber duration atoms, `duration.py`: the light is green, so no
    "red for 0-0.5 s" either)."""
    cells = video["cells"]
    out = dict(video)
    if tl_swap is not None:
        n, swap = tl_swap
        c = cells.clone()
        mine = c[:, 1] == n
        for a_from, a_to in swap.items():
            c[mine & (c[:, 2] == a_from), 2] = a_to
        if len(tl_drop):
            c = c[~(mine & torch.isin(c[:, 2], torch.as_tensor(list(tl_drop), dtype=c.dtype)))]
        out["cells"] = c
        return out
    out["cells"] = cells[cells[:, 1] != agent]
    if video.get("roles") is not None:
        r = video["roles"].clone()
        r[r == agent] = -1
        out["roles"] = r
    return out


def with_box_preds(video, ego, B, lo, hi):
    """A copy of a stored video whose ego box predicate atoms (atom indices lo..hi) are B (T, hi - lo) bool,
    on the frames the ego is seen (it holds a cell)."""
    c = video["cells"]
    T = video["shape"][0]
    mine = c[:, 1] == ego
    seen = torch.zeros(T, dtype=torch.bool)
    seen[c[mine][:, 0].long()] = True
    t, k = torch.nonzero(B & seen[:, None], as_tuple=True)
    new = torch.stack([t, torch.full_like(t, ego), k + lo], dim=1).to(c.dtype)
    c = torch.cat([c[~(mine & (c[:, 2] >= lo) & (c[:, 2] < hi))], new])
    out = dict(video)
    out["cells"] = c[torch.argsort((c[:, 0].long() * (1 << 20) + c[:, 1].long()) * (1 << 20) + c[:, 2].long())]
    return out


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--we_dataset", type=str, default="sumo_maps_v8_why")
    parser.add_argument("--we_rules", type=str, default="*_wpbase", help="rule-lab result stem (rule_lab dir)")
    parser.add_argument("--we_truth", type=str, default="injected", choices=("injected", "butfor"),
                        help="injected (default): the causes = the agents whose injected rule (R1 pedestrian, R3 "
                             "lead) fired toward this brake, from the rule log: exact, several sufficient causes "
                             "allowed; butfor: the removal test of the why dataset (single / several causes)")
    parser.add_argument("--we_source", type=str, default="sumo_maps_v8", help="the source dataset (world states)")
    parser.add_argument("--we_frames", type=int, default=10, help="frames before the onset the models are read")
    parser.add_argument("--we_from_json", type=str, default="",
                        help="an earlier why_eval.json: only the report (accuracies + paired tests) again from its "
                             "stored per-event drops, no models (CPU, seconds); its truth wins over --we_truth")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    if args.we_from_json:
        stored = json.loads(Path(args.we_from_json).read_text())
        args.we_truth = stored.get("truth") or args.we_truth
        print(f"[Why] report again from {args.we_from_json} ({len(stored['results'])} events, truth {args.we_truth})")
        return report(args, stored["results"])
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    why = json.loads((config.synthetic_dataset_path(args.machine, args.we_dataset) / "meta" / "why_events.json").read_text())
    if args.we_truth == "injected":
        events = [e for e in why["events"] if e.get("status") == "ok" and e.get("injected")]
    else:
        events = [e for e in why["events"] if e.get("status") == "ok" and e.get("label") in ("single", "several")]
    print(f"[Why] {len(events)} events with but-for causes ({Counter(e['label'] for e in events)})")

    training_data = step05.load_training_data(cfg)
    test_ids = set(rule_lab.add_test_videos(training_data, cfg))
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
    derived = rule_lab.Derived(rule_net, names)
    rule_files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.we_rules}.rules.pt")))
    if not rule_files:
        raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.we_rules}.rules.pt")
    scorer = rule_paper.RuleScorer(rule_files, rule_net, derived, 1, device)
    head = names.index("av:AV-Brake")
    k2 = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - 20))
    A_lab = training_data["num_label_atoms"]
    av = [i for i, n in enumerate(names[:A_lab]) if n.startswith("av:AV-")]
    tl_atoms = {n.split(":", 1)[1].lower(): i for i, n in enumerate(names[:A_lab]) if n.startswith("TL:")}
    green = tl_atoms.get("green")
    swap = {tl_atoms[k]: green for k in ("red", "amber") if k in tl_atoms and green is not None}
    tl_drop = [i for i, n in enumerate(names) if i >= A_lab and re.match(r"TL:(Red|Amber)\[", n)]   # duration atoms
    atoms = utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed", "test_atoms_compressed"))
    box_spec = step05.load_box_preds(cfg)
    bp_idx = [i for i, n in enumerate(names) if n.startswith("bp:")]
    test_boxes = None
    if box_spec is not None and bp_idx:
        bp_lo, bp_hi = bp_idx[0], bp_idx[-1] + 1
        assert bp_hi - bp_lo == step05.agent_boxp.num_atoms(box_spec), (bp_lo, bp_hi)
        test_boxes = torch.load(str(cfg["val_box_file"]).replace("val_boxes", "test_boxes"), map_location="cpu")
        print(f"[Why] box predicates: the ego's {bp_hi - bp_lo} atoms recomputed without each removed agent")

    def ego_box_preds(vid, video, ego, drop=None):
        tubes = {k: v for k, v in ((test_boxes or {}).get(vid) or {}).items() if k != drop}
        T, N = video["shape"]
        return step05.agent_boxp.box_atoms(box_spec, tubes, {None: ego}, T, N, vid)[:, ego]

    def probs(vid_key, frames, ego):
        rows = step05._video_rows(former, training_data, vid_key, frames.to(device), device)
        sel = rows["rows"][:, 1] == ego
        if not sel.any():
            return None
        pf = former.window_probs(former.forward_rows(rows))[sel][:, k2, head]
        pr = scorer(rows["inputs"][sel])[:, 0, head]
        # the probability saturates (a removed cause barely moves 0.99 if other cues remain): the logit does not
        lg = lambda q: torch.logit(q.float().clamp(LOGIT_EPS, 1 - LOGIT_EPS)).mean()
        return {"former": float(pf.mean()), "rules": float(pr.mean()),
                "former_logit": float(lg(pf)), "rules_logit": float(lg(pr))}

    results = []
    rtpt = rtpt_utils.start(f"why-{args.we_truth}", len(events))
    with torch.no_grad():
        for ev in tqdm(events, desc="Events"):
            rtpt_utils.step(rtpt, "events")
            vid, tb = ev["vid"], int(ev["t_brake"])
            if vid not in test_ids or vid not in atoms:
                continue
            video = training_data["videos"][vid]
            tube_of = step05.video_agent_ids(atoms[vid])               # {tube_uid: n}
            X = step05._video_from_cells(video, A_lab, "cpu")
            egos = torch.nonzero(X[:, :, av].any(dim=2).any(dim=0)).flatten()
            if len(egos) != 1:
                continue
            ego = int(egos[0])
            frames = torch.arange(max(1, tb - 1 - args.we_frames), tb - 1)
            if len(frames) == 0:
                continue
            base = probs(vid, frames, ego)
            if base is None:
                continue
            cands = []
            ev_cands = [dict(c) for c in ev["candidates"]]
            if args.we_truth == "injected":
                truth = {i["body_agent"] for i in ev["injected"]}
                kind_of = {"R1": "pedestrian", "R3": "lead"}
                for i in ev["injected"]:                    # a body agent outside the candidates joins them
                    if all(c["id"] != i["body_agent"] for c in ev_cands):
                        ev_cands.append({"kind": kind_of.get(i["rule"], "other"), "id": i["body_agent"]})
                for c in ev_cands:
                    c["cause"] = c["id"] in truth
                label = "single" if len(truth) == 1 else "several"
            else:
                label = ev["label"]
            for c in ev_cands:
                tube = f"{vid}-{sumo_labels.TL_ID}" if c["kind"] == "red_light" else f"{vid}-{c['id']}"
                n = tube_of.get(tube)
                entry = {"kind": c["kind"], "id": c["id"], "cause": bool(c["cause"]), "seen": n is not None}
                if n is not None:
                    if c["kind"] == "red_light":
                        training_data["videos"][TMP] = occluded(video, None, (n, swap), tl_drop)
                    else:
                        training_data["videos"][TMP] = occluded(video, n)
                        if test_boxes is not None:
                            training_data["videos"][TMP] = with_box_preds(
                                training_data["videos"][TMP], ego, ego_box_preds(vid, video, ego, tube), bp_lo, bp_hi)
                    p = probs(TMP, frames, ego)
                    entry["drop"] = {m: base[m] - p[m] for m in base} if p is not None else None
                cands.append(entry)
            training_data["videos"].pop(TMP, None)
            if not any(c["cause"] for c in cands):
                continue
            # distances for the nearest baseline, from the world state 1 s before the onset
            results.append({"vid": vid, "t_brake": tb, "label": label, "base": base, "candidates": cands,
                            "injected": ev.get("injected", [])})

    # the nearest-candidate baseline needs the distances: read them from the why dataset's source world states
    src = config.synthetic_dataset_path(args.machine, args.we_source)
    for r in results:
        wf = src / "meta" / "world" / f"{r['vid']}.json.gz"
        try:
            with gzip.open(wf, "rt") as fh:
                fr = json.load(fh)[max(0, r["t_brake"] - 11)]
            ego = fr["veh"]["ego"]
            for c in r["candidates"]:
                a = fr["veh"].get(c["id"]) or fr["ped"].get(c["id"])
                c["dist"] = (math.hypot(a["x"] - ego["x"], a["y"] - ego["y"]) if a is not None else
                             (fr.get("tl") or {}).get("dist", 1e9) if c["kind"] == "red_light" else 1e9)
        except (OSError, KeyError, IndexError):
            for c in r["candidates"]:
                c.setdefault("dist", 1e9)

    report(args, results)


def report(args, results):
    """The accuracies, baselines and paired tests of the blamed objects; writes why_eval.md / .json."""
    def ranking(r, how):
        """The candidates in the order the method blames them (unscored ones last for the models)."""
        cs = r["candidates"]
        if how in MODEL_METHODS:
            return sorted(cs, key=lambda c: -(c["drop"][how] if c.get("drop") else -1e9))
        if how == "lead_first":
            return sorted(cs, key=lambda c: (c["kind"] != "lead", c["dist"]))
        if how == "nearest":
            return sorted(cs, key=lambda c: c["dist"])
        out = list(cs)
        random.Random(f"{r['vid']}-{r['t_brake']}").shuffle(out)   # the same per event, every call
        return out

    def pick(r, how):
        rk = ranking(r, how)
        if how in MODEL_METHODS and (not rk or not rk[0].get("drop")):
            return None
        return rk[0] if rk else None

    methods = MODEL_METHODS + ("lead_first", "nearest", "random")
    acc = {m: Counter() for m in methods}
    by_kind = {m: defaultdict(Counter) for m in methods}
    for r in results:
        kinds = [c["kind"] for c in r["candidates"] if c["cause"]]
        for m in methods:
            p = pick(r, m)
            hit = bool(p is not None and p["cause"])
            acc[m][r["label"]] += hit
            acc[m][r["label"] + "_n"] += 1
            # the lead heuristic solves events with a lead cause: the single-cause events without one
            if r["label"] == "single" and "lead" not in kinds:
                acc[m]["nolead"] += hit
                acc[m]["nolead_n"] += 1
            # several causes: the share of them among the method's first k blamed (k = the number of causes)
            k = sum(c["cause"] for c in r["candidates"])
            if r["label"] == "several":
                acc[m]["recall_k"] += sum(c["cause"] for c in ranking(r, m)[:k]) / k
                acc[m]["recall_k_n"] += 1
            for k in set(kinds):
                by_kind[m][k]["hit"] += hit
                by_kind[m][k]["n"] += 1
    seen = sum(c["seen"] for r in results for c in r["candidates"] if c["cause"])
    causes = sum(c["cause"] for r in results for c in r["candidates"])
    n_single = sum(r["label"] == "single" for r in results)
    fmt = lambda h, n: f"{h / n:.3f} ({h}/{n})" if n else "-"
    out = {"events": len(results), "single": n_single, "causes_seen": seen, "causes": causes,
           "base_p_brake": {m: sum(r["base"][m] for r in results) / max(len(results), 1) for m in ("former", "rules")},
           "base_logit": {m: sum(r["base"][m + "_logit"] for r in results) / max(len(results), 1)
                          for m in ("former", "rules")},
           "accuracy": {m: {k: v for k, v in acc[m].items()} for m in methods},
           "by_kind": {m: {k: dict(v) for k, v in by_kind[m].items()} for m in methods}}
    truth_text = ("the agents of the injected rules that fired toward the brake (rule log: R1 pedestrian, R3 lead)"
                  if args.we_truth == "injected" else "the but-for causes (removal and re-simulation)")
    md = [f"# Why did the ego brake? Blamed object vs the truth: {truth_text}", "",
          f"{len(results)} events ({n_single} with a single cause); causes the models can see (in the labels) "
          f"{seen}/{causes}. Mean P(brake) before the onset: former {out['base_p_brake']['former']:.3f}, rules "
          f"{out['base_p_brake']['rules']:.3f}; mean logit: former {out['base_logit']['former']:.2f}, rules "
          f"{out['base_logit']['rules']:.2f}. Attribution: the largest drop of P(brake) when the object is taken out "
          f"of the input (the red light turned green).", "",
          "Methods: `former` / `rules` rank by the drop of the mean probability, `*_logit` by the drop of the mean "
          "logit (no saturation). Lift = top-1 (single) minus lead_first's.", "",
          "| method | top-1, single cause | lift over lead_first | single cause, no lead cause | "
          "top-1, several causes (any) | several causes: share found in top k |",
          "|---|---|---|---|---|---|"]
    lead_acc = acc["lead_first"]["single"] / max(acc["lead_first"]["single_n"], 1)
    md += [f"| {m} | {fmt(acc[m]['single'], acc[m]['single_n'])} | "
           + (f"{acc[m]['single'] / acc[m]['single_n'] - lead_acc:+.3f}" if acc[m]["single_n"] else "-") + " | "
           + f"{fmt(acc[m]['nolead'], acc[m]['nolead_n'])} | {fmt(acc[m]['several'], acc[m]['several_n'])} | "
           + (f"{acc[m]['recall_k'] / acc[m]['recall_k_n']:.3f}" if acc[m]["recall_k_n"] else "-") + " |"
           for m in methods]
    kinds = sorted({k for m in methods for k in by_kind[m]})
    md += ["", "By cause kind (all events with that kind among the causes):", "",
           "| method | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    md += [f"| {m} | " + " | ".join(fmt(by_kind[m][k]["hit"], by_kind[m][k]["n"]) for k in kinds) + " |" for m in methods]
    sig_md, out["significance"] = significance(results, pick)
    md += sig_md
    add_complexity(results, config.synthetic_dataset_path(args.machine, args.we_source))
    sig_md, out["diagnosis"] = diagnose(results, ranking, pick)
    md += sig_md
    out["truth"] = args.we_truth
    rep = config.sync_dir(args, f"why_eval_{args.we_truth}")
    utils_data.save_json({**out, "results": results}, rep / "why_eval.json")
    (rep / "why_eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Why] {rep}/why_eval.md / .json")


if __name__ == "__main__":
    main()
