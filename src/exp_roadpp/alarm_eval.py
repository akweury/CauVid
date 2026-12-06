"""Alarm-level evaluation of the rules and the AtomFormer (2026-12-03, the user: the rules' scores are step-like and
low most of the time, the former's smooth and high; can that be a strength?). Compares the models as alarm systems at
their own operating points, not by the shape of the score.

Per head, on the test videos, every at-risk row (video, agent, frame) gets P(onset within the clause window) from the
former, the rules and a fusion (mean of the two normalized ranks). Then:
  alarms      at a threshold, the flagged rows of one agent; runs closer than --ae_gap frames merge into one alarm.
              An alarm with a hit row (an onset within the window) is true, else a false alarm.
  budget      false alarms per at-risk agent-minute (FA/min). The threshold per budget is chosen on the other half of
              the test videos (2-fold cross-fit), so no model sees its own test half.
  recall      onsets with a flagged hit row / onsets
  lead        onset - the first flagged hit row (s), median over the detected onsets
  chatter     up-crossings of the threshold within a detected onset's hit rows (1 = stable)
  FA length   mean length of the false alarms (s)
Row level: AP, Brier, log loss, ECE (10 bins), mean score vs the base rate, the number of distinct scores (ties) and
the share of rows on the most common score, precision of the top 1 / 5 / 10 / 20 % rows (coverage - risk).

    ./run_roadpp_docker.sh --gpu 3 --alarm_eval -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --ae_rules '*_wpworld'
Writes <output_dir>/sync/<time>_alarm_eval/alarm_eval.md / .json.
"""
import glob
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import (config, former_clips, rtpt_utils, rule_lab, rule_paper, step05, step05_mine, utils_data,
                            utils_pipe)
from src.exp_roadpp.baselines import atom_former

MODELS = ("former", "rules", "fusion")
COVERAGES = (0.01, 0.05, 0.10, 0.20)
EPS = 1e-6


# ---------------------------------------------------------------- pure functions (numpy, unit-testable)
def rank01(s):
    """Normalized average ranks in [0, 1] (ties share their rank)."""
    order = np.argsort(s, kind="stable")
    ss = s[order]
    _, start, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = start + (counts - 1) / 2.0
    r = np.empty(len(s))
    r[order] = np.repeat(avg, counts)
    return r / max(len(s) - 1, 1)


class Rows:
    """The at-risk rows of one head, sorted by (video, agent, frame), with their onset ids."""

    def __init__(self, video, n, t, y, onset):
        o = np.lexsort((t, n, video))
        self.order = o
        self.video, self.n, self.t, self.y = video[o], n[o], t[o].astype(np.int64), y[o].astype(bool)
        self.track = np.unique(np.stack([self.video, self.n], 1), axis=0, return_inverse=True)[1].reshape(-1)
        hit = np.nonzero(self.y)[0]
        key = np.stack([self.video[hit], self.n[hit], onset[o][hit]], 1)
        uniq, ev = np.unique(key, axis=0, return_inverse=True)
        self.hit, self.ev, self.n_events = hit, ev.reshape(-1), len(uniq)
        self.onset = onset[o].astype(np.int64)

    def subset(self, mask):
        """The rows (in the sorted order) of some videos, as a new Rows."""
        return Rows(self.video[mask], self.n[mask], self.t[mask], self.y[mask], self.onset[mask])


def runs(track, t, flag, gap):
    """Run id per flagged row (-1 elsewhere): flagged rows of one track closer than `gap` frames form one run."""
    f = np.nonzero(flag)[0]
    rid = np.full(len(flag), -1)
    if not len(f):
        return rid, 0
    new = np.ones(len(f), bool)
    new[1:] = (track[f[1:]] != track[f[:-1]]) | (t[f[1:]] - t[f[:-1]] > gap)
    rid[f] = np.cumsum(new) - 1
    return rid, int(new.sum())


def at_threshold(R, s, thr, gap, fps=10):
    """Alarm counts of the scores s (sorted like R) at a threshold."""
    flag = s >= thr
    rid, n_runs = runs(R.track, R.t, flag, gap)
    f = rid >= 0
    true_run = np.zeros(n_runs, bool)
    true_run[rid[f & R.y]] = True
    fa = int(n_runs - true_run.sum())
    # FA length: first and last frame of each false run
    first = np.full(n_runs, np.iinfo(np.int64).max)
    last = np.full(n_runs, -1)
    np.minimum.at(first, rid[f], R.t[f])
    np.maximum.at(last, rid[f], R.t[f])
    fa_len = ((last - first + 1)[~true_run] / fps).tolist()
    # onsets: detected if a hit row is flagged; lead from the first flagged hit row; chatter = up-crossings in hit rows
    hf = flag[R.hit]
    det = np.zeros(R.n_events, bool)
    det[R.ev[hf]] = True
    first_hit = np.full(R.n_events, np.iinfo(np.int64).max)
    np.minimum.at(first_hit, R.ev[hf], R.t[R.hit][hf])
    onset_of = np.zeros(R.n_events, np.int64)
    onset_of[R.ev] = R.onset[R.hit]
    lead = ((onset_of - first_hit)[det] / fps).tolist()
    # hit rows of one onset are consecutive in the sorted order (one track, the frames before the onset)
    h_t, h_ev = R.t[R.hit], R.ev
    up = hf.copy()
    if len(hf) > 1:
        same = (h_ev[1:] == h_ev[:-1]) & (h_t[1:] - h_t[:-1] == 1)
        up[1:] &= ~(same & hf[:-1])
    chatter = np.bincount(h_ev, weights=up, minlength=R.n_events)[det].tolist()
    return {"fa": fa, "alarms": n_runs, "detected": int(det.sum()), "events": R.n_events, "lead": lead,
            "chatter": chatter, "fa_len": fa_len}


def thresholds(s, k=150):
    """Candidate thresholds: the distinct scores at k quantiles plus the top distinct scores (low budgets)."""
    u = np.unique(s)
    if len(u) <= 2 * k:
        return u
    q = np.unique(np.quantile(s, np.linspace(0, 1, k)))
    return np.unique(np.concatenate([q, u[-k:]]))


def fa_curve(R, s, gap, minutes):
    """(thresholds, FA/min, detected onsets) over the candidate thresholds, high to low."""
    thr = thresholds(s)[::-1]
    fa, det = np.zeros(len(thr)), np.zeros(len(thr), int)
    for i, th in enumerate(thr):
        flag = s >= th
        rid, n_runs = runs(R.track, R.t, flag, gap)
        fa[i] = (n_runs - len(np.unique(rid[(rid >= 0) & R.y]))) / max(minutes, EPS)
        det[i] = len(np.unique(R.ev[flag[R.hit]]))
    return thr, fa, det


def pick_threshold(curve, budget):
    """The threshold with the most detected onsets at <= budget FA/min (ties: the higher threshold); none: inf."""
    thr, fa, det = curve
    ok = np.nonzero(fa <= budget)[0]
    if not len(ok):
        return np.inf
    return float(thr[ok[np.argmax(det[ok])]])


def calibration(p, y, bins=10):
    p = np.clip(p, EPS, 1 - EPS)
    yb = y.astype(float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(abs(p[idx == b].mean() - yb[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
    return {"brier": float(((p - yb) ** 2).mean()), "logloss": float(-(yb * np.log(p) + (1 - yb) * np.log(1 - p)).mean()),
            "ece": float(ece), "mean_p": float(p.mean()), "base_rate": float(yb.mean())}


def platt_fit(p, y, iters=50):
    """(a, b) of sigmoid(a logit(p) + b) by Newton on the log loss (a = 1 / temperature)."""
    x = np.log(np.clip(p, EPS, 1 - EPS)) - np.log(np.clip(1 - p, EPS, 1 - EPS))
    X = np.stack([x, np.ones_like(x)], 1)
    yb = y.astype(float)
    wv = np.zeros(2)
    wv[0] = 1.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-np.clip(X @ wv, -50, 50)))
        g = X.T @ (q - yb)
        H = (X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        wv -= step
        if np.abs(step).max() < 1e-8:
            break
    return wv


def platt_apply(p, wv):
    x = np.log(np.clip(p, EPS, 1 - EPS)) - np.log(np.clip(1 - p, EPS, 1 - EPS))
    return 1 / (1 + np.exp(-np.clip(wv[0] * x + wv[1], -50, 50)))


def average_precision(s, y):
    o = np.argsort(-s, kind="stable")
    yy = y[o].astype(float)
    if yy.sum() == 0:
        return float("nan")
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def row_stats(s, y, calibrated):
    vals, counts = np.unique(np.round(s, 6), return_counts=True)
    o = np.argsort(-s, kind="stable")
    out = {"ap": average_precision(s, y), "distinct": int(len(vals)), "mode_share": float(counts.max() / len(s)),
           "prec_top": {str(c): float(y[o[:max(1, int(c * len(s)))]].mean()) for c in COVERAGES}}
    if calibrated:
        out.update(calibration(s, y))
    return out


def evaluate_head(R, scores, budgets, gap, fps=10, seed=0):
    """Alarm metrics of every model at every budget, 2-fold cross-fit over the videos."""
    vids = np.unique(R.video)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(vids, rng.permutation(len(vids)) % 2))
    fold = np.array([fold_of[v] for v in R.video])
    parts = [(R.subset(fold == f), fold == f) for f in (0, 1)]
    minutes = [len(P.t) / fps / 60 for P, _ in parts]
    out = {"events": R.n_events, "minutes": len(R.t) / fps / 60, "rows": len(R.t), "models": {}}
    for m, s in scores.items():
        s = s[R.order]
        res = {"row": row_stats(s, R.y, m != "fusion"), "budget": {}}
        if m != "fusion":
            # recalibrated (Platt / temperature + bias), fit on the other half of the videos: does the gap remain?
            cal = np.empty(len(s))
            for f in (0, 1):
                mt, mc = parts[1 - f][1], parts[f][1]
                cal[mc] = platt_apply(s[mc], platt_fit(s[mt], R.y[mt]))
            res["row"]["platt"] = calibration(cal, R.y)
        curves = [fa_curve(parts[f][0], s[parts[f][1]], gap, minutes[f]) for f in (0, 1)]
        for b in budgets:
            agg = defaultdict(list)
            cnt = defaultdict(int)
            for f in (0, 1):
                (Pt, mt), (Pc, mc) = parts[1 - f], parts[f]      # threshold on the other half, test on this one
                thr = pick_threshold(curves[1 - f], b)
                r = at_threshold(Pc, s[mc], thr, gap, fps)
                for k in ("fa", "alarms", "detected", "events"):
                    cnt[k] += r[k]
                for k in ("lead", "chatter", "fa_len"):
                    agg[k] += r[k]
            res["budget"][str(b)] = {
                "recall": cnt["detected"] / max(cnt["events"], 1), "fa_per_min": cnt["fa"] / max(out["minutes"], EPS),
                "precision": (cnt["alarms"] - cnt["fa"]) / max(cnt["alarms"], 1), **cnt,
                "lead_median": float(np.median(agg["lead"])) if agg["lead"] else float("nan"),
                "chatter_mean": float(np.mean(agg["chatter"])) if agg["chatter"] else float("nan"),
                "fa_len_mean": float(np.mean(agg["fa_len"])) if agg["fa_len"] else float("nan")}
        out["models"][m] = res
    return out


# ---------------------------------------------------------------- report
def _mean(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else float("nan")


def report(heads_out, budgets, main_budget, gap, header):
    f3 = lambda x: "-" if x != x else f"{x:.3f}"
    f2 = lambda x: "-" if x != x else f"{x:.2f}"
    hs = [h for h, o in heads_out.items() if o["events"] > 0]
    md = [header, "",
          f"{len(hs)} heads. Alarm = flagged rows of one agent (gaps <= {gap} frames merge). Budget = false alarms per "
          "at-risk agent-minute; threshold chosen on the other half of the test videos (2-fold). Macro over heads.", "",
          "## Alarm level (macro over heads)", "",
          "| budget FA/min | model | recall | achieved FA/min | alarm precision | lead median (s) | chatter | "
          "FA length (s) | heads where best recall |", "|---|---|---|---|---|---|---|---|---|"]
    for b in budgets:
        k = str(b)
        rec = {h: {m: heads_out[h]["models"][m]["budget"][k]["recall"] for m in MODELS} for h in hs}
        for m in MODELS:
            g = lambda key: _mean([heads_out[h]["models"][m]["budget"][k][key] for h in hs])
            wins = sum(rec[h][m] >= max(rec[h][x] for x in ("former", "rules")) - EPS and m != "fusion" for h in hs)
            md.append(f"| {b} | {m} | {f3(g('recall'))} | {f3(g('fa_per_min'))} | {f3(g('precision'))} | "
                      f"{f2(g('lead_median'))} | {f2(g('chatter_mean'))} | {f2(g('fa_len_mean'))} | "
                      + (f"{wins}/{len(hs)}" if m != "fusion" else "-") + " |")
    md += ["", "## Row level (macro over heads)", "",
           "| model | AP | Brier | log loss | ECE | mean score | base rate | distinct scores | rows on the mode | "
           + " | ".join(f"prec top {int(c * 100)}%" for c in COVERAGES) + " |",
           "|---|" + "---|" * (8 + len(COVERAGES))]
    for m in MODELS:
        g = lambda key: _mean([heads_out[h]["models"][m]["row"].get(key, float("nan")) for h in hs])
        pt = lambda c: _mean([heads_out[h]["models"][m]["row"]["prec_top"][str(c)] for h in hs])
        md.append(f"| {m} | {f3(g('ap'))} | {f3(g('brier'))} | {f3(g('logloss'))} | {f3(g('ece'))} | "
                  f"{f3(g('mean_p'))} | {f3(g('base_rate'))} | {g('distinct'):.0f} | {f3(g('mode_share'))} | "
                  + " | ".join(f3(pt(c)) for c in COVERAGES) + " |")
    md += ["", "Recalibrated (Platt: sigmoid(a logit p + b), fit on the other half of the test videos; AP unchanged):",
           "", "| model | Brier | log loss | ECE | mean score | base rate |", "|---|---|---|---|---|---|"]
    for m in ("former", "rules"):
        g = lambda key: _mean([heads_out[h]["models"][m]["row"].get("platt", {}).get(key, float("nan")) for h in hs])
        md.append(f"| {m} (Platt) | {f3(g('brier'))} | {f3(g('logloss'))} | {f3(g('ece'))} | {f3(g('mean_p'))} | "
                  f"{f3(g('base_rate'))} |")
    k = str(main_budget)
    md += ["", f"## Per head at {main_budget} FA/min", "",
           "| head | onsets | agent-min | recall former | recall rules | recall fusion | lead former | lead rules | "
           "chatter former | chatter rules | AP former | AP rules |", "|---|" + "---|" * 11]
    for h in hs:
        o = heads_out[h]
        b = {m: o["models"][m]["budget"][k] for m in MODELS}
        md.append(f"| {h} | {o['events']} | {o['minutes']:.0f} | {f3(b['former']['recall'])} | "
                  f"{f3(b['rules']['recall'])} | {f3(b['fusion']['recall'])} | {f2(b['former']['lead_median'])} | "
                  f"{f2(b['rules']['lead_median'])} | {f2(b['former']['chatter_mean'])} | "
                  f"{f2(b['rules']['chatter_mean'])} | {f3(o['models']['former']['row']['ap'])} | "
                  f"{f3(o['models']['rules']['row']['ap'])} |")
    return md


# ---------------------------------------------------------------- main (server)
def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--ae_rules", type=str, default="*_wpworld", help="rule-lab result stem (rule_lab dir)")
    parser.add_argument("--ae_heads", type=str, default="", help="comma list; empty: every learned head with rules")
    parser.add_argument("--ae_budgets", type=str, default="0.1,0.3,1,3", help="false alarms per agent-minute")
    parser.add_argument("--ae_main", type=float, default=1.0, help="the budget of the per-head table")
    parser.add_argument("--ae_gap", type=int, default=10, help="flagged rows closer than this many frames: one alarm")
    parser.add_argument("--ae_videos", type=int, default=0, help="test videos at most (0: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ae_export", type=str, default="",
                        help="write the heads' per-frame scores of every model to this json (ego heads per video, agent heads per tube uid) "
                             "({head: {model: {video: [[frame, score], ...]}}}) for prim_rules --pr_ext")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    fps = int(cfg.get("frame_rate", 10))
    budgets = [float(b) for b in args.ae_budgets.split(",")]
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.ae_rules}.rules.pt")))
    if not files:
        raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.ae_rules}.rules.pt")
    rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
    derived = rule_lab.Derived(rule_net, names)
    scorer = rule_paper.RuleScorer(files, rule_net, derived, 1, device)
    head_mask = training_data["target_heads"].to(device)
    with_rules = set(scorer.head.unique().tolist())
    if args.ae_heads:
        heads = [names.index(h) for h in args.ae_heads.split(",") if h in names]
    else:
        heads = [h for h in torch.nonzero(head_mask).flatten().tolist() if h in with_rules]
    hr = former_clips.HeadRules(scorer, heads)
    hd = torch.tensor(heads, device=device)
    print(f"[Alarm] {len(files)} rule files, {len(heads)} heads: {', '.join(names[h] for h in heads)}")
    S, w = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w * S))
    possible = step05.class_possible(training_data, vocab, device)
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    if args.ae_videos:
        test_ids = test_ids[:args.ae_videos]

    R = defaultdict(lambda: defaultdict(list))
    rtpt = rtpt_utils.start(f"alarm-{args.exp}", len(test_ids))
    with torch.no_grad():
        for vi, vid in enumerate(tqdm(test_ids, desc="Scoring (test)")):
            rtpt_utils.step(rtpt, "score")
            can = possible(vid)
            for frames in training_data["frames"][vid].split(128):
                rows = step05._video_rows(former, training_data, vid, frames, device)
                if len(rows["inputs"]) == 0:
                    continue
                keep, y = step05_mine._head_rows(rows, can, head_mask, S, w)
                keep, y = keep[:, hd], y[:, hd]
                if not keep.any():
                    continue
                pF = former.window_probs(former.forward_rows(rows))[:, k_win]
                pR = torch.sigmoid(hr(rows["inputs"])[2])
                t, n = rows["rows"].T
                for j, h in enumerate(heads):
                    k = torch.nonzero(keep[:, j]).flatten()
                    if not len(k):
                        continue
                    r = R[h]
                    r["video"].append(np.full(len(k), vi)); r["n"].append(n[k].cpu().numpy())
                    r["t"].append(t[k].cpu().numpy()); r["former"].append(pF[k, h].float().cpu().numpy())
                    r["rules"].append(pR[k, h].float().cpu().numpy()); r["y"].append(y[k, j].cpu().numpy())
                    r["onset"].append((t[k] + rows["first"][k, h]).cpu().numpy())

    if args.ae_export:          # per-frame scores of the ego heads (max over rows of the same frame); agent heads
        exp_ = {}               # (2026-12-06, prim_rules agent mode): per tube uid of the agent
        tube_of = {}
        if any(h in R and not names[h].startswith("av:") for h in heads):
            atoms = utils_data.load_json(cfg["val_atom_file"])
            atoms.update(utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed",
                                                                                 "test_atoms_compressed")))
            for vi, vid in enumerate(test_ids):
                if vid in atoms:
                    tube_of[vi] = {n: u for u, n in step05.video_agent_ids(atoms[vid]).items()}
            del atoms
        for h in heads:
            if h not in R:
                continue
            ego_h = names[h].startswith("av:")
            d = {k: np.concatenate(v) for k, v in R[h].items()}
            out_h = {}
            for m in ("former", "rules"):
                per = defaultdict(dict)
                for vi, n, t, sc in zip(d["video"], d["n"], d["t"], d[m]):
                    if ego_h:
                        v_ = str(test_ids[int(vi)])
                    else:
                        v_ = tube_of.get(int(vi), {}).get(int(n))
                        if v_ is None:
                            continue
                    per[v_][int(t)] = max(per[v_].get(int(t), 0.0), float(sc))
                out_h[m] = {v_: sorted([[t, round(sc, 5)] for t, sc in fr.items()]) for v_, fr in per.items()}
            exp_[names[h]] = out_h
        from pathlib import Path as _P
        _P(args.ae_export).parent.mkdir(parents=True, exist_ok=True)
        utils_data.save_json({"run": args.run_id, "former": args.lab_former, "rules": args.ae_rules, "heads": exp_},
                             args.ae_export)
        print(f"[Alarm] exported {len(exp_)} heads to {args.ae_export} (agent heads per tube uid: {len(tube_of)} videos mapped)")
    heads_out = {}
    for h in tqdm(heads, desc="Alarms"):
        if h not in R:
            continue
        d = {k: np.concatenate(v) for k, v in R[h].items()}
        if d["y"].sum() == 0:
            continue
        rows_h = Rows(d["video"], d["n"], d["t"], d["y"], d["onset"])
        scores = {"former": d["former"], "rules": d["rules"],
                  "fusion": (rank01(d["former"]) + rank01(d["rules"])) / 2}
        heads_out[names[h]] = evaluate_head(rows_h, scores, budgets, args.ae_gap, fps, args.seed)
        b = heads_out[names[h]]["models"]
        print(f"[Alarm] {names[h]}: onsets {rows_h.n_events}; recall @ {args.ae_main} FA/min: "
              + ", ".join(f"{m} {b[m]['budget'][str(args.ae_main)]['recall']:.3f}" for m in MODELS))
    header = (f"# Alarm-level evaluation: rules vs AtomFormer ({args.lab_former}, run {args.run_id}, rules "
              f"`{args.ae_rules}`, {len(test_ids)} test videos)")
    md = report(heads_out, budgets, args.ae_main, args.ae_gap, header)
    rep = config.sync_dir(args, "alarm_eval")
    utils_data.save_json({"budgets": budgets, "gap": args.ae_gap, "rules": files, "heads": heads_out},
                         rep / "alarm_eval.json")
    (rep / "alarm_eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Alarm] {rep}/alarm_eval.md / .json")


if __name__ == "__main__":
    main()
