"""The AtomFormer's failures as clips (2026-12-02, the user: look at the failure cases before the next round of
predicate invention). SUMO; the run's AtomFormer (e.g. the one with the world predicates, --world_preds True).

Per head, on the test videos: the former's P(onset within the clause window) on every at-risk row; threshold: as many
flags as hit rows (precision = recall).
  FN  a missed onset: its at-risk rows in the window before it all stay below the threshold
  FP  a false alarm: a run of non-hit rows of one agent at or above the threshold (its peak frame; runs closer than
      1 s merge)
--fc_num of each per head (random, --seed), rendered with `former_clips.render` (top and camera views, the agent
outlined, the scores per frame) and `former_clips.plot_timeline` (the scores around it; with --fc_rules the rules'
score and their explanation too). Every failure gets the world quantities of its agent at the key frame (the FN's
best frame, the FP's peak; `pred_invent.VideoWorld`), so the next predicates can be read off them.

    ./run_roadpp_docker.sh --gpu 3 --failure_clips -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261202-v8wp_lab --world_preds True --num_epochs 100 --lab_former factor --fc_heads Car:Jun,av:AV-Brake
Writes <output_dir>/sync/<time>_failure_clips/: <head>/<FN|FP>_<video>_f<frame>.mp4 / .png, failures.json, summary.md.
"""
import glob
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import (config, former_clips, rule_lab, rule_paper, step05, step05_mine, utils_data, utils_pipe)
from src.exp_roadpp.baselines import atom_former
from src.exp_roadpp.pred_invent import QUANTITIES, VideoWorld

SHOW_Q = ("speed", "acc", "dspeed_1s", "to_junction", "in_junction", "lead_gap", "lead_rel_speed", "lead_ttc",
          "nearest_ped_crossing", "peds_crossing", "veh_in_junction", "ego_dist", "ego_bearing", "tl_state", "tl_age")


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--fc_heads", type=str, default="Car:Jun,av:AV-Brake")
    parser.add_argument("--fc_rules", type=str, default="", help="rule-lab result stem for the rules' curve and "
                        "explanation (e.g. *_wpworld); empty: the former only")
    parser.add_argument("--fc_num", type=int, default=6, help="clips per kind (FN / FP) and head")
    parser.add_argument("--fc_videos", type=int, default=0, help="test videos at most (0: all)")
    parser.add_argument("--fc_before", type=float, default=4.0)
    parser.add_argument("--fc_after", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_render", action="store_true", help="only failures.json, the timelines and the summary")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    dataset = Path(args.dataset_path)
    training_data = step05.load_training_data(cfg)
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    head_ids = {n: i for i, n in enumerate(names)}
    heads = [head_ids[h] for h in args.fc_heads.split(",") if h in head_ids]
    hd = torch.tensor(heads, device=device)
    hr, text = None, None
    if args.fc_rules:
        files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.fc_rules}.rules.pt")))
        if not files:
            raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.fc_rules}.rules.pt")
        rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
        derived = rule_lab.Derived(rule_net, names)
        hr = former_clips.HeadRules(rule_paper.RuleScorer(files, rule_net, derived, 1, device), heads)
        ext = rule_lab.ExtModel(rule_net, derived, True)
        text = lambda m: step05_mine.literal_text(ext, names, m)
    S, w = former.slot_size, int(cfg.get("clause_slots", 1))
    k_win = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - w * S))
    head_mask = training_data["target_heads"].to(device)
    possible = step05.class_possible(training_data, vocab, device)
    test_ids = rule_lab.add_test_videos(training_data, cfg)
    if args.fc_videos:
        test_ids = test_ids[:args.fc_videos]
    atoms = utils_data.load_json(str(cfg["val_atom_file"]).replace("val_atoms_compressed", "test_atoms_compressed"))

    def scores(rows):
        pF = former.window_probs(former.forward_rows(rows))[:, k_win]
        if hr is None:
            return pF, torch.zeros_like(pF), None, None
        lits, act, z = hr(rows["inputs"])
        return pF, torch.sigmoid(z), lits, act

    # 1. every at-risk row of the heads: (video, agent, frame, p former, p rules, hit, onset)
    R = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for vi, vid in enumerate(tqdm(test_ids, desc="Scoring (test)")):
            can = possible(vid)
            for frames in training_data["frames"][vid].split(128):
                rows = step05._video_rows(former, training_data, vid, frames, device)
                if len(rows["inputs"]) == 0:
                    continue
                keep, y = step05_mine._head_rows(rows, can, head_mask, S, w)
                keep, y = keep[:, hd], y[:, hd]
                if not keep.any():
                    continue
                pF, pR, _l, _a = scores(rows)
                t, n = rows["rows"].T
                for j, h in enumerate(heads):
                    k = torch.nonzero(keep[:, j]).flatten()
                    if not len(k):
                        continue
                    r = R[h]
                    r["video"].append(np.full(len(k), vi)); r["n"].append(n[k].cpu().numpy())
                    r["t"].append(t[k].cpu().numpy()); r["p"].append(pF[k, h].cpu().numpy())
                    r["pr"].append(pR[k, h].cpu().numpy()); r["y"].append(y[k, j].cpu().numpy())
                    r["onset"].append((t[k] + rows["first"][k, h]).cpu().numpy())

    rng = random.Random(args.seed)
    rep = config.sync_dir(args, "failure_clips")
    worlds = {}

    def world(vid):
        if vid not in worlds:
            if len(worlds) > 32:
                worlds.clear()
            with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
                worlds[vid] = VideoWorld(json.load(fh))
        return worlds[vid]

    out = {"heads": {}, "former": args.lab_former, "run_id": args.run_id, "videos": len(test_ids)}
    md = [f"# AtomFormer failures ({args.lab_former}, run {args.run_id}, {len(test_ids)} test videos)", "",
          "FN = an onset the former missed (below its threshold in the whole window before it); FP = a false alarm "
          "(at or above the threshold, no onset in the window). Threshold: as many flags as hit rows. World "
          "quantities of the agent at the key frame (SUMO truth).", ""]
    for h in heads:
        if h not in R:
            continue
        d = {k: np.concatenate(v) for k, v in R[h].items()}
        k_hits = int(d["y"].sum())
        if k_hits == 0:
            continue
        thr = float(np.sort(d["p"])[::-1][k_hits - 1])
        thr_r = float(np.sort(d["pr"])[::-1][k_hits - 1]) if hr is not None else 1.0
        fails = []
        # FN: onsets whose hit rows all stay below the threshold
        ev = defaultdict(list)
        for i in np.nonzero(d["y"])[0]:
            ev[(int(d["video"][i]), int(d["n"][i]), int(d["onset"][i]))].append(i)
        n_fn = 0
        for (vi, n, onset), idx in ev.items():
            best = max(idx, key=lambda i: d["p"][i])
            if d["p"][best] < thr:
                n_fn += 1
                fails.append({"kind": "FN", "vi": vi, "n": n, "frame": onset, "key_frame": int(d["t"][best]),
                              "former": float(d["p"][best]), "rules": float(d["pr"][best])})
        # FP: runs of flagged non-hit rows per agent (gaps <= 10 frames merge), at their peak
        fp_rows = defaultdict(list)
        for i in np.nonzero((d["y"] == 0) & (d["p"] >= thr))[0]:
            fp_rows[(int(d["video"][i]), int(d["n"][i]))].append(i)
        n_fp = 0
        for (vi, n), idx in fp_rows.items():
            idx.sort(key=lambda i: d["t"][i])
            run = [idx[0]]
            for i in idx[1:] + [None]:
                if i is not None and d["t"][i] - d["t"][run[-1]] <= 10:
                    run.append(i)
                    continue
                peak = max(run, key=lambda j: d["p"][j])
                n_fp += 1
                fails.append({"kind": "FP", "vi": vi, "n": n, "frame": int(d["t"][peak]), "key_frame": int(d["t"][peak]),
                              "former": float(d["p"][peak]), "rules": float(d["pr"][peak])})
                run = [i] if i is not None else []
        events = len(ev)
        print(f"[Failure clips] {names[h]}: threshold {thr:.3f}; onsets {events}, missed {n_fn}; false alarm runs {n_fp}")
        # 2. the chosen ones: world quantities, timelines, clips
        chosen = []
        for kind in ("FN", "FP"):
            pool = [f for f in fails if f["kind"] == kind]
            chosen += rng.sample(pool, min(args.fc_num, len(pool)))
        for f in chosen:
            vid = test_ids[f["vi"]]
            tube = {n: uid for uid, n in step05.video_agent_ids(atoms[vid]).items()}.get(f["n"]) if vid in atoms else None
            aid = "ego" if tube is None else tube[len(vid) + 1:]
            try:
                q = dict(zip(QUANTITIES, world(vid).quantities(f["key_frame"], aid)))
                f["world"] = {k: (None if q[k] != q[k] else round(q[k], 2)) for k in SHOW_Q}
            except (OSError, KeyError, IndexError):
                f["world"] = {}
            f.update(video=vid, tube=tube)
            n_frames = len(former_clips.residual_clips.sumo_render._video(dataset, vid)[1]["frames"])
            lo = max(1, f["frame"] - int(args.fc_before * 10))
            hi = min(n_frames, f["frame"] + int(args.fc_after * 10))
            curve = former_clips.agent_curve(former, hr, training_data, vid, f["n"], h, lo, hi, scores, device) \
                if hr is not None else _former_curve(former, training_data, vid, f["n"], h, lo, hi, k_win, device)
            stem = rep / names[h].replace(":", "_") / f"{f['kind']}_{vid}_f{f['frame']}"
            e = {"former": f["former"], "rules": f["rules"], "t": f["key_frame"],
                 "own": [f"{k} {v}" for k, v in f["world"].items() if v is not None]}
            if hr is not None:
                with torch.no_grad():
                    rows = step05._video_rows(former, training_data, vid, torch.tensor([f["key_frame"]]), device)
                    sel = torch.nonzero(rows["rows"][:, 1] == f["n"]).flatten()
                    if len(sel):
                        lits, act, _z = hr(rows["inputs"][sel[:1]])
                        e["explain"] = former_clips.explain(hr, text, h, lits[0], act[0])
                        f["rules_explain"] = e["explain"]
            label = "missed onset" if f["kind"] == "FN" else "false alarm (peak)"
            former_clips.plot_timeline(curve, f["frame"], {"former": thr, "rules": thr_r}, e, names[h],
                                       f"{f['kind']}: {label}", f"{stem}.png")
            if not args.no_render:
                note = (f"[{f['kind']}] {names[h]} agent {tube or 'ego'}: {label}\n"
                        + ", ".join(f"{k} {v}" for k, v in f["world"].items() if v is not None)[:160])
                former_clips.render(dataset, vid, f["frame"], lo, hi, f"{stem}.mp4", note, tube, curve,
                                    {"former": thr, "rules": thr_r})
            f["file"] = str(stem.relative_to(rep))
        out["heads"][names[h]] = {"threshold": thr, "onsets": events, "missed": n_fn, "false_alarm_runs": n_fp,
                                  "chosen": chosen}
        md += [f"## {names[h]}", "", f"threshold {thr:.3f}; onsets {events}, missed {n_fn} ({n_fn / max(events, 1):.0%}); "
               f"false alarm runs {n_fp}", "",
               "| clip | former | " + " | ".join(SHOW_Q) + " |", "|---|---|" + "---|" * len(SHOW_Q)]
        md += [f"| {f['file']} | {f['former']:.2f} | " + " | ".join("-" if f["world"].get(k) is None else str(f["world"][k])
                                                                    for k in SHOW_Q) + " |" for f in chosen]
        md.append("")
    utils_data.save_json(out, rep / "failures.json")
    (rep / "summary.md").write_text("\n".join(md) + "\n")
    print(f"[Failure clips] {rep}")


@torch.no_grad()
def _former_curve(former, training_data, vid, agent, h, lo, hi, k_win, device):
    """{frame: (former, 0)} of the agent's rows in frames lo..hi."""
    rows = step05._video_rows(former, training_data, vid, torch.arange(lo, hi + 1), device)
    out = {}
    if len(rows["inputs"]) == 0:
        return out
    p = former.window_probs(former.forward_rows(rows))[:, k_win, h]
    for i in torch.nonzero(rows["rows"][:, 1] == agent).flatten().tolist():
        out[int(rows["rows"][i, 0])] = (float(p[i]), 0.0)
    return out


if __name__ == "__main__":
    main()
