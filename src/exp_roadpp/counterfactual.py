"""Counterfactual test: does a model follow an intervention it never saw in training? (2026-12-02, the user: the
NeSy role "reasoning", after the brake cascade showed the AtomFormer learns what the data shows directly.)

Pairs (`synth/sumo/run.py --cf_from`): every source test video simulated again twice with its seed, routes, map and
clip window: <vid>_fx as it happened, <vid>_cf where the ego's lead (15-40 m ahead in its lane, both moving, no brake
around) is made to brake at t0 (slowDown by 4 m/s at 3 m/s^2): a lead brake at a moment the data would not have
one. The truth comes from the simulation: the ego's rules (R3: it brakes 0.5-1.5 s after it sees its lead brake).

The models are the ones trained on the source exp (this run's AtomFormer and its rule-lab rules, --cf_rules); the
pairs are prepared as atoms with the source's vocabulary and fitted specs (`step_dataset` conversion,
`step05.prepare_videos`), never trained on. Per pair and version: y = an ego AV-Brake onset within --cf_horizon frames
after t0; the score = the model's highest P(AV-Brake within 2 s) on the ego's rows from t0 until --cf_look frames
later or the frame before the ego's own onset (the ego's own brake must not give it away).
Reported: the truth (P(y) in fx and in cf: the effect of the intervention), per model the AP over all instances, the
mean score fx / cf, P(score cf > score fx) over the pairs, and on the pairs where the truth flips (no brake in fx,
a brake in cf) the share the model ranks the cf version higher.

    ./run_roadpp_docker.sh --gpu 3 --counterfactual -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --num_epochs 100 --lab_former factor --cf_dataset sumo_maps_v8_cf
Writes <output_dir>/sync/<time>_counterfactual/counterfactual.md / .json.
"""
import glob
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import config, rule_lab, rule_paper, step05, step_dataset, utils_data, utils_pipe
from src.exp_roadpp.baselines import atom_former
from src.exp_roadpp.former_errors import ap
from src.exp_roadpp.step_dataset_language import Language


def compress(atoms, vocab):
    """`step_dataset._compress_atom_file` in memory; atoms outside the source vocabulary are dropped (counted)."""
    out, unknown = {}, 0
    for vid, va in atoms.items():
        pf = []
        for cur, nxt in va["per_frame_atoms"]:
            row = []
            for frame in (cur, nxt):
                kept = []
                for a in frame:
                    i = vocab.get(tuple(a[:-2]))
                    if i is None:
                        unknown += 1
                        continue
                    kept.append((i, a[-2], a[-1]))
                row.append(kept)
            pf.append(tuple(row))
        out[vid] = {"interval_atoms": va["interval_atoms"], "per_frame_atoms": pf}
    return out, unknown


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--lab_former", type=str, default="factor", choices=atom_former.ATTENTIONS)
    parser.add_argument("--former_dim", type=int, default=128)
    parser.add_argument("--former_layers", type=int, default=2)
    parser.add_argument("--former_heads", type=int, default=4)
    parser.add_argument("--former_dropout", type=float, default=0.1)
    parser.add_argument("--former_lr", type=float, default=5e-4)
    parser.add_argument("--cf_dataset", type=str, default="sumo_maps_v8_cf")
    parser.add_argument("--cf_rules", type=str, default="*_wpbase", help="rule-lab result stem (rule_lab dir)")
    parser.add_argument("--cf_horizon", type=int, default=30, help="frames after t0 for the ego's brake (the truth)")
    parser.add_argument("--cf_look", type=int, default=15, help="frames after t0 the models are read")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    for key in ("dim", "layers", "heads", "dropout", "lr"):
        cfg[f"former_{key}"] = getattr(args, f"former_{key}")
    cfg["former_attention"] = args.lab_former
    device = cfg["device"]
    cf_dir = config.synthetic_dataset_path(args.machine, args.cf_dataset)
    pairs = json.loads((cf_dir / "meta" / "cf_pairs.json").read_text())["pairs"]
    print(f"[Counterfactual] {len(pairs)} pairs of {cf_dir}")

    # 1. the pairs as atoms of the source exp
    training_data = step05.load_training_data(cfg)
    work = args.output_dir / "counterfactual" / args.cf_dataset
    work.mkdir(parents=True, exist_ok=True)
    labels = json.load(open(cf_dir / "gt" / "label.json"))
    ids = sorted(f"{v}{s}" for v in pairs for s in ("_fx", "_cf"))
    raw = step_dataset._tracks_to_atoms(cf_dir / "gt", ids, Language("cpu"), work / "atoms.json", labels, 0.0)
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    vocab = {tuple(a): i for i, a in enumerate(unique_atoms)}
    comp, unknown = compress({k: raw[k] for k in ids if k in raw}, vocab)
    utils_data.save_json(comp, work / "atoms_compressed.json")
    if not (work / "boxes.pt").exists():
        step_dataset._tracks_to_boxes(cf_dir / "gt", ids, work / "boxes.pt", labels, 0.0)
    print(f"[Counterfactual] atoms of {len(comp)} videos ({unknown} atoms outside the source vocabulary dropped)")
    data = step05.prepare_videos(work / "atoms_compressed.json", len(unique_atoms), device, cfg["min_off_frames"],
                                 work / "boxes.pt", cfg["roles"], cfg["geometry"], unique_atoms, step05.load_grid(cfg),
                                 step05.load_motion(cfg), step05.load_ego_motion(cfg), step05.load_ego_flow(cfg),
                                 step05.load_durations(cfg), step05.load_predict(cfg), step05.load_shape(cfg),
                                 step05.load_gestalt(cfg), world_spec=step05.load_world(cfg))
    if data["num_atoms"] != training_data["num_atoms"]:
        raise ValueError(f"pairs have {data['num_atoms']} atoms, the training data {training_data['num_atoms']}")
    for key in ("videos", "frames", "positive_frames"):
        training_data[key].update(data[key])

    # 2. the models
    former = atom_former.load_former(training_data, cfg)
    if former is None:
        raise FileNotFoundError(f"no AtomFormer {atom_former.former_files(cfg)[0]}")
    vocab_sig = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab_sig]
    rule_net = step05.build_rule_net(training_data, cfg, 1).to(device)
    derived = rule_lab.Derived(rule_net, names)
    rule_files = sorted(glob.glob(str(args.output_dir / "rule_lab" / f"{args.cf_rules}.rules.pt")))
    if not rule_files:
        raise FileNotFoundError(f"no rule files {args.output_dir}/rule_lab/{args.cf_rules}.rules.pt")
    scorer = rule_paper.RuleScorer(rule_files, rule_net, derived, 1, device)
    head = names.index("av:AV-Brake")
    k2 = min(range(len(former.windows)), key=lambda i: abs(former.windows[i] - 20))
    av = [i for i, n in enumerate(names[:training_data["num_label_atoms"]]) if n.startswith("av:AV-")]

    # 3. per pair and version: truth and scores
    rows_out = []
    with torch.no_grad():
        for vid, rec in tqdm(sorted(pairs.items()), desc="Pairs"):
            t0 = int(rec["t0"])
            inst = {}
            for s in ("_fx", "_cf"):
                key = f"{vid}{s}"
                if key not in training_data["videos"]:
                    break
                X = step05._video_from_cells(training_data["videos"][key], training_data["num_label_atoms"], "cpu")
                egos = torch.nonzero(X[:, :, av].any(dim=2).any(dim=0)).flatten()
                if len(egos) != 1:
                    break
                e = int(egos[0])
                on = step05.atom_onsets(X[:, :, [head]], cfg["min_off_frames"])[:, e, 0]
                after = torch.nonzero(on[t0 + 1:t0 + 1 + args.cf_horizon]).flatten()
                y = len(after) > 0
                last = min(t0 + args.cf_look, X.shape[0] - 1, t0 + int(after[0]) if y else 10 ** 9)
                frames = torch.arange(t0, last + 1)
                if len(frames) == 0:
                    break
                r = step05._video_rows(former, training_data, key, frames.to(device), device)
                sel = r["rows"][:, 1] == e
                if not sel.any():
                    break
                pf = former.window_probs(former.forward_rows(r))[sel][:, k2, head]
                pr = scorer(r["inputs"][sel])[:, 0, head]
                inst[s] = {"y": int(y), "former": float(pf.max()), "rules": float(pr.max())}
            if len(inst) == 2:
                rows_out.append({"vid": vid, **{f"{k}{s}": v for s, d in inst.items() for k, v in d.items()}})

    n = len(rows_out)
    if n == 0:
        raise RuntimeError("no scored pairs")
    get = lambda k: np.array([r[k] for r in rows_out], dtype=float)
    y_fx, y_cf = get("y_fx"), get("y_cf")
    res = {"pairs": n, "truth": {"p_brake_fx": float(y_fx.mean()), "p_brake_cf": float(y_cf.mean()),
                                 "flips_to_brake": int(((y_fx == 0) & (y_cf == 1)).sum()),
                                 "flips_to_no_brake": int(((y_fx == 1) & (y_cf == 0)).sum())},
           "models": {}}
    flip = (y_fx == 0) & (y_cf == 1)
    for m in ("former", "rules"):
        sf, sc = get(f"{m}_fx"), get(f"{m}_cf")
        yy, ss = np.r_[y_fx, y_cf], np.r_[sf, sc]
        res["models"][m] = {"ap_all": ap(yy, ss), "ap_fx": ap(y_fx, sf), "ap_cf": ap(y_cf, sc),
                            "mean_fx": float(sf.mean()), "mean_cf": float(sc.mean()),
                            "p_cf_higher": float((sc > sf).mean() + 0.5 * (sc == sf).mean()),
                            "flip_pairs_cf_higher": float((sc[flip] > sf[flip]).mean()) if flip.any() else None}
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    md = ["# Counterfactual test: the ego's lead is made to brake (SUMO re-simulation)", "",
          f"{n} pairs (fx = as it happened, cf = the lead brakes at t0). Truth: an ego brake within {args.cf_horizon} "
          f"frames: fx {res['truth']['p_brake_fx']:.3f}, cf {res['truth']['p_brake_cf']:.3f}; pairs that flip to a brake "
          f"{res['truth']['flips_to_brake']}, to no brake {res['truth']['flips_to_no_brake']}.", "",
          f"Models (trained on the source exp, never on interventions): score = max P(AV-Brake within 2 s) on the ego's "
          f"rows t0 .. t0 + {args.cf_look} (before its own onset). Rules: {len(rule_files)} files `{args.cf_rules}`.", "",
          "| model | AP all | AP fx | AP cf | mean score fx | mean score cf | P(cf > fx) | flip pairs: cf higher |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {m} | {fmt(v['ap_all'])} | {fmt(v['ap_fx'])} | {fmt(v['ap_cf'])} | {v['mean_fx']:.3f} | {v['mean_cf']:.3f} | "
           f"{v['p_cf_higher']:.3f} | {fmt(v['flip_pairs_cf_higher'])} |" for m, v in res["models"].items()]
    rep = config.sync_dir(args, "counterfactual")
    utils_data.save_json({**res, "rows": rows_out}, rep / "counterfactual.json")
    (rep / "counterfactual.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Counterfactual] {rep}/counterfactual.md / .json")


if __name__ == "__main__":
    main()
