"""Where are the onsets of a head lost (2026-12-01, the user: roadpp full, Car:Jun: ~240 onsets in the GT of 200 train
videos, hand_rules counts 54)? The onsets of --hr_head on the videos hand_rules uses (--hr_train_videos /
--hr_val_videos), stage by stage:

  1 gt        the dataset's annotations (road_waymo_trainval json "db", else gt/<vid>_gt.json): the agent's class and
              label (action or location), on after >= min_off_frames annotated frames of the tube without it
  2 atoms     the step_dataset atom files (`step05.build_video_tensor`): the head's atom switches on
              (`step05.atom_onsets`, min_off_frames) with the agent visible in the frame before (as `prepare_videos`)
  3 rows      hand_rules' rows (`rows_next`: the head's rows of the rule net, `step05_mine._head_rows`): an onset with a
              row in its hit window ("all" of the report)
  4 in view   3 without the onsets whose agent is not in view right before them (eventual)
  5 counted   4 with a known row of the agent >= --hr_lead frames before, in --hr_scope (the report's "counted")

Per split the totals, and the videos with the largest loss from 1 to 3. Same arguments as hand_rules (the cached
literal columns are used: run it after a hand_rules / jun_search run with the same head and videos).

    ./run_roadpp_docker.sh --gpu 3 --onset_audit -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab \\
        --hr_model_exp sumo_maps_v8 --hr_head Car:Jun --hr_train_videos 200 --hr_val_videos 0 --hr_eventual True \\
        --hr_vis 0 --hr_scope predicted_junction_in_view
Writes <output_dir>/sync/<date-time>_onset_audit_<head>/onset_audit.md / .json.
"""
import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import config, hand_rules as hr, step05, utils_data, utils_pipe


def gt_onsets(db, vids, cls, label, labels, min_off):
    """{vid: number of onsets} from the annotations (module doc, stage 1); None for a video not in db."""
    out = {}
    for vid in vids:
        if vid not in db:
            out[vid] = None
            continue
        tubes = defaultdict(dict)
        for k, fr in db[vid]["frames"].items():
            for b in (fr.get("annos") or {}).values():
                tubes[b["tube_uid"]][int(k)] = b
        cnt = 0
        for fs in tubes.values():
            ks = sorted(fs)
            if not fs[ks[0]]["agent_ids"] or labels["agent"][fs[ks[0]]["agent_ids"][0]] != cls:
                continue
            off = None                                       # annotated frames of the tube without the label
            for k in ks:
                b = fs[k]
                on = label in {labels["action"][a] for a in b["action_ids"]} | \
                    {labels["loc"][a] for a in b["loc_ids"]}
                if on:
                    if off is not None and off >= min_off:
                        cnt += 1
                    off = 0
                else:
                    off = 1 if off is None else off + 1
        out[vid] = cnt
    return out


def atom_onsets(atoms, vids, idx, num_atoms, min_off):
    """{vid: number of onsets} of the atom idx (module doc, stage 2)."""
    out = {}
    for vid in vids:
        X = step05.build_video_tensor(atoms[vid], num_atoms)
        if X.shape[0] < 2:
            out[vid] = 0
            continue
        visible = X.any(dim=2)
        stayed = torch.zeros_like(visible)
        stayed[1:] = visible[1:] & visible[:-1]
        out[vid] = int((step05.atom_onsets(X, min_off)[:, :, idx].any(dim=2) & stayed).sum())
    return out


def main():
    parser = hr.add_args(utils_pipe.get_parser())
    parser.add_argument("--oa_db", type=str, default="road_waymo_trainval_v1.0.json",
                        help="the annotation file in the dataset folder (its 'db'); else gt/<vid>_gt.json per video")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    args.hr_rules, args.hr_scope = hr.resolve(args.hr_rules, "rules"), hr.resolve(args.hr_scope, "scope")
    args.hr_vis = 0
    cls, label = args.hr_head.split(":")
    min_off = int(cfg["min_off_frames"])

    # stages 3 - 5: hand_rules itself (its videos, rows and counts)
    c = hr.prepare(args, cfg)
    ids = {"train": list(c.tr_ids), "val": list(c.va_ids)}
    counts = c.onset_counts

    # stage 1: the annotations
    dataset = Path(args.dataset_path)
    db_file = dataset / args.oa_db
    if db_file.exists():
        print(f"[onset_audit] reading {db_file}")
        full = utils_data.load_json(db_file)
        db, lab = full["db"], full
    else:
        db, lab = {}, utils_data.load_json(dataset / "gt" / "label.json")
        for vid in ids["train"] + ids["val"]:
            f = dataset / "gt" / f"{vid}_gt.json"
            if f.exists():
                db[vid] = utils_data.load_json(f)["data"]
    labels = {"agent": lab["agent_labels"], "action": lab["action_labels"], "loc": lab["loc_labels"]}

    # stage 2: the atoms
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    idx = [i for i, a in enumerate(unique_atoms) if a[5] == label and a[-1] == cls]
    num_atoms = len(unique_atoms)

    res = {"head": args.hr_head, "min_off_frames": min_off, "splits": {}}
    md = [f"# Onsets of {args.hr_head}: where they are lost", "",
          f"min_off_frames {min_off}; scope {hr.to_readable(args.hr_scope) or 'all rows'}; head atoms {len(idx)}.", "",
          "| split | videos | 1 gt | 2 atoms | 3 rows (all) | 4 agent in view before | 5 counted |",
          "|---|---|---|---|---|---|---|"]
    per_video = {}
    for sp in ("train", "val"):
        g = gt_onsets(db, ids[sp], cls, label, labels, min_off)
        atoms = utils_data.load_json(cfg[f"{sp}_atom_file"])
        a = atom_onsets(atoms, tqdm(ids[sp], desc=f"{sp}: atoms"), idx, num_atoms, min_off)
        del atoms
        # stage 3 per video: the onsets of the hit rows (`hand_rules.onset_set`)
        t = c.data[sp]
        r = defaultdict(int)
        for v, _n, _f in hr.onset_set(t, torch.ones_like(t["y"])):
            r[t["vids"][v]] += 1
        oc = counts[sp]
        g_known = [x for x in g.values() if x is not None]
        res["splits"][sp] = {"videos": len(ids[sp]), "gt": sum(g_known), "gt_videos": len(g_known),
                             "atoms": sum(a.values()), "rows": oc["all"],
                             "in_view": oc["all"] - oc["unseen_before"], "counted": oc["counted"]}
        s = res["splits"][sp]
        md.append(f"| {sp} | {s['videos']} | {s['gt']} ({s['gt_videos']} videos found) | {s['atoms']} | {s['rows']} | "
                  f"{s['in_view']} | {s['counted']} |")
        per_video[sp] = sorted(((vid, g[vid], a[vid], r.get(vid, 0)) for vid in ids[sp]),
                               key=lambda x: -((x[1] or 0) - x[3]))
    for sp, rows in per_video.items():
        md += ["", f"## {sp}: the videos with the largest loss (gt - rows)", "",
               "| video | gt | atoms | rows |", "|---|---|---|---|"]
        md += [f"| {vid} | {gv if gv is not None else '-'} | {av} | {rv} |" for vid, gv, av, rv in rows[:15]]
    res["per_video"] = {sp: [list(x) for x in rows] for sp, rows in per_video.items()}
    out = config.sync_dir(args, f"onset_audit_{args.hr_head.replace(':', '_')}")
    (out / "onset_audit.json").write_text(json.dumps(res, indent=1))
    (out / "onset_audit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[onset_audit] wrote {out / 'onset_audit.md'}")


if __name__ == "__main__":
    main()
