"""Hindsight arm labeler, learned on SUMO, for roadpp (2026-12-01, the user: label the roadpp vehicles' arm, own /
opp / left / right, from the features SUMO shows for each arm; the accuracy on roadpp by a human check).

A vehicle's track (its boxes and labels in the GT annotations, the whole track: hindsight, for labelling only) is cut
at the junction: the run before its first Jun frame ("pre", the incoming arm), the run after its last Jun frame
("post", the outgoing arm), or the whole track if it never holds Jun ("none"). Per run, features that mean the same on
both datasets (labels, the box's motion in the image; not its absolute size):

  motion   the box centre's x and bottom y change over the run and per second, the box height's log change per
           second, the mean / first / last centre x and bottom y
  labels   the share of the run's frames with each of LABELS
  context  the run's kind; for a pre run, where the vehicle went after the junction (the post run's centre x
           change and last centre x); the share of the run's frames where the ego turns (AV-TurLft / AV-TurRht: the
           image motion then is the ego's)

Target (SUMO): the simulator's arm (`arm_former.arm_class`, relative to the ego's arm) of the run's frames, the
majority if it holds >= 80 % of the frames with a known arm, else the run is left out. A shallow decision tree
(readable) on the train maps, scored on the test maps (unseen maps, meta/map_split.json): accuracy, per class, and
precision / coverage when only runs with a leaf probability >= p are labelled. roadpp (no truth): the same features,
their distribution beside SUMO's, and the labels the tree would give.

    ./run_roadpp_docker.sh --gpu 3 --arm_label -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
Writes <output_dir>/sync/<date-time>_arm_label/arm_label.md / .json and <output_dir>/rule_lab/arm_labeler.pkl.
"""
import gzip
import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.exp_roadpp import arm_former as af, config, utils_pipe

ARMS = ("own", "opp", "left", "right")
LABELS = ("VehLane", "OutgoLane", "IncomLane", "MovAway", "MovTow", "XingFmLft", "XingFmRht", "Stop", "Brake",
          "TurLft", "TurRht", "MovLft", "MovRht", "IncatLft", "IncatRht")
VEHICLES = {"Car", "MedVeh", "LarVeh", "Bus", "SmalVeh", "EmVeh", "Mobike", "Cyc"}
KINDS = ("pre", "post", "none")
FPS = 10.0
MIN_RUN = 5                 # frames
PARKING = {"parking", "LftParking", "rightParking"}
STATIC = 0.95               # a track with the Stop label in this share of its frames: parked (`video_runs`)
EXCLUDED = Counter()        # tracks left out (parked), per reason, over the calls of `video_runs`
MAJORITY = 0.8
FEATURES = (["n_frames", "dcx", "dby", "dcx_s", "dby_s", "dlogh_s", "cx_mean", "by_mean", "cx_first", "cx_last",
             "by_first", "by_last"] + [f"lab_{x}" for x in LABELS] + [f"kind_{k}" for k in KINDS]
            + ["post_dcx", "post_cx_last", "has_post", "ego_turn"])


def load_labels(dataset):
    lab = json.loads((Path(dataset) / "gt" / "label.json").read_text())
    return {"agent": lab["agent_labels"], "action": lab["action_labels"], "loc": lab["loc_labels"],
            "av": lab.get("av_action_labels", [])}


def tracks(data, labels):
    """{tube_uid: {"cls", "frames", "box" (K, 4), "labs" [set]}} of the vehicles, and {frame: set(ego labels)}."""
    out, av = {}, {}
    for k, fr in data["frames"].items():
        f = int(k)
        av[f] = {labels["av"][a] for a in (fr.get("av_action_ids") or []) if a < len(labels["av"])}
        for b in (fr.get("annos") or {}).values():
            uid = b.get("tube_uid")
            if not uid or not b.get("agent_ids") or b.get("box") is None:
                continue
            cls = labels["agent"][b["agent_ids"][0]]
            if cls not in VEHICLES:
                continue
            t = out.setdefault(uid, {"cls": cls, "rows": []})
            labs = {labels["action"][a] for a in b["action_ids"]} | {labels["loc"][a] for a in b["loc_ids"]}
            box = b["box"]
            if max(box) > 1.5:                                  # pixels (roadpp): normalise
                w, h = float(fr.get("width") or 1920), float(fr.get("height") or 1280)
                box = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
            t["rows"].append((f, box, labs))
    for t in out.values():
        t["rows"].sort(key=lambda r: r[0])
        t["frames"] = np.array([r[0] for r in t["rows"]])
        t["box"] = np.array([r[1] for r in t["rows"]], dtype=float)
        t["labs"] = [r[2] for r in t["rows"]]
        del t["rows"]
    return out, av


def runs(t):
    """[(kind, indices)] of a track (module doc)."""
    jun = np.array(["Jun" in s for s in t["labs"]])
    n = len(jun)
    if not jun.any():
        return [("none", np.arange(n))] if n >= MIN_RUN else []
    first, last = int(np.argmax(jun)), n - 1 - int(np.argmax(jun[::-1]))
    out = []
    if first >= MIN_RUN:
        out.append(("pre", np.arange(first)))
    if n - 1 - last >= MIN_RUN:
        out.append(("post", np.arange(last + 1, n)))
    return out


def run_features(t, idx, kind, av, post_idx):
    b = t["box"][idx]
    cx, by, h = (b[:, 0] + b[:, 2]) / 2, b[:, 3], np.clip(b[:, 3] - b[:, 1], 1e-4, None)
    fr = t["frames"][idx]
    dur = max((fr[-1] - fr[0]) / FPS, 0.1)
    labs = [t["labs"][i] for i in idx]
    f = {"n_frames": len(idx), "dcx": cx[-1] - cx[0], "dby": by[-1] - by[0], "dcx_s": (cx[-1] - cx[0]) / dur,
         "dby_s": (by[-1] - by[0]) / dur, "dlogh_s": math.log(h[-1] / h[0]) / dur, "cx_mean": cx.mean(),
         "by_mean": by.mean(), "cx_first": cx[0], "cx_last": cx[-1], "by_first": by[0], "by_last": by[-1]}
    for x in LABELS:
        f[f"lab_{x}"] = sum(x in s for s in labs) / len(labs)
    for k in KINDS:
        f[f"kind_{k}"] = float(kind == k)
    if post_idx is not None:
        pb = t["box"][post_idx]
        pcx = (pb[:, 0] + pb[:, 2]) / 2
        f.update(post_dcx=pcx[-1] - pcx[0], post_cx_last=pcx[-1], has_post=1.0)
    else:
        f.update(post_dcx=0.0, post_cx_last=0.0, has_post=0.0)
    f["ego_turn"] = sum(bool(av.get(int(x), set()) & {"AV-TurLft", "AV-TurRht"}) for x in fr) / len(fr)
    return [f[k] for k in FEATURES]


def parked(t):
    """Why the track is a parked vehicle (2026-12-01, the user: parked cars get no arm): a parking location label,
    or the Stop label in >= STATIC of its frames; None if not."""
    if any(s & PARKING for s in t["labs"]):
        return "parking label"
    if sum("Stop" in s for s in t["labs"]) >= STATIC * len(t["labs"]):
        return "stopped the whole track"
    return None


def video_runs(data, labels, kinds=KINDS):
    """[(tube_uid, kind, indices, track, features)] of one video, the runs of the kinds given; parked vehicles
    (`parked`) left out (counted in EXCLUDED)."""
    tr, av = tracks(data, labels)
    out = []
    for uid, t in tr.items():
        why = parked(t)
        if why:
            EXCLUDED[why] += 1
            continue
        rs = runs(t)
        post = next((i for k, i in rs if k == "post"), None)
        for kind, idx in rs:
            if kind not in kinds:
                continue
            out.append((uid, kind, idx, t, run_features(t, idx, kind, av, post if kind == "pre" else None)))
    return out


def sumo_truth(world, arms, angles, uid, t, idx):
    """The run's arm (ARMS index) by the simulator, None if unknown or mixed."""
    sid = uid.split("-", 1)[1] if "-" in uid else uid
    c = Counter()
    for f in t["frames"][idx]:
        w = world[min(max(int(f) - 1, 0), len(world) - 1)]
        v = w["veh"].get(sid)
        ego_arm = arms[min(int(f), len(arms) - 1)]
        if v is None or ego_arm is None:
            continue
        a = af.arm_class(v["road"], ego_arm, angles)
        if a != af.IGNORE and af.CLASSES[a] in ARMS:
            c[ARMS.index(af.CLASSES[a])] += 1
    if not c:
        return None
    a, n = c.most_common(1)[0]
    return a if n >= MAJORITY * sum(c.values()) else None


def sumo_set(dataset, vids, labels, index, keep=KINDS):
    X, y, kinds = [], [], []
    for vid in tqdm(vids, desc="SUMO runs"):
        f = dataset / "gt" / f"{vid}_gt.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())["data"]
        with gzip.open(dataset / "meta" / "world" / f"{vid}.json.gz", "rt") as fh:
            world = json.load(fh)
        arms = af.ego_arms(world, len(world) + 2)
        angles = af.map_angles(dataset, vid, index)
        for uid, kind, idx, t, feat in video_runs(data, labels, keep):
            a = sumo_truth(world, arms, angles, uid, t, idx)
            if a is not None:
                X.append(feat)
                y.append(a)
                kinds.append(kind)
    return np.array(X), np.array(y), np.array(kinds)


def roadpp_set(target, n_videos, keep=KINDS):
    labels = load_labels(target)
    db_file = target / "road_waymo_trainval_v1.0.json"
    X, kinds = [], []
    files = sorted((target / "gt").glob("*_gt.json"))[:n_videos]
    for f in tqdm(files, desc="roadpp runs"):
        data = json.loads(f.read_text())["data"]
        for _uid, kind, _idx, _t, feat in video_runs(data, labels, keep):
            X.append(feat)
            kinds.append(kind)
    return np.array(X), np.array(kinds), (db_file.exists(), len(files))


def scores(clf, X, y, thresholds=(0.0, 0.6, 0.8, 0.9, 0.95)):
    P = clf.predict_proba(X)
    pred = P.argmax(1)
    conf = P.max(1)
    rows = []
    for th in thresholds:
        m = conf >= th
        rows.append({"threshold": th, "coverage": float(m.mean()),
                     "precision": float((pred[m] == y[m]).mean()) if m.any() else 0.0,
                     "per_class": {ARMS[c]: {"n": int((m & (pred == c)).sum()),
                                             "precision": float((y[m & (pred == c)] == c).mean())
                                             if (m & (pred == c)).any() else 0.0,
                                             "recall": float(((pred == c) & m & (y == c)).sum() / max((y == c).sum(), 1))}
                                   for c in range(len(ARMS))}})
    return rows


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--al_train_videos", type=int, default=1500, help="SUMO train-map videos (the first)")
    parser.add_argument("--al_test_videos", type=int, default=500, help="SUMO test-map videos (unseen maps)")
    parser.add_argument("--al_depth", type=int, default=6, help="decision tree depth")
    parser.add_argument("--al_min_leaf", type=int, default=30)
    parser.add_argument("--al_target", type=str, default="", help="the roadpp dataset (default: ../../roadpp)")
    parser.add_argument("--al_target_videos", type=int, default=300)
    parser.add_argument("--al_kinds", type=str, default="pre,post",
                        help="the run kinds labelled (2026-12-01, the user: only the runs entering or leaving the "
                             "junction; 'none', a track without Jun, is mostly not at a junction on roadpp)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier, export_text
    dataset = Path(args.dataset_path)
    target = Path(args.al_target) if args.al_target else dataset.parent.parent / "roadpp"
    labels = load_labels(dataset)
    index_file = dataset / "meta" / "maps.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else None
    split = json.loads((dataset / "meta" / "map_split.json").read_text())["splits"]
    kinds = tuple(k.strip() for k in args.al_kinds.split(",") if k.strip())
    Xtr, ytr, ktr = sumo_set(dataset, split["train"][:args.al_train_videos], labels, index, kinds)
    Xte, yte, kte = sumo_set(dataset, split["test"][:args.al_test_videos], labels, index, kinds)
    excluded_sumo = dict(EXCLUDED)
    EXCLUDED.clear()
    tree = DecisionTreeClassifier(max_depth=args.al_depth, min_samples_leaf=args.al_min_leaf, class_weight="balanced",
                                  random_state=0).fit(Xtr, ytr)
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1,
                                    random_state=0).fit(Xtr, ytr)
    res = {"train_runs": len(ytr), "test_runs": len(yte),
           "train_classes": {ARMS[c]: int((ytr == c).sum()) for c in range(len(ARMS))},
           "test_classes": {ARMS[c]: int((yte == c).sum()) for c in range(len(ARMS))},
           "tree": scores(tree, Xte, yte), "forest": scores(forest, Xte, yte),
           "tree_by_kind": {k: scores(tree, Xte[kte == k], yte[kte == k], (0.0, 0.9))
                            for k in KINDS if (kte == k).any()}}
    out = args.output_dir / "rule_lab"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "arm_labeler.pkl", "wb") as fh:
        pickle.dump({"tree": tree, "forest": forest, "features": FEATURES, "arms": ARMS}, fh)

    md = [f"# Hindsight arm labeler (SUMO, scored on unseen test maps; runs {', '.join(kinds)})", "",
          f"Runs with a clear simulator arm: train {len(ytr)} {res['train_classes']}, test {len(yte)} "
          f"{res['test_classes']}. Parked tracks left out (SUMO train + test): {excluded_sumo}.", ""]
    for name in ("tree", "forest"):
        md += [f"## {name}" + (f" (depth {args.al_depth})" if name == "tree" else " (200 trees, upper bound)"), "",
               "| min probability | coverage | precision | " + " | ".join(f"{a} P / R" for a in ARMS) + " |",
               "|---|---|---|" + "---|" * len(ARMS)]
        for r in res[name]:
            md.append(f"| {r['threshold']} | {r['coverage']:.3f} | {r['precision']:.3f} | "
                      + " | ".join(f"{r['per_class'][a]['precision']:.2f} / {r['per_class'][a]['recall']:.2f}"
                                   for a in ARMS) + " |")
        md.append("")
    md += ["Tree by run kind (all / probability >= 0.9):", "", "| kind | coverage | precision |", "|---|---|---|"]
    for k, rs in res["tree_by_kind"].items():
        md += [f"| {k} (p >= {r['threshold']}) | {r['coverage']:.3f} | {r['precision']:.3f} |" for r in rs]
    md += ["", "Tree:", "", "```", export_text(tree, feature_names=FEATURES, class_names=list(ARMS)), "```"]

    # roadpp: the same features, their distribution beside SUMO's, and the tree's labels
    if (target / "gt").exists():
        Xr, kr, _info = roadpp_set(target, args.al_target_videos, kinds)
        if len(Xr):
            P = tree.predict_proba(Xr)
            pred, conf = P.argmax(1), P.max(1)
            res["roadpp"] = {"runs": len(Xr), "kinds": {k: int((kr == k).sum()) for k in KINDS},
                             "labelled": {str(th): {ARMS[c]: int(((conf >= th) & (pred == c)).sum())
                                                     for c in range(len(ARMS))} for th in (0.0, 0.9)}}
            res["roadpp"]["parked_excluded"] = dict(EXCLUDED)
            md += ["", f"## roadpp ({args.al_target_videos} videos, {len(Xr)} runs; no truth)", "",
                   f"Parked tracks left out: {dict(EXCLUDED)}.", "",
                   f"Run kinds: roadpp {res['roadpp']['kinds']}, SUMO test {dict(Counter(kte.tolist()))}.", "",
                   "Labels of the tree: all " + str(res["roadpp"]["labelled"]["0.0"]) + "; probability >= 0.9 "
                   + str(res["roadpp"]["labelled"]["0.9"]), "",
                   "Feature distributions (median [IQR]); the features used by the tree first:", "",
                   "| feature | in tree | SUMO test | roadpp |", "|---|---|---|---|"]
            used = set(int(i) for i in tree.tree_.feature if i >= 0)
            q = lambda a: f"{np.median(a):.3f} [{np.quantile(a, .25):.3f}, {np.quantile(a, .75):.3f}]"
            for j in sorted(range(len(FEATURES)), key=lambda j: (j not in used, j)):
                md.append(f"| {FEATURES[j]} | {'yes' if j in used else ''} | {q(Xte[:, j])} | {q(Xr[:, j])} |")
    rep = config.sync_dir(args, "arm_label")
    (rep / "arm_label.json").write_text(json.dumps(res, indent=1))
    (rep / "arm_label.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[arm_label] wrote {rep / 'arm_label.md'} (labeler: {out / 'arm_labeler.pkl'})")


if __name__ == "__main__":
    main()
