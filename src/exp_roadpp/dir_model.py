"""Direction of a roadpp vehicle from the current and past frames, trained on the human labels (2026-12-01, the user:
train a direction / arm model on the labels we have, then test it; the box-only SUMO labeler confuses own / opp).

Target: the direction of a run (`arm_label` runs, before / after the junction) relative to the ego: same /
opposite / crossing (rule_lab/human_labels/roadpp_runs.csv, the human labels; none / unclear left out), plus pseudo
labels: the runs of the first --dm_videos videos that the SUMO labeler (`arm_label`, forest) labels own / opp with
p >= --dm_pseudo_p and the human did not label (2026-12-01 check: 95 / 95 right at p >= 0.9), their direction from
the arm and the run kind (pre own = same, pre opp = opposite, post own = opposite, post opp = same).

Inputs, causal (only the frame t and the second before it, so the model can serve as a predicate): per run
--dm_frames frames t (evenly over the run), at each
  pixels   the vehicle's crop at t (the box with --dm_margin around it), a pretrained ResNet-50 (torchvision,
           ImageNet) embedding, reduced by PCA (fitted on the training folds)
  box      the box's centre x / bottom y / log height change over the last second (per s), its centre x, bottom y
  labels   the agent's labels at t (`arm_label.LABELS`), the run kind (pre / post: has it been in the junction)
  neighbours the other vehicles at t (`neighbour_inputs`): label shares near it and in its column (about its
           lane), the largest column neighbour's labels (2026-12-01, the user: neighbours / the same direction help)
Feature sets compared: box + labels / pixels / box + labels + neighbours / all / all + neighbours. Logistic regression (balanced classes). Scored by 5-fold
cross-validation grouped by video, on the human-labelled runs only (the pseudo labels train only): per frame, per run
(the mean probability of its frames), and the arm from the direction (own / opp, as the human arm), beside the SUMO
labeler on the same runs. The model of all the data is saved (rule_lab/dir_model.pkl) for a predicate later.

    ./run_roadpp_docker.sh --gpu 0 --dir_model -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab
Writes <output_dir>/sync/<date-time>_dir_model/dir_model.md / .json.
"""
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.exp_roadpp import arm_label as al, config, utils_pipe

DIRS = ("same", "opposite", "crossing")
TO_DIR = {("pre", "own"): "same", ("pre", "opp"): "opposite", ("post", "own"): "opposite", ("post", "opp"): "same"}
TO_ARM = {(k, d): a for (k, a), d in TO_DIR.items()}
PAST = 10                     # frames: the last second
BOX_FEATS = ["dcx_s", "dby_s", "dlogh_s", "cx", "by", "has_past"]


def frame_inputs(t, i):
    """Box features (BOX_FEATS) and the label vector of track t at its index i (only frames <= t[i])."""
    b = t["box"]
    f = t["frames"][i]
    j = int(np.searchsorted(t["frames"], f - PAST))
    cx = (b[:, 0] + b[:, 2]) / 2
    h = np.clip(b[:, 3] - b[:, 1], 1e-4, None)
    if j < i:
        dt = max((f - t["frames"][j]) / al.FPS, 0.1)
        mot = [(cx[i] - cx[j]) / dt, (b[i, 3] - b[j, 3]) / dt, np.log(h[i] / h[j]) / dt, 1.0]
    else:
        mot = [0.0, 0.0, 0.0, 0.0]
    box = [mot[0], mot[1], mot[2], cx[i], b[i, 3], mot[3]]
    labs = [float(x in t["labs"][i]) for x in al.LABELS]
    return box, labs


# (2026-12-01, the user: the neighbours, the vehicles with the same direction help) the other vehicles of the frame
NB_LABELS = ("MovAway", "MovTow", "VehLane", "OutgoLane", "IncomLane", "XingFmLft", "XingFmRht", "Stop")
NB_SCALE = 0.1                # image units: the weight of a neighbour exp(-distance / NB_SCALE)


def neighbour_inputs(tracks, uid, k):
    """Features of the other vehicles at GT frame k (only that frame): the label shares of the neighbours weighted by
    their distance in the image, of the "column" ones (the box overlapping the target's horizontally: about the same
    lane), the labels of the largest column one, the number of vehicles."""
    me = tracks[uid]
    i = int(np.searchsorted(me["frames"], k))
    bt = me["box"][i]
    ct, yt = (bt[0] + bt[2]) / 2, bt[3]
    w_sum, near, col, n_col, big, big_h, n = 0.0, np.zeros(len(NB_LABELS)), np.zeros(len(NB_LABELS)), 0, None, 0.0, 0
    for u, t in tracks.items():
        if u == uid:
            continue
        j = int(np.searchsorted(t["frames"], k))
        if j >= len(t["frames"]) or t["frames"][j] != k:
            continue
        b, labs = t["box"][j], t["labs"][j]
        v = np.array([float(x in labs) for x in NB_LABELS])
        n += 1
        w = np.exp(-(abs((b[0] + b[2]) / 2 - ct) + abs(b[3] - yt)) / NB_SCALE)
        w_sum += w
        near += w * v
        if min(b[2], bt[2]) > max(b[0], bt[0]):               # horizontal overlap: the same column
            n_col += 1
            col += v
            if b[3] - b[1] > big_h:
                big, big_h = v, b[3] - b[1]
    near = near / w_sum if w_sum > 0 else near
    col = col / n_col if n_col else col
    big = big if big is not None else np.zeros(len(NB_LABELS))
    return list(near) + list(col) + list(big) + [float(n_col > 0), float(big_h > bt[3] - bt[1]), min(n, 30) / 30]


def crops(video, wanted, margin, size=224):
    """{(k, box tuple): RGB crop (size, size, 3) uint8} of the GT frames k (1-based) of an mp4."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    out = {}
    by_k = defaultdict(list)
    for k, box in wanted:
        by_k[k].append(box)
    for k in sorted(by_k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(k) - 1, 0))
        ok, img = cap.read()
        if not ok:
            continue
        H, W = img.shape[:2]
        for box in by_k[k]:
            x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half = max(x2 - x1, y2 - y1, 32) * (0.5 + margin)
            xa, xb = int(max(cx - half, 0)), int(min(cx + half, W))
            ya, yb = int(max(cy - half, 0)), int(min(cy + half, H))
            if xb - xa < 4 or yb - ya < 4:
                continue
            out[(k, tuple(box))] = cv2.resize(img[ya:yb, xa:xb], (size, size))[:, :, ::-1].copy()
    cap.release()
    return out


def embedder(device):
    import torchvision
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=w)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(imgs, bs=64):
        out = []
        for s in range(0, len(imgs), bs):
            x = torch.tensor(np.stack(imgs[s:s + bs]), device=device).permute(0, 3, 1, 2).float() / 255
            out.append(net((x - mean) / std).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2048))
    return embed


def load_runs(dataset, human_file, n_videos, labeler, pseudo_p):
    """[(run dict)] human and pseudo runs: video, uid, kind, idx, track, direction, human (bool), arm (human), pred."""
    labels = al.load_labels(dataset)
    human = list(csv.DictReader(open(human_file)))
    hkey = {(r["video"], r["tube_uid"], r["frames"]) for r in human}
    videos = sorted({r["video"] for r in human}
                    | {f.name[:-len("_gt.json")] for f in sorted((dataset / "gt").glob("*_gt.json"))[:n_videos]})
    by_vid = defaultdict(list)
    for r in human:
        by_vid[r["video"]].append(r)
    out = []
    for vid in tqdm(videos, desc="runs"):
        data = json.loads((dataset / "gt" / f"{vid}_gt.json").read_text())["data"]
        runs = al.video_runs(data, labels, ("pre", "post"))
        everyone = al.tracks(data, labels)[0]                  # every vehicle of the video (neighbours)
        feats = np.array([r[4] for r in runs]) if runs else np.zeros((0, len(al.FEATURES)))
        P = labeler.predict_proba(feats) if len(runs) else np.zeros((0, 4))
        for (uid, kind, idx, t, _f), p in zip(runs, P):
            fr = f"{int(t['frames'][idx[0]])}-{int(t['frames'][idx[-1]])}"
            pred = al.ARMS[int(p.argmax())]
            h = next((r for r in by_vid.get(vid, []) if r["tube_uid"] == uid and r["frames"] == fr), None)
            if h is not None:
                if h["direction"] in DIRS:
                    out.append({"video": vid, "uid": uid, "kind": kind, "idx": idx, "t": t, "all": everyone, "dir": h["direction"],
                                "human": True, "arm": h["arm"], "pred": pred, "prob": float(p.max())})
            elif (vid, uid, fr) not in hkey and p.max() >= pseudo_p and pred in ("own", "opp"):
                out.append({"video": vid, "uid": uid, "kind": kind, "idx": idx, "t": t, "all": everyone,
                            "dir": TO_DIR[(kind, pred)], "human": False, "arm": pred, "pred": pred,
                            "prob": float(p.max())})
    return out


DIR_MODEL = "dir_model.pkl"         # in <exp>/rule_lab


def predicate_inputs(vb, has, X, lab, n, t):
    """(rows, features) the inputs of the saved model ("box + labels", as `frame_inputs` and the run kind) of agent
    n[i] at frame t[i] from the tensors of `hand_rules.box_columns` (vb (T, N, 4) boxes, has (T, N), X (T, N, A) the
    label atoms, lab `geo3d.label_index`), and (rows,) bool known (a box at t). Only frames <= t."""
    T = vb.shape[0]
    cx = (vb[..., 0] + vb[..., 2]) / 2
    h = (vb[..., 3] - vb[..., 1]).clamp(min=1e-4)
    labs = torch.stack([X[:, :, lab[x]].any(dim=2) if lab.get(x) else torch.zeros(X.shape[:2], dtype=torch.bool)
                        for x in al.LABELS], dim=2)                             # (T, N, labels)
    jun = X[:, :, lab["Jun"]].any(dim=2) if lab.get("Jun") else torch.zeros(X.shape[:2], dtype=torch.bool)
    been = torch.cat([torch.zeros((1, jun.shape[1]), dtype=torch.long), jun.long().cumsum(0)[:-1]]) > 0  # before t
    F = np.zeros((len(n), len(BOX_FEATS) + len(al.LABELS) + 2))
    known = np.zeros(len(n), dtype=bool)
    for r, (a, f) in enumerate(zip(n.tolist(), t.tolist())):
        if f >= T or not has[f, a]:
            continue
        known[r] = True
        past = torch.nonzero(has[max(f - PAST, 0):f, a]).flatten()
        if len(past):
            j = max(f - PAST, 0) + int(past[0])
            dt = max((f - j) / al.FPS, 0.1)
            mot = [float(cx[f, a] - cx[j, a]) / dt, float(vb[f, a, 3] - vb[j, a, 3]) / dt,
                   float(torch.log(h[f, a] / h[j, a])) / dt, 1.0]
        else:
            mot = [0.0, 0.0, 0.0, 0.0]
        post = bool(been[f, a])
        F[r] = [mot[0], mot[1], mot[2], float(cx[f, a]), float(vb[f, a, 3]), mot[3]] + \
            [float(v) for v in labs[f, a]] + [float(not post), float(post)]
    return F, known


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--dm_videos", type=int, default=300, help="roadpp videos for the pseudo labels (the first)")
    parser.add_argument("--dm_pseudo_p", type=float, default=0.9)
    parser.add_argument("--dm_labeler_exp", type=str, default="sumo_maps_v8")
    parser.add_argument("--dm_frames", type=int, default=3, help="frames per run")
    parser.add_argument("--dm_margin", type=float, default=0.3, help="crop: the box and this share around it")
    parser.add_argument("--dm_pca", type=int, default=64)
    parser.add_argument("--dm_folds", type=int, default=5)
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dataset = Path(args.dataset_path)
    with open(args.output_dir.parent / args.dm_labeler_exp / "rule_lab" / "arm_labeler.pkl", "rb") as fh:
        labeler = pickle.load(fh)["forest"]
    runs = load_runs(dataset, args.output_dir / "rule_lab" / "human_labels" / "roadpp_runs.csv", args.dm_videos,
                     labeler, args.dm_pseudo_p)
    print(f"[dir_model] runs: human {sum(r['human'] for r in runs)}, pseudo {sum(not r['human'] for r in runs)}; "
          f"directions {dict(Counter(r['dir'] for r in runs))}")

    # the frames of each run, their causal inputs and crops
    samples = []                                     # (run index, frame k, box tuple, box feats, label feats)
    for ri, r in enumerate(runs):
        pos = np.unique(np.linspace(0, len(r["idx"]) - 1, args.dm_frames).round().astype(int))
        for p in pos:
            i = int(r["idx"][p])
            box, labs = frame_inputs(r["t"], i)
            labs += [float(r["kind"] == "pre"), float(r["kind"] == "post")]
            k = int(r["t"]["frames"][i])
            samples.append((ri, k, tuple(float(x) for x in r["t"]["box"][i]), box, labs,
                            neighbour_inputs(r["all"], r["uid"], k)))
    embed = embedder(getattr(args, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu"))
    by_vid = defaultdict(list)
    for s in samples:
        by_vid[runs[s[0]]["video"]].append((s[1], s[2]))
    crop = {}
    for vid, want in tqdm(by_vid.items(), desc="crops"):
        for (k, box), img in crops(dataset / "videos" / f"{vid}.mp4", want, args.dm_margin).items():
            crop[(vid, k, box)] = img
    keep = [s for s in samples if (runs[s[0]]["video"], s[1], s[2]) in crop]
    E = embed([crop[(runs[s[0]]["video"], s[1], s[2])] for s in tqdm(keep, desc="embed")])
    B = np.array([s[3] for s in keep])
    L = np.array([s[4] for s in keep])
    N = np.array([s[5] for s in keep])
    y = np.array([DIRS.index(runs[s[0]]["dir"]) for s in keep])
    run_of = np.array([s[0] for s in keep])
    is_h = np.array([runs[s[0]]["human"] for s in keep])
    groups = np.array([runs[s[0]]["video"] for s in keep])
    print(f"[dir_model] {len(keep)} frames of {len(set(run_of))} runs (of {len(samples)} wanted)")

    def make(kind):
        """Scaler (+ PCA of the pixel embedding for "pixels") + logistic regression."""
        steps = [StandardScaler()] + ([PCA(n_components=args.dm_pca, random_state=0)] if kind == "pixels" else [])
        return make_pipeline(*steps, LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5))

    sets = {"box + labels": lambda m: np.hstack([B[m], L[m]]), "pixels": lambda m: E[m],
            "box + labels + neighbours": lambda m: np.hstack([B[m], L[m], N[m]]),
            "all": None, "all + neighbours": None}           # all: box, labels (, neighbours), pixels by PCA
    res = {"runs": {"human": int(sum(r["human"] for r in runs)), "pseudo": int(sum(not r["human"] for r in runs))},
           "frames": len(keep), "sets": {}}
    hv = np.unique(groups[is_h])
    folds = list(GroupKFold(n_splits=min(args.dm_folds, len(hv))).split(hv, groups=hv))
    for name, get in sets.items():
        prob = np.full((len(keep), len(DIRS)), np.nan)
        for tr_v, te_v in folds:
            te = is_h & np.isin(groups, hv[te_v])
            tr = ~np.isin(groups, hv[te_v])                      # human of the other folds + every pseudo label
            if name.startswith("all"):                            # the pixels by PCA (fitted on the training part)
                pca = PCA(n_components=args.dm_pca, random_state=0).fit(E[tr])
                nb = name.endswith("neighbours")
                Xtr = np.hstack([B[tr], L[tr]] + ([N[tr]] if nb else []) + [pca.transform(E[tr])])
                Xte = np.hstack([B[te], L[te]] + ([N[te]] if nb else []) + [pca.transform(E[te])])
                clf = make("box").fit(Xtr, y[tr])
                prob[te] = clf.predict_proba(Xte)
            else:
                clf = make("pixels" if name == "pixels" else "box").fit(get(tr), y[tr])
                prob[te] = clf.predict_proba(get(te))
        m = is_h & ~np.isnan(prob[:, 0])
        pf = prob[m].argmax(1)
        # per run: the mean probability of its frames
        rp = defaultdict(list)
        for ri, p in zip(run_of[m], prob[m]):
            rp[ri].append(p)
        rr = {ri: int(np.mean(ps, 0).argmax()) for ri, ps in rp.items()}
        run_ok = [DIRS[rr[ri]] == runs[ri]["dir"] for ri in rr]
        arm_ok = [TO_ARM.get((runs[ri]["kind"], DIRS[rr[ri]])) == runs[ri]["arm"] for ri in rr
                  if runs[ri]["arm"] in ("own", "opp")]
        conf = np.zeros((len(DIRS), len(DIRS)), dtype=int)
        for a, b in zip(y[m], pf):
            conf[a, b] += 1
        res["sets"][name] = {"frame_acc": float((pf == y[m]).mean()), "run_acc": float(np.mean(run_ok)),
                             "arm_acc_own_opp": float(np.mean(arm_ok)) if arm_ok else None, "runs": len(rr),
                             "confusion": conf.tolist()}
    # the SUMO labeler on the same human runs (hindsight: the whole track, future included)
    hr_ = [r for r in runs if r["human"] and r["arm"] in al.ARMS]
    res["sumo_labeler_arm_acc"] = float(np.mean([r["pred"] == r["arm"] for r in hr_])) if hr_ else None
    hr2 = [r for r in hr_ if r["arm"] in ("own", "opp")]
    res["sumo_labeler_arm_acc_own_opp"] = float(np.mean([r["pred"] == r["arm"] for r in hr2])) if hr2 else None

    # the model of all the data, for the predicate dir:<direction> (`hand_rules`, `predicate_inputs`): the set
    # "box + labels" (2026-12-01, the user: the best set, no neighbours; it was best in the cross-validation too:
    # run accuracy 0.787, all 0.782, with neighbours 0.759)
    # only the videos of the train split (the rules are scored on val: a direction model that saw a val video would
    # flatter it); the split = the videos of the train box file (step_dataset)
    train_vids = set(torch.load(args.output_dir / "step_dataset_output" / "atoms" / "train_boxes.pt",
                                map_location="cpu"))
    in_train = np.isin(groups, list(train_vids))
    final = make("box").fit(np.hstack([B, L])[in_train], y[in_train])
    res["final_model"] = {"frames": int(in_train.sum()), "runs": int(len(set(run_of[in_train]))),
                          "left_out_not_train_split": int((~in_train).sum())}
    out = args.output_dir / "rule_lab"
    with open(out / DIR_MODEL, "wb") as fh:
        pickle.dump({"clf": final, "set": "box + labels", "dirs": DIRS, "box_feats": BOX_FEATS,
                     "train_videos_only": True,
                     "labels": list(al.LABELS), "past": PAST}, fh)

    md = ["# Direction of a vehicle from its current and past frames (roadpp, human labels)", "",
          f"Runs: human {res['runs']['human']}, pseudo {res['runs']['pseudo']} (SUMO labeler p >= {args.dm_pseudo_p}); "
          f"{len(keep)} frames. {len(folds)}-fold cross-validation grouped by video, scored on the human runs only.", "",
          "| inputs | frame accuracy | run accuracy | arm accuracy (own / opp runs) |", "|---|---|---|---|"]
    for name, s in res["sets"].items():
        md.append(f"| {name} | {s['frame_acc']:.3f} | {s['run_acc']:.3f} ({s['runs']} runs) | "
                  + (f"{s['arm_acc_own_opp']:.3f}" if s["arm_acc_own_opp"] is not None else "-") + " |")
    f3 = lambda v: "-" if v is None else f"{v:.3f}"
    md += ["", f"SUMO hindsight labeler on the same human runs (whole track, future included): arm accuracy "
           f"{f3(res['sumo_labeler_arm_acc'])}, own / opp runs {f3(res['sumo_labeler_arm_acc_own_opp'])}.", ""]
    for name, s in res["sets"].items():
        md += [f"{name}, frames (rows: human, columns: model):", "", "| | " + " | ".join(DIRS) + " |",
               "|---|" + "---|" * len(DIRS)]
        md += [f"| {d} | " + " | ".join(str(x) for x in row) + " |" for d, row in zip(DIRS, s["confusion"])]
        md.append("")
    md += [f"Saved model (dir_model.pkl, the set box + labels): the train-split videos only, "
           f"{res['final_model']['runs']} runs / {res['final_model']['frames']} frames "
           f"({res['final_model']['left_out_not_train_split']} frames of val / test videos left out)."]
    rep = config.sync_dir(args, "dir_model")
    (rep / "dir_model.json").write_text(json.dumps(res, indent=1))
    (rep / "dir_model.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[dir_model] wrote {rep / 'dir_model.md'} (model: {out / 'dir_model.pkl'})")


if __name__ == "__main__":
    main()
