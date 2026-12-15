"""(2026-12-15) R1 step 2: a selection-based shortcut benchmark from real ROAD++ videos (no simulation).

The ROAD++ videos are cut into clips; each clip ends at a decision point and holds the history before it:
  positive clip  [o - H - W, o + 1)   o = an onset of the (ego) head, the head not active in [o - H - W, o)
  negative clip  [t - H - W, t)       no onset (nor any start of the head) in [t - H - W, t + W], the head not active
                                      in [t - H - W, t); t every H + W frames (negatives of one video do not overlap)
D (a distractor that shortcut_stats.py found without an effect on the head, e.g. veh:LftParking = some vehicle parked
on the left): a clip "has D" when some agent of D's group holds D's label in >= --d_on of the clip frames, "lacks D"
when in <= --d_off; clips in between are dropped (D's status must be clear over the whole history the model sees).

Splits (by video, from prim_rules' split: clips of one video stay together), written to <out>/meta/:
  split_rho<r>.json        train / val: aligned clips (pos & D, neg & !D) + disagreeing ones so that a share r agrees;
                           test: the reversed clips of the test videos (pos & !D, neg & D) - the shortcut fails there
  split_rho<r>_nat.json    the same train / val, test: all clips of the test videos (the natural distribution)
  split_nat.json           train / val / test: all clips (the clean reference: D carries no information)
  split_nat_f<k>_rev.json  the clean reference on the reversed test of fold k
Do-pairs <out>_do (the --pr_int format of synth/sumo/run.py --do_from): train-video clips with D, positives first;
  <clip>__ped1 = the clip, <clip>__ped0 = the clip with D's tubes deleted, the labels unchanged (no effect of D: the
  statistical verdict of shortcut_stats.py, not a re-simulation). D's tubes (the label on >= --tube_frac of their
  visible clip frames) get the uid suffix "-dstr" in both arms (prim_rules --pr_int_agent dstr); a clip with a tube
  that holds D's label only partly (e.g. a parked car pulling out) is no pair.
--folds K (default 3): also K folds by video (each video tested once), split_<..>_f<k>.json and <name>_do_f<k>
  (pairs from that fold's train videos; gt linked to <name>_do/gt).
Optional --wod3d: the Waymo 3D files cut the same way (<out>/wod3d/<clip>.npz; prim_rules --pr_wod3d <out>/wod3d).

Run (then an exp config with "dataset_name": <name>, see the printout):
  docker run --rm -v /storage-01/ml-jsha:/storage-01/ml-jsha -v $PWD:/w -w /w cauvid-pipeline \
    python scripts/shortcut_clips.py --d veh:LftParking --name rpp_sc_lpark
"""
import argparse
import json
import os
import random
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SUFFIX = "dstr"
_A = {}


def _winit(cfg):
    from src.exp_roadpp import prim_rules as pr
    _A.update(cfg, pr=pr)


def d_frames(agents, T, g, lab):
    """(T,) bool: some agent of group g holds lab; and the uids of D's tubes / of the partial ones per clip later."""
    on = np.zeros(T, bool)
    for r in agents.values():
        if r["group"] == g and lab in r["lab"]:
            on |= r["lab"][lab]
    return on


def cut(data, s, e, rename=(), delete=()):
    """The gt data of frames [s, e) renumbered 1..e-s; tubes in `rename` get the suffix, tubes in `delete` go."""
    fr = {}
    for t in range(s, e):
        f = dict(data["frames"].get(str(t + 1)) or {})     # every frame key present (--pr_int reads them by index)
        an = {}
        for k, a in (f.get("annos") or {}).items():
            u = str(a.get("tube_uid", ""))
            if u in delete:
                continue
            if u in rename:
                a = {**a, "tube_uid": f"{u}-{SUFFIX}"}
            an[k] = a
        f["annos"] = an
        fr[str(t - s + 1)] = f
    out = {k: v for k, v in data.items() if k not in ("frames", "agent_tubes")}
    out.update(frames=fr, numf=e - s)
    if isinstance(data.get("agent_tubes"), dict):
        out["agent_tubes"] = {(f"{k}-{SUFFIX}" if k in rename else k): v
                              for k, v in data["agent_tubes"].items() if k not in delete}
    return out


def cut_w3d(src, dst, s, e, rename=(), delete=()):
    z = np.load(src, allow_pickle=False)
    uids = [str(u) for u in z["tube_uids"]]
    keep = [i for i, u in enumerate(uids) if u not in delete]
    np.savez_compressed(dst, ego=z["ego"][s:e], obj=z["obj"][keep][:, s:e],
                        tube_uids=np.array([f"{uids[i]}-{SUFFIX}" if uids[i] in rename else uids[i] for i in keep]))


def video_clips(path):
    """Worker: the clips of one video -> [{clip, vid, s, e, y, d, pair}], writing their gt (and the do-pair arms)."""
    pr = _A["pr"]
    vid = Path(path).name[:-len("_gt.json")]
    full = json.loads(Path(path).read_text())
    data = full["data"]
    T, agents, ego = pr.parse_video(data, _A["labels"])
    H, W, head = _A["hist"], _A["win"], _A["head"]
    g, lab = _A["d"].split(":", 1)
    don = d_frames(agents, T, g, lab)
    onsets = pr.head_onsets(ego, head, T)
    active = np.array([head in ego[t] for t in range(T)])
    starts = set(onsets) | set((np.nonzero(active[1:] & ~active[:-1])[0] + 1).tolist())
    cl = []
    # (2026-12-15) the same history for both classes: the head not active and not starting anywhere in the clip
    # before the predicted window (else "the ego stopped a few s ago" separates stop-and-go positives from negatives)
    for o in onsets:
        if o - H - W >= 0 and not active[o - H - W:o].any():
            cl.append((o - H - W, o + 1, 1))
    t = H + W
    while t + W <= T:
        s = t - H - W
        if not any(s <= x <= t + W for x in starts) and not active[s:t].any():
            cl.append((s, t, 0))
            t += H + W
        else:
            t += W
    out = []
    w3 = Path(_A["wod3d"]) / f"{vid}.npz" if _A["wod3d"] else None
    for s, e, y in cl:
        fr = don[s:e].mean()
        d = 1 if fr >= _A["d_on"] else 0 if fr <= _A["d_off"] else None
        if d is None:
            continue
        clip = f"{vid}_c{s:04d}"
        dt, partial = set(), False      # D's tubes in this clip (the label on >= tube_frac of their visible frames)
        for u, r in agents.items():
            if r["group"] != g or lab not in r["lab"]:
                continue
            vis = ~np.isnan(r["box"][s:e, 3])
            hold = r["lab"][lab][s:e] & vis
            if not hold.any():
                continue
            if hold.sum() >= _A["tube_frac"] * vis.sum():
                dt.add(str(u))
            else:
                partial = True
        # (2026-12-15) D's tubes carry the suffix in every clip (prim_rules --pr_calib_exclude dstr: they never enter
        # the horizon / ego speed estimates, in training as in the do-pair arms)
        Path(_A["gt"], f"{clip}_gt.json").write_text(json.dumps({**full, "data": cut(data, s, e, rename=dt)}))
        if w3 is not None and w3.exists():
            cut_w3d(w3, Path(_A["w3_out"]) / f"{clip}.npz", s, e, rename=dt)
        pair = False
        if d == 1 and dt and not partial:   # every clip with D (the folds draw their pairs from their train videos)
            for arm, dl in (("1", ()), ("0", dt)):
                Path(_A["gt_do"], f"{clip}__ped{arm}_gt.json").write_text(
                    json.dumps({**full, "data": cut(data, s, e, rename=dt, delete=dl)}))
                if w3 is not None and w3.exists():
                    cut_w3d(w3, Path(_A["w3_out"]) / f"{clip}__ped{arm}.npz", s, e, rename=dt, delete=dl)
            pair = True
        out.append({"clip": clip, "vid": vid, "s": s, "e": e, "y": y, "d": d, "pair": pair})
    return out


def select(clips, rho, rng):
    """Aligned clips + disagreeing ones so that a share rho of the selection agrees (D <=> event)."""
    al = [c for c in clips if c["y"] == c["d"]]
    dis = [c for c in clips if c["y"] != c["d"]]
    if rho >= 1:
        return al
    n = min(len(dis), int(round(len(al) * (1 - rho) / rho)))
    pos_d = [c for c in dis if c["y"] == 1]           # half of them disagreeing positives (pos & !D), half negatives
    neg_d = [c for c in dis if c["y"] == 0]
    rng.shuffle(pos_d)
    rng.shuffle(neg_d)
    k = min(len(pos_d), n // 2)
    return al + pos_d[:k] + neg_d[:n - k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--d", default="veh:LftParking", help="the distractor <group>:<label>")
    ap.add_argument("--head", default="AV-Stop", help="an ego head (agent heads: not yet)")
    ap.add_argument("--name", default="rpp_sc_lpark", help="the dataset name (synthetic/<name>, synthetic/<name>_do)")
    ap.add_argument("--split_file", default="", help="default: prim_rules' own ROAD++ split (load_split)")
    ap.add_argument("--split_dir", default="/storage-01/ml-jsha/CauVid_output/roadpp/rpp_shortcut",
                    help="the output_dir load_split reads / writes prim_split.json in (as shortcut_stats.py)")
    ap.add_argument("--hist", type=int, default=60, help="history frames before the predicted window")
    ap.add_argument("--win", type=int, default=20)
    ap.add_argument("--d_on", type=float, default=0.5)
    ap.add_argument("--d_off", type=float, default=0.05)
    ap.add_argument("--tube_frac", type=float, default=0.8)
    ap.add_argument("--rhos", default="1.0,0.9")
    ap.add_argument("--min_box_h", type=float, default=0.03)
    ap.add_argument("--wod3d", default="", help="e.g. /storage-01/ml-jsha/CauVid_Data/roadpp/wod3d_c")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3,
                    help="also K folds over the videos (each video tested once; more reversed test clips): "
                         "meta/split_<..>_f<k>.json and do datasets <name>_do_f<k> (gt linked to <name>_do/gt)")
    ap.add_argument("--val_share", type=float, default=0.15)
    a = ap.parse_args()
    os.environ["PR_MIN_BOX_H"] = str(a.min_box_h)
    from src.exp_roadpp import prim_rules as pr
    if pr.agent_head(a.head) is not None:
        raise SystemExit("agent heads: not yet (clips per target track)")

    ds = Path(a.dataset)
    out = ds.parent / "synthetic" / a.name
    out_do = ds.parent / "synthetic" / f"{a.name}_do"
    for p in (out / "gt", out / "meta", out_do / "gt", out_do / "meta"):
        p.mkdir(parents=True, exist_ok=True)
    w3_out = out / "wod3d"
    if a.wod3d:
        w3_out.mkdir(exist_ok=True)
    labels_txt = (ds / "gt" / "label.json").read_text()
    for p in (out, out_do):
        (p / "gt" / "label.json").write_text(labels_txt)
    split = (json.loads(Path(a.split_file).read_text())["splits"] if a.split_file
             else pr.load_split(Path(a.split_dir), ds))
    of = {v: s for s, vs in split.items() for v in vs}
    paths = [str(ds / "gt" / f"{v}_gt.json") for v in sorted(of) if (ds / "gt" / f"{v}_gt.json").exists()]
    paths = paths[:a.videos or None]
    cfg = dict(labels=json.loads(labels_txt), head=a.head, d=a.d, hist=a.hist, win=a.win, d_on=a.d_on,
               d_off=a.d_off, tube_frac=a.tube_frac, split_of=of, gt=str(out / "gt"), gt_do=str(out_do / "gt"),
               wod3d=a.wod3d, w3_out=str(w3_out))
    with ProcessPoolExecutor(a.workers, initializer=_winit, initargs=(cfg,)) as ex:
        clips = [c for cs in ex.map(video_clips, paths, chunksize=4) for c in cs]
    for c in clips:
        c["split"] = of[c["vid"]]
    by = {s: [c for c in clips if c["split"] == s] for s in ("train", "val", "test")}

    def cnt(cs):
        return {k: sum(1 for c in cs if (c["y"], c["d"]) == v) for k, v in
                (("pos_D", (1, 1)), ("pos_noD", (1, 0)), ("neg_D", (0, 1)), ("neg_noD", (0, 0)))}

    summ = {"d": a.d, "head": a.head, "hist": a.hist, "win": a.win, "clips": len(clips),
            "by_split": {s: cnt(cs) for s, cs in by.items()}, "splits": {}}
    rev = [c["clip"] for c in by["test"] if c["y"] != c["d"]]
    nat = [c["clip"] for c in by["test"]]
    for r in (float(x) for x in a.rhos.split(",")):
        rng = random.Random(zlib.crc32(f"{a.name}:{r}".encode()))
        tr, va = select(by["train"], r, rng), select(by["val"], r, rng)
        tag = f"rho{int(round(r * 100))}"
        for suf, te in (("", rev), ("_nat", nat)):
            sp = {"train": sorted(c["clip"] for c in tr), "val": sorted(c["clip"] for c in va), "test": sorted(te)}
            (out / "meta" / f"split_{tag}{suf}.json").write_text(json.dumps({"splits": sp, "d": a.d, "rho": r}))
        summ["splits"][tag] = {"train": cnt(tr), "val": cnt(va)}
    (out / "meta" / "split_nat.json").write_text(json.dumps({"splits": {s: sorted(c["clip"] for c in cs)
                                                                         for s, cs in by.items()}}))
    summ["splits"]["test_rev"] = cnt([c for c in by["test"] if c["y"] != c["d"]])
    pairs = sorted((c for c in by["train"] if c["pair"]), key=lambda c: (-c["y"], zlib.crc32(c["clip"].encode())))
    (out_do / "meta" / "do_split.json").write_text(json.dumps(
        {"splits": {"int": [f"{c['clip']}__ped{x}" for c in pairs for x in (1, 0)]}}))
    (out_do / "meta" / "do_pairs.json").write_text(json.dumps(
        {"target": "distractor", "d": a.d, "agent_suffix": SUFFIX, "source": a.name,
         "note": "ped1 = the clip, ped0 = D's tubes deleted, labels unchanged (no-effect verdict of shortcut_stats)"}))
    summ["pairs"] = {"n": len(pairs), "with_event": sum(c["y"] for c in pairs)}
    summ["folds"] = {}
    for f in range(a.folds):            # (2026-12-15) K folds by video: test = fold f, val = a hashed share of the rest
        def fs(v, f=f):
            if zlib.crc32(f"fold:{v}".encode()) % a.folds == f:
                return "test"
            return "val" if zlib.crc32(f"val:{v}".encode()) % 1000 < a.val_share * 1000 else "train"
        byf = {s: [c for c in clips if fs(c["vid"]) == s] for s in ("train", "val", "test")}
        rev_f = [c["clip"] for c in byf["test"] if c["y"] != c["d"]]
        nat_f = [c["clip"] for c in byf["test"]]
        sf = {}
        for r in (float(x) for x in a.rhos.split(",")):
            rng = random.Random(zlib.crc32(f"{a.name}:{r}:f{f}".encode()))
            tr, va = select(byf["train"], r, rng), select(byf["val"], r, rng)
            tag = f"rho{int(round(r * 100))}"
            for suf, te in (("", rev_f), ("_nat", nat_f)):
                sp = {"train": sorted(c["clip"] for c in tr), "val": sorted(c["clip"] for c in va), "test": sorted(te)}
                (out / "meta" / f"split_{tag}_f{f}{suf}.json").write_text(json.dumps({"splits": sp, "d": a.d, "rho": r,
                                                                                    "fold": f}))
            sf[tag] = {"train": cnt(tr), "val": cnt(va)}
        (out / "meta" / f"split_nat_f{f}.json").write_text(json.dumps(
            {"splits": {s: sorted(c["clip"] for c in cs) for s, cs in byf.items()}, "fold": f}))
        (out / "meta" / f"split_nat_f{f}_rev.json").write_text(json.dumps(        # the clean reference on the
            {"splits": {"train": sorted(c["clip"] for c in byf["train"]),          # reversed test
                        "val": sorted(c["clip"] for c in byf["val"]), "test": sorted(rev_f)}, "fold": f}))
        do_f = out_do.parent / f"{out_do.name}_f{f}"
        (do_f / "meta").mkdir(parents=True, exist_ok=True)
        if not (do_f / "gt").exists():
            (do_f / "gt").symlink_to(Path("..") / out_do.name / "gt")     # relative: survives the mirror
        pf = sorted((c for c in byf["train"] if c["pair"]), key=lambda c: (-c["y"], zlib.crc32(c["clip"].encode())))
        (do_f / "meta" / "do_split.json").write_text(json.dumps(
            {"splits": {"int": [f"{c['clip']}__ped{x}" for c in pf for x in (1, 0)]}}))
        (do_f / "meta" / "do_pairs.json").write_text((out_do / "meta" / "do_pairs.json").read_text())
        sf["test_rev"] = cnt([c for c in byf["test"] if c["y"] != c["d"]])
        sf["pairs"] = {"n": len(pf), "with_event": sum(c["y"] for c in pf)}
        summ["folds"][f] = sf
    (out / "meta" / "clips.json").write_text(json.dumps(clips))
    (out / "meta" / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f"[clips] -> {out} and {out_do}. Exp config: src/exp_roadpp/exp_config/{a.name}.json = full.json + "
          f"\"dataset_name\": \"{a.name}\"; run prim_rules --exp {a.name} --pr_split_file {out}/meta/split_rho100.json "
          f"[--pr_int {a.name}_do --pr_int_agent {SUFFIX} --pr_int_class {a.d.split(':')[0]}]", flush=True)


if __name__ == "__main__":
    main()
