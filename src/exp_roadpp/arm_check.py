"""Human check of the hindsight arm labels on roadpp (2026-12-01, the user: the accuracy on roadpp by a human check).

Make: the runs of `arm_label` (entering / leaving the junction, parked vehicles left out) of the first --ac_videos
roadpp videos, labelled by the SUMO labeler (`arm_label`, rule_lab/arm_labeler.pkl of --ac_labeler_exp, the forest by
default), the ones with probability >= --ac_min_p; up to --ac_per_class per predicted arm, sampled. Per sample one
image: three frames of the run (first, middle, last) side by side, the vehicle's box drawn (a circle around a small
one), and the middle frame enlarged around the box. The check is blind: the
images and annotations.csv do not show the predicted arm (key.json keeps it).

    ./run_roadpp_docker.sh --gpu 0 --arm_check -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab
Writes <output_dir>/sync/<date-time>_arm_check/ (images/, index.html, annotations.csv, key.json, README.md). Label
in index.html (buttons, keys 1 - 6; "Download CSV" saves the answers as annotations.csv), or fill the column "arm"
of annotations.csv (own / opp / left / right / none / unclear); then score it:

    ./run_roadpp_docker.sh --gpu 0 --arm_check -- --exp full --machine dgx-jing --run_id 20261201-sim2real_lab \\
        --ac_score <that folder>/annotations.csv
"""
import csv
import json
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.exp_roadpp import arm_label as al, config, utils_pipe

README = """# Arm check

Each image shows one vehicle (green box; a yellow circle around a small one) at three moments: the first, a middle
and the last frame of one run of its track; the fourth panel enlarges the middle frame around the vehicle. The run is either the part BEFORE the vehicle enters the junction ("pre": which road it comes from) or
the part AFTER it leaves the junction ("post": which road it drives away on). The kind is in annotations.csv.

Write in the column "arm" which ROAD of the junction the vehicle is on during the run (not which way it drives),
relative to the ego (the camera car), which approaches the junction on its own road:

  own     the ego's road (e.g. a car ahead of the ego going the same way, before the junction; or a car leaving
          the junction toward the ego on the ego's road)
  opp     the road straight across the junction (e.g. an oncoming car before the junction; or a car that went
          straight through, driving away beyond the junction)
  left    the road to the left of the ego's road
  right   the road to the right of the ego's road
  none    not at a junction / no such road (e.g. a parked car, a driveway)
  unclear cannot tell from the frames

Leave "note" for anything worth knowing. Do not look at key.json before you are done.
"""


# The labelling page (2026-12-01, the user: label by clicking): one sample at a time, a button (or key 1 - 6) per
# answer, then the next one; the answers stay in the browser (localStorage), "Download CSV" saves annotations.csv
# (the columns `score` reads).
HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Arm check</title>
<style>
body{font-family:sans-serif;margin:16px;background:#111;color:#eee}
img{max-width:100%;border:1px solid #444}
button{font-size:18px;margin:4px;padding:8px 16px;border-radius:6px;border:1px solid #666;background:#333;color:#eee;cursor:pointer}
button.on{background:#2a7;border-color:#2a7}
#bar{margin:8px 0}#info{font-size:16px;color:#aaa}input{font-size:16px;width:50%;padding:4px}
.def{font-size:14px;color:#aaa;max-width:1100px}
</style></head><body>
<div id="info"></div>
<img id="img">
<div id="bar"></div>
<div>note: <input id="note" placeholder="optional"></div>
<div style="margin-top:8px">
<button onclick="go(-1)">&larr; prev</button><button onclick="go(1)">next &rarr;</button>
<button onclick="nextOpen()">next unlabelled</button><button onclick="download()">Download CSV</button>
</div>
<p class="def">Label the ROAD the vehicle is on, not the way it drives. <b>pre</b>: the road it comes from (before
the junction); <b>post</b>: the road it drives away on (after the junction). Relative to the ego (camera car):
<b>own</b> the ego's road (this side of the junction), <b>opp</b> the road straight across the junction (beyond it),
<b>left</b> / <b>right</b> the side roads, <b>none</b> not at a junction (e.g. parked, driveway), <b>unclear</b> cannot
tell. Examples: a car ahead of the ego going the same way is <b>own</b> before the junction (pre) and <b>opp</b> after
it went straight through (post); an oncoming car is <b>opp</b> before the junction (pre) and <b>own</b> once it passed
the junction toward the ego (post). Keys 1 - 6 = the buttons, arrows = prev / next.</p>
<script>
const rows = __ROWS__;
const ARMS = ["own", "opp", "left", "right", "none", "unclear"];
const KEY = "arm_check:" + location.pathname;
let ans = {}; try { ans = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = 0;
function save() { try { localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} }
function show() {
  const r = rows[i], a = ans[r.id] || {};
  const done = rows.filter(x => (ans[x.id] || {}).arm).length;
  document.getElementById("info").textContent =
    `${i + 1} / ${rows.length}   (labelled ${done})   sample ${r.id}   ${r.kind}   ${r.video} frames ${r.frames}`;
  document.getElementById("img").src = r.image;
  document.getElementById("bar").innerHTML = ARMS.map((x, k) =>
    `<button class="${a.arm === x ? "on" : ""}" onclick="pick('${x}')">${k + 1} ${x}</button>`).join("");
  document.getElementById("note").value = a.note || "";
}
function pick(x) {
  const r = rows[i]; ans[r.id] = Object.assign(ans[r.id] || {}, {arm: x}); save();
  if (i < rows.length - 1) i++; show();
}
function go(d) { i = Math.min(Math.max(i + d, 0), rows.length - 1); show(); }
function nextOpen() { const k = rows.findIndex(x => !(ans[x.id] || {}).arm); if (k >= 0) { i = k; show(); } }
document.getElementById("note").addEventListener("input", e => {
  const r = rows[i]; ans[r.id] = Object.assign(ans[r.id] || {}, {note: e.target.value}); save();
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = parseInt(e.key); if (k >= 1 && k <= ARMS.length) pick(ARMS[k - 1]);
  if (e.key === "ArrowLeft") go(-1); if (e.key === "ArrowRight") go(1);
});
function download() {
  const q = v => '"' + String(v || "").replace(/"/g, '""') + '"';
  const head = ["id", "image", "video", "tube_uid", "kind", "frames", "arm", "note"];
  const lines = [head.join(",")].concat(rows.map(r => { const a = ans[r.id] || {};
    return [r.id, r.image, r.video, r.tube_uid, r.kind, r.frames, a.arm, a.note].map(q).join(","); }));
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  const el = document.createElement("a"); el.href = url; el.download = "annotations.csv"; el.click();
}
nextOpen(); show();
</script></body></html>
"""


def frames_of(video, ks):
    """{k: BGR image} of the GT frames ks (1-based) of an mp4."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    out = {}
    for k in sorted(set(ks)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(k) - 1, 0))
        ok, img = cap.read()
        if ok:
            out[k] = img
    cap.release()
    return out


def sample_image(video, t, idx, out_file, width=640):
    """Three frames of the run idx of track t, the box drawn, side by side; False if the video cannot be read."""
    import cv2
    pos = [idx[0], idx[len(idx) // 2], idx[-1]]
    ks = [int(t["frames"][i]) for i in pos]
    imgs = frames_of(video, ks)
    if len(imgs) < len(set(ks)):
        return False
    tiles, crop = [], None
    for j, (i, k) in enumerate(zip(pos, ks)):
        img = imgs[k].copy()
        H, W = img.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in t["box"][i] * np.array([W, H, W, H]))
        cx, cy, r = (x1 + x2) // 2, (y1 + y2) // 2, max(x2 - x1, y2 - y1)
        clean = img.copy()
        cv2.rectangle(clean, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 255, 0), 1)       # thin: the crop
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), max(2, min(6, r // 15)))
        if r < 80:                                          # a small (far) vehicle: a circle to find it
            cv2.circle(img, (cx, cy), r + 60, (0, 255, 255), 5)
        if j == 1:                                          # the middle frame enlarged around the box
            half = max(3 * r, 150)
            ya, yb, xa, xb = max(cy - half, 0), min(cy + half, H), max(cx - half, 0), min(cx + half, W)
            crop = clean[ya:yb, xa:xb]
        cv2.putText(img, f"frame {k}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
        tiles.append(cv2.resize(img, (width, int(H * width / W))))
    th = tiles[0].shape[0]
    tiles.append(cv2.resize(crop, (int(crop.shape[1] * th / crop.shape[0]), th)))
    cv2.imwrite(str(out_file), np.concatenate(tiles, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def make(args):
    labeler_file = args.output_dir.parent / args.ac_labeler_exp / "rule_lab" / "arm_labeler.pkl"
    with open(labeler_file, "rb") as fh:
        lab = pickle.load(fh)
    if list(lab["features"]) != list(al.FEATURES):
        raise ValueError(f"{labeler_file}: other features than arm_label.FEATURES (rerun --arm_label)")
    model = lab[args.ac_model]
    dataset = Path(args.dataset_path)
    labels = al.load_labels(dataset)
    runs, small = [], 0                                     # (video, uid, kind, idx, track, features)
    for f in tqdm(sorted((dataset / "gt").glob("*_gt.json"))[:args.ac_videos], desc="roadpp runs"):
        vid = f.name[:-len("_gt.json")]
        data = json.loads(f.read_text())["data"]
        for uid, kind, idx, t, feat in al.video_runs(data, labels, ("pre", "post")):
            # (2026-12-01, the user: too small to label) the run's largest box height in pixels (1280 high)
            if (t["box"][idx, 3] - t["box"][idx, 1]).max() * 1280 < args.ac_min_box_px:
                small += 1
                continue
            runs.append((vid, uid, kind, idx, t, feat))
    P = model.predict_proba(np.array([r[5] for r in runs]))
    pred, conf = P.argmax(1), P.max(1)
    rng = random.Random(args.ac_seed)
    picked = []
    for c in range(len(al.ARMS)):
        cand = [i for i in range(len(runs)) if pred[i] == c and args.ac_min_p <= conf[i] < args.ac_max_p]
        picked += rng.sample(cand, min(args.ac_per_class, len(cand)))
    rng.shuffle(picked)                                     # the arms mixed: no order to guess from
    out = config.sync_dir(args, "arm_check")
    (out / "images").mkdir(exist_ok=True)
    rows, key = [], {}
    for n, i in enumerate(tqdm(picked, desc="images")):
        vid, uid, kind, idx, t, _ = runs[i]
        name = f"{n:03d}.jpg"
        if not sample_image(dataset / "videos" / f"{vid}.mp4", t, idx, out / "images" / name):
            continue
        sid = f"{n:03d}"
        rows.append({"id": sid, "image": f"images/{name}", "video": vid, "tube_uid": uid, "kind": kind,
                     "frames": f"{int(t['frames'][idx[0]])}-{int(t['frames'][idx[-1]])}", "arm": "", "note": ""})
        key[sid] = {"pred": al.ARMS[int(pred[i])], "prob": float(conf[i])}
    with open(out / "annotations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    (out / "key.json").write_text(json.dumps({"labeler": str(labeler_file), "model": args.ac_model,
                                             "min_p": args.ac_min_p, "max_p": args.ac_max_p, "runs": len(runs),
                                             "min_box_px": args.ac_min_box_px, "small_runs_left_out": small,
                                             "labelled": {al.ARMS[c]: int(((pred == c) & (conf >= args.ac_min_p)
                                                                           & (conf < args.ac_max_p)).sum())
                                                          for c in range(len(al.ARMS))},
                                             "samples": key}, indent=1))
    (out / "README.md").write_text(README)
    (out / "index.html").write_text(HTML.replace("__ROWS__", json.dumps(
        [{k: r[k] for k in ("id", "image", "video", "tube_uid", "kind", "frames")} for r in rows])))
    print(f"[arm_check] {small} runs with a box below {args.ac_min_box_px} px left out; {len(rows)} samples of "
          f"{len(runs)} runs (labelled with p >= {args.ac_min_p}: "
          f"{json.loads((out / 'key.json').read_text())['labelled']}) in {out}")


def score(args):
    csv_file = Path(args.ac_score)
    key = json.loads((csv_file.parent / "key.json").read_text())["samples"]
    with open(csv_file) as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("arm", "").strip()]
    per = {a: Counter() for a in al.ARMS}
    for r in rows:
        p, a = key[r["id"]]["pred"], r["arm"].strip().lower()
        per[p]["checked"] += 1
        per[p]["unclear" if a == "unclear" else ("right" if a == p else "wrong")] += 1
        if a not in (p, "unclear"):
            per[p][f"as {a}"] += 1
    md = [f"# Arm check: {csv_file}", "", "Precision of each predicted arm (unclear left out).", "",
          "| predicted | checked | right | wrong | unclear | precision | what the wrong ones are |", "|---|---|---|---|---|---|---|"]
    tot = Counter()
    for a, c in per.items():
        tot.update({k: v for k, v in c.items() if k in ("checked", "right", "wrong", "unclear")})
        prec = c["right"] / max(c["right"] + c["wrong"], 1)
        md.append(f"| {a} | {c['checked']} | {c['right']} | {c['wrong']} | {c['unclear']} | {prec:.3f} | "
                  + ", ".join(f"{k} {v}" for k, v in c.items() if k.startswith("as ")) + " |")
    md.append(f"| all | {tot['checked']} | {tot['right']} | {tot['wrong']} | {tot['unclear']} | "
              f"{tot['right'] / max(tot['right'] + tot['wrong'], 1):.3f} | |")
    (csv_file.parent / "score.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--ac_videos", type=int, default=300, help="roadpp videos (the first, gt/*_gt.json)")
    parser.add_argument("--ac_labeler_exp", type=str, default="sumo_maps_v8", help="the exp with rule_lab/arm_labeler.pkl")
    parser.add_argument("--ac_model", type=str, default="forest", choices=("forest", "tree"))
    parser.add_argument("--ac_min_p", type=float, default=0.9, help="only runs labelled with this probability")
    parser.add_argument("--ac_max_p", type=float, default=1.01,
                        help="only runs labelled below this probability (e.g. 0.9 after a check of >= 0.9)")
    parser.add_argument("--ac_min_box_px", type=float, default=30.0,
                        help="leave out runs whose largest box is lower than this (pixels of the 1280 high frame; "
                             "2026-12-01 check: 2 of the 5 'unclear' below 30 px, 7 of the 95 labelled)")
    parser.add_argument("--ac_per_class", type=int, default=50)
    parser.add_argument("--ac_seed", type=int, default=0)
    parser.add_argument("--ac_score", type=str, default="", help="score a filled annotations.csv instead")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    if args.ac_score:
        score(args)
    else:
        make(args)


if __name__ == "__main__":
    main()
