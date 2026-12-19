"""(2026-12-19) Where the GBM beats the rules: test onsets of finished prim_rules runs (--pr_gap_cases, the default
since 2026-12-19) by their detection at the budget-1 operating points (val / calibration thresholds):
  gbm_only    the GBM detects, R + timing + list does not (the gap)
  both_miss   neither detects
  rules_only  the rules detect, the GBM does not (contrast)
rendered with rule_viz. Clip: annotated onset -3 s .. +3 s (the label is delayed by --pr_label_delay in the runs: the
detection window is the first 2 s of the annotated action). Left: the frame, the target (agent heads; green: label
on), the other road users; right: both systems' verdicts, the list rules firing in the window (pooled precision), the
GBM's top-gain atoms that are on at its best window frame, the annotated labels of the target / ego; bottom: label,
window, rules' alarms and the GBM's alarms at budget 1. Writes <sync>/<time>_gap_viz/: mp4 + png per clip, index.md
(an empty note column), cases.json.

Server only:
  docker run ... python scripts/gap_viz.py --split .../meta/split_211_f0.json \
      --tags rph_d3hpssofcn-s211f0_Car_MovAway,rph_d3hpssofcn-s211f0_AV-Mov,rph_d3hpssofcn-s211f0_Car_Stop
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FPS = 10
PRE, POST = 30, 30
CATS = ("gbm_only", "both_miss", "rules_only")


def latest_run(sync, tag):
    best = None
    for d in sorted(Path(sync).glob("2026*_prim_rules*")):
        f = d / "prim_rules.json"
        if f.exists() and json.loads(f.read_text()).get("tag") == tag:
            best = f
    return best


def uids_of(job):
    """Tube uids of one test video (agent heads: the unit key holds the uid, not the video)."""
    v, path = job
    data = json.loads(Path(path).read_text())["data"]
    return v, {a["tube_uid"] for fr in data["frames"].values() for a in (fr.get("annos") or {}).values()
               if "tube_uid" in a}


def _wrap(s, n=48):
    out, cur = [], ""
    for w in s.split(" "):
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def build_case(job):
    path, labels, c = job
    from src.exp_roadpp import prim_rules as pr
    data = json.loads(Path(path).read_text())["data"]
    T, agents, ego = pr.parse_video(data, labels)
    lab_name = c["head"].split(":", 1)[1] if ":" in c["head"] else c["head"]
    r = agents.get(c["uid"]) if c["uid"] else None
    off = c["unit_lo"]                     # unit-relative -> video frames
    o_ann = off + c["onset"] - c["delay"]   # the annotated onset
    t0, t1 = max(0, o_ann - PRE), min(T, o_ann + POST)
    aL = {off + t for t in (c.get("alarm_list_b1") or [])}
    aG = {off + t for t in (c.get("alarm_gbm_b1") or [])}
    det = lambda x: "-" if x is None else ("detects" if x else "misses")
    info = [(f"rules (R+T+list) @1 FA/min: {det(c.get('det_list_b1'))}", None),
            (f"GBM @1 FA/min: {det(c.get('det_gbm_b1'))} (max {c.get('gbm_max')}, thr "
             f"{(c.get('gbm_thr_b1') or 0):.3f})", None),
            (f"list cut tau {c.get('b1_tau')}  -  list rules in the window (prec.):", None)]
    for rule, p in (c.get("list_fired") or [])[:2]:
        info += [(ln, None) for ln in _wrap(f"{p:.2f} {rule}")]
    if not c.get("list_fired"):
        info.append(("(none fires)", None))
    info.append(("- GBM top atoms on -", None))
    info += [(ln, None) for ln in _wrap(", ".join((c.get("gbm_atoms") or [])[:6]))]
    frames = []
    for t in range(t0, t1):
        if r is not None:
            b = r["box"][t]
            lab_on = bool(r["lab"].get(lab_name, np.zeros(T, bool))[t])
            labs = sorted(n for n, y in r["lab"].items() if y[t])
        else:
            b = np.full(4, np.nan)
            lab_on = c["head"] in ego[t]
            labs = sorted(ego[t])
        others = [[("v" if o["group"] == "veh" else "p")] + list(o["box"][t]) for u, o in agents.items()
                  if u != c["uid"] and o["group"] != "tl" and np.isfinite(o["box"][t][0])]
        frames.append({"t": t, "box": list(b) if np.isfinite(b[0]) else None, "label": lab_on, "others": others,
                       "fired": [], "alarm": t in aL, "alarms": [t in aL, t in aG], "masked": False,
                       "closest": None, "states": info + [(ln, None) for ln in _wrap("labels now: " + ", ".join(labs[:6]))]})
    return {**c, "kind": "TP" if c.get("det_list_b1") else "FN", "onset": o_ann, "episode": None,
            "label_name": lab_name, "frames": frames, "ego": r is None,
            "alarm_names": ["rules @1", "GBM @1"], "one_col": True, "states_title": "budget 1 FA/min: rules vs GBM"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/storage-01/ml-jsha/CauVid_Data/roadpp")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sync", default="/storage-01/ml-jsha/CauVid_output/roadpp/full/sync")
    ap.add_argument("--tags", required=True, help="run tags (comma), e.g. rph_d3hpssofcn-s211f0_Car_MovAway")
    ap.add_argument("--per_cat", default="gbm_only:10,both_miss:3,rules_only:3", help="clips per head and category")
    ap.add_argument("--delay", type=int, default=20, help="the runs' --pr_label_delay (frames)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--fps_out", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from src.exp_roadpp import rule_viz
    t0 = time.time()
    ds = Path(a.dataset)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    vids = [v for v in sorted(json.loads(Path(a.split).read_text())["splits"]["test"])
            if (ds / "gt" / f"{v}_gt.json").exists()]
    gt = lambda v: str(ds / "gt" / f"{v}_gt.json")
    uid_vid = None
    rng = random.Random(a.seed)
    want = {k: int(n) for k, n in (x.split(":") for x in a.per_cat.split(","))}
    pick, counts = [], {}
    for tag in a.tags.split(","):
        f = latest_run(a.sync, tag)
        if f is None:
            print(f"[gap_viz] no run {tag}", flush=True)
            continue
        j = json.loads(f.read_text())
        head = j["args"]["pr_head"]
        oc = [c for c in j.get("onset_cases") or [] if "det_list_b1" in c]
        if not oc:
            print(f"[gap_viz] {tag}: no gap cases (a run before --pr_gap_cases)", flush=True)
            continue
        agent = ":" in head
        if agent and uid_vid is None:
            uid_vid = {}
            with ProcessPoolExecutor(a.workers) as ex:
                for v, us in ex.map(uids_of, [(v, gt(v)) for v in vids], chunksize=4):
                    uid_vid.update({u: v for u in us})
        by = {k: [] for k in CATS}
        for c in oc:
            dL, dG = c.get("det_list_b1"), c.get("det_gbm_b1")
            k = "gbm_only" if dG and not dL else "both_miss" if not dG and not dL else "rules_only" if dL and not dG \
                else None
            if k is None:
                continue
            if agent:
                uid, lo = str(c["vid"]).rsplit("|", 1)
                video, unit_lo = uid_vid.get(uid), int(lo)
            else:
                uid, video, unit_lo = None, str(c["vid"]), 0
            if video is None:
                continue
            by[k].append({**c, "head": head, "uid": uid, "video": video, "unit_lo": unit_lo, "delay": a.delay,
                          "category": k, "tag": tag})
        counts[head] = {k: len(v) for k, v in by.items()} | {"both_detect": sum(
            bool(c.get("det_list_b1")) and bool(c.get("det_gbm_b1")) for c in oc), "onsets": len(oc)}
        for k, n in want.items():
            pick += rng.sample(by[k], min(n, len(by[k])))
    out = Path(a.sync) / f"{time.strftime('%Y%m%d-%H%M%S')}_gap_viz"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(a.workers, max(len(pick), 1))) as ex:
        built = list(ex.map(build_case, [(gt(c["video"]), labels, c) for c in pick]))
    names = [f"{c['head'].replace(':', '_')}_{c['category']}_{c['video'][:20]}_{str(c['uid'] or 'ego')[:8]}"
             f"_f{b['onset']}.mp4" for c, b in zip(pick, built)]
    jobs = [(b, str(ds / "videos" / f"{b['video']}.mp4"), str(out / nm), a.fps_out,
             f"{b['head']} [{b['category']}]", [], FPS, a.delay) for b, nm in zip(built, names)]
    with ProcessPoolExecutor(min(a.workers, max(len(jobs), 1))) as ex:
        done = list(ex.map(rule_viz.render_case, jobs))
    md = ["# Where the GBM beats the rules (budget 1 FA/min)", "",
          f"Split `{a.split}` (test). Onsets per head: " + "; ".join(
              f"{h}: " + ", ".join(f"{k} {v}" for k, v in d.items()) for h, d in counts.items()), "",
          "gbm_only: the GBM detects, R + timing + list does not; both_miss; rules_only. Clip: annotated onset "
          "-3 s .. +3 s; window = the first 2 s of the action. Fill the note column: what happens, what would a "
          "rule need to see?", "",
          "| clip | head | category | list rules in window | GBM atoms on | note |", "|---|---|---|---|---|---|"]
    summ = []
    for c, d in zip(pick, done):
        lr = "; ".join(f"{p:.2f} {r}" for r, p in (c.get("list_fired") or [])[:3]) or "-"
        ga = ", ".join((c.get("gbm_atoms") or [])[:6]) or "-"
        md.append(f"| {Path(d).name if d else '(no video)'} | {c['head']} | {c['category']} | {lr} | {ga} | |")
        summ.append({k: v for k, v in c.items() if k not in ("cands", "rules_fired", "gbm")}
                    | {"clip": Path(d).name if d else ""})
    (out / "index.md").write_text("\n".join(md) + "\n")
    (out / "cases.json").write_text(json.dumps({"counts": counts, "clips": summ}, indent=1, default=str))
    print(f"[gap_viz] {sum(bool(d) for d in done)} of {len(pick)} clips -> {out} ({time.time() - t0:.0f} s); "
          f"counts {counts}", flush=True)


if __name__ == "__main__":
    main()
