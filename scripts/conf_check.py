#!/usr/bin/env python3
"""Is the confounding benchmark's distractor really there? (2026-12-09: at rho 1 the rules found the true rule and the
pedestrian rules covered only 9 of 131 test brakes.) Standard library only, runs on the host:

    python3 scripts/conf_check.py /storage-01/ml-jsha/CauVid_Data/synthetic/sumo_conf100 [max videos]
    python3 scripts/conf_check.py .../sumo_confp_100 400 pedd pedc     (B1: distractor id, cause id; 2026-12-10)
    python3 scripts/conf_check.py .../sumo_confv_100 400 vehd vehc Brake   (V1: + the distractor's cue label; 2026-12-11)
    python3 scripts/conf_check.py .../sumo_confg_60 400 vehd vehc Brake    (V1g: + per (lead brakes, close) cells)
    python3 scripts/conf_check.py .../sumo_conftl_t 400 vehd __tl__ Brake  (V2: + per (role, C, D) light / cue timing)

Per (role, cause, distractor): videos; the pedestrian in the simulation (world frames with "ped"); its box in the
labels (frames with a box of tube <vid>-ped); AV-Brake onsets and the share with the pedestrian's box in the 2 s
before them (the window the rules see); where it is when not seen (distance to the ego, ahead / behind).
"""
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def main():
    ds = Path(sys.argv[1])
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    did = sys.argv[3] if len(sys.argv) > 3 else "ped"          # the distractor's SUMO id (tube <vid>-<id>)
    cid = sys.argv[4] if len(sys.argv) > 4 else None           # B1: the cause's id (a crossing pedestrian)
    labels = json.loads((ds / "gt" / "label.json").read_text())
    brake = labels["av_action_labels"].index("AV-Brake")
    acts = labels.get("action_labels") or []
    cue_ = sys.argv[5] if len(sys.argv) > 5 else "Wait2X"     # the distractor's cue label (V1: Brake)
    wait = acts.index(cue_) if cue_ in acts else None     # B1b: the distractor waiting at the crossing
    st = defaultdict(lambda: defaultdict(float))
    acts_hist = defaultdict(lambda: defaultdict(int))      # distractor action labels in [o-2s, o-0.5s] per key
    offs = defaultdict(list)                               # first distractor Wait2X - onset (s), cause+distractor
    g_st = defaultdict(lambda: defaultdict(float))         # V1g: per (role, lead brakes, close)
    t_st = defaultdict(lambda: defaultdict(float))         # V2: per (role, C, D)
    t_off = defaultdict(list)                              # V2: first oncoming Brake onset after the switch - ego onset
    red_ = acts.index("Red") if "Red" in acts else None
    n = 0
    for f in sorted((ds / "meta" / "results").glob("sumo_*.json")):
        r = json.loads(f.read_text())
        c = r.get("confound")
        if r.get("status") != "ok" or not c or not (ds / "gt" / f"{r['vid']}_gt.json").exists():
            continue
        n += 1
        if n > cap:
            break
        key = (c["role"], c["cause"], c["distractor"])
        s = st[key]
        s["videos"] += 1
        frames = json.loads((ds / "gt" / f"{r['vid']}_gt.json").read_text())["data"]["frames"]
        T = len(frames)
        box = [any(a.get("tube_uid", "").endswith(f"-{did}") for a in frames[str(k + 1)]["annos"].values())
               for k in range(T)]
        cbox = [cid is not None and any(a.get("tube_uid", "").endswith(f"-{cid}")
                                        for a in frames[str(k + 1)]["annos"].values()) for k in range(T)]
        dacts = [sorted({acts[i] for a in frames[str(k + 1)]["annos"].values()
                         if a.get("tube_uid", "").endswith(f"-{did}") for i in (a.get("action_ids") or [])
                         if i < len(acts)}) for k in range(T)]
        if r.get("confound", {}).get("cause") and c["distractor"]:      # (2026-12-10) what the distractor does
            for k in range(T):
                if wait is not None and wait in [acts.index(x) for x in dacts[k]]:
                    first_wait = k
                    break
            else:
                first_wait = None
        dwait = [wait is not None and any(a.get("tube_uid", "").endswith(f"-{did}") and wait in (a.get("action_ids") or [])
                                          for a in frames[str(k + 1)]["annos"].values()) for k in range(T)]
        av = [brake in frames[str(k + 1)].get("av_action_ids", []) for k in range(T)]
        onsets = [k for k in range(T) if av[k] and (k == 0 or not av[k - 1])]
        with gzip.open(ds / "meta" / "world" / f"{r['vid']}.json.gz", "rt") as fh:
            world = json.load(fh)
        wf = world[:T]                      # the clip's frames (+ a margin after it), as the labels
        in_sim = [(did in (fr.get("ped") or {}) or did in (fr.get("veh") or {})) for fr in wf]
        v1_ = c.get("v1") if c.get("kind") in ("vehveh", "vehvehg", "tlveh") else None    # did the script trigger?
        if c.get("kind") in ("vehveh", "vehvehg", "tlveh"):
            s["v1_triggered"] += v1_ is not None
        # (2026-12-11, the B1 lesson) cue onsets (the distractor's cue label starts) without an ego brake onset in
        # the next 3 s: they refute the shortcut observationally (must be ~0 in train for a confounded environment)
        for k in range(T):
            if dwait[k] and (k == 0 or not dwait[k - 1]):
                s["cue_onsets"] += 1
                s["cue_no_brake"] += not any(av[j] and (j == 0 or not av[j - 1]) for j in range(k, min(T, k + 31)))
        if c.get("kind") == "vehvehg":
            gk = (c["role"], c.get("lead_brakes"), c.get("close"))
            g = g_st[gk]
            g["videos"] += 1
            g["braked"] += any(o >= 20 for o in onsets)
            g["early"] += any(o < 20 for o in onsets)
            if v1_ is not None:
                g["trig"] += 1
                g["gap"] += v1_.get("gap") or 0.0
                g["gap_close"] += bool(v1_.get("close"))
        if c.get("kind") == "tlveh":       # V2 (2026-12-11): the lights' switch, the ego's brake, the oncoming cue
            g = t_st[key]
            g["videos"] += 1
            g["braked"] += any(o >= 20 for o in onsets)
            g["early"] += any(o < 20 for o in onsets)
            red = [red_ is not None and any(a.get("tube_uid", "").endswith("-__tl__") and red_ in (a.get("action_ids") or [])
                                            for a in frames[str(k + 1)]["annos"].values()) for k in range(T)]
            ev = [o for o in onsets if o >= 20]
            g["onsets"] += len(ev)
            g["red_before"] += sum(any(red[max(0, o - 20):o + 1]) for o in ev)
            g["cue_win"] += sum(any(dwait[max(0, o - 20):max(0, o - 5)]) for o in ev)
            cue_on = [k for k in range(T) if dwait[k] and (k == 0 or not dwait[k - 1])]
            for o in ev:
                if cue_on:
                    t_off[key].append(round((min(cue_on, key=lambda k: abs(k - o)) - o) / 10.0, 1))
            if v1_ is not None:
                g["trig"] += 1
                g["to_end"] += v1_.get("to_end") or 0.0
                if v1_.get("vehd_to_end") is not None:
                    g["vehd_n"] += 1
                    g["vehd_to_end"] += v1_["vehd_to_end"]
                    g["vehd_ahead"] += v1_["vehd_to_end"] < (v1_.get("to_end") or 0.0)
                elif v1_.get("vehd"):
                    g["vehd_off_edge"] += 1
        s["frames"] += T
        s["ped_in_sim"] += sum(in_sim)
        s["ped_box"] += sum(box)
        s["videos_ped_in_sim"] += any(in_sim)
        s["videos_ped_box"] += any(box)
        for o in onsets:
            if o < 20:
                s["onsets_early"] += 1          # (2026-12-11) in the clip's first 2 s: not evaluated (no history)
                continue
            s["onsets"] += 1
            seen = any(box[max(0, o - 20):max(0, o - 5)])
            s["onsets_ped_seen"] += seen
            s["onsets_cause_seen"] += any(cbox[max(0, o - 20):max(0, o - 5)])
            s["onsets_dist_wait"] += any(dwait[max(0, o - 20):max(0, o - 5)])
            for k in range(max(0, o - 20), max(0, o - 5)):
                for x in (dacts[k] or ["(no box)"]):
                    acts_hist[key][x] += 1
            if c["distractor"] and r.get("confound", {}).get("cause"):
                offs[key].append(None if first_wait is None else (first_wait - o) / 10.0)
            if c["distractor"] and not seen and o < len(wf):
                fr = wf[o]
                p = (fr.get("ped") or {}).get(did) or (fr.get("veh") or {}).get(did)
                e = (fr.get("veh") or {}).get("ego")
                if p and e:
                    dx, dy = p["x"] - e["x"], p["y"] - e["y"]
                    ang = math.radians(e.get("angle", 0.0))
                    fwd = dx * math.sin(ang) + dy * math.cos(ang)       # SUMO angle: 0 = north, clockwise
                    s["unseen_dist"] += math.hypot(dx, dy)
                    s["unseen_ahead"] += fwd > 0
                    s["unseen_n"] += 1
                else:
                    s["unseen_no_ped_in_sim"] += 1
    print(f"{ds.name}: {n - (n > cap)} videos checked")
    print("role  cause distr | videos  ped in sim (videos)  ped box (videos) | frames: in sim / box | brakes  ped box "
          "in [o-2s, o-0.5s] | unseen: mean dist, ahead share, not in sim" + (" | cause box before brakes" if cid else "") + (f" | distractor {cue_} in [o-2s, o-0.5s]" if wait is not None else ""))
    for key in sorted(st):
        s = st[key]
        v = max(s["videos"], 1)
        un = max(s["unseen_n"], 1)
        print(f"{key[0]:5s} {str(key[1]):5s} {str(key[2]):5s} | {int(s['videos']):5d}  {s['videos_ped_in_sim'] / v:.2f}"
              f"                {s['videos_ped_box'] / v:.2f}            | {s['ped_in_sim'] / max(s['frames'], 1):.2f} / "
              f"{s['ped_box'] / max(s['frames'], 1):.2f}          | {int(s['onsets']):5d}  "
              f"{s['onsets_ped_seen'] / max(s['onsets'], 1):.2f}                  | "
              f"{s['unseen_dist'] / un:5.1f} m, {s['unseen_ahead'] / un:.2f}, {int(s['unseen_no_ped_in_sim'])}"
              + (f" | {s['onsets_cause_seen'] / max(s['onsets'], 1):.2f}" if cid else "")
              + (f" | {s['onsets_dist_wait'] / max(s['onsets'], 1):.2f}" if wait is not None else "")
              + (f" | V1 script triggered {s['v1_triggered'] / v:.2f}" if "v1_triggered" in s else "")
              + f" | brakes in the first 2 s (skipped) {int(s['onsets_early'])}"
              + (f" | {cue_} onsets w/o a brake in 3 s {int(s['cue_no_brake'])} / {int(s['cue_onsets'])}"
                 if wait is not None else ""))
    if g_st:
        print("\nV1g per (role, lead brakes, close): videos | with an ego brake (evaluated) | brake in the first 2 s | "
              "script triggered | mean gap at the trigger (m) | gap <= r3_max_gap at the trigger")
        for gk in sorted(g_st, key=str):
            g = g_st[gk]
            v = max(g["videos"], 1)
            tr = max(g["trig"], 1)
            print(f"  {gk}: {int(g['videos'])} | {g['braked'] / v:.2f} | {g['early'] / v:.2f} | {g['trig'] / v:.2f} | "
                  f"{g['gap'] / tr:.1f} | {g['gap_close'] / tr:.2f}")
    if t_st:
        print("\nV2 per (role, C = ego red, D = oncoming red): videos | script triggered | with an ego brake (evaluated) | "
              "brake in the first 2 s | evaluated brakes | TL Red in [o-2s, o] | oncoming Brake in [o-2s, o-0.5s] | "
              "ego / oncoming m to the stop line at the switch (oncoming closer share; oncoming not on its approach)")
        for gk in sorted(t_st, key=str):
            g = t_st[gk]
            v, tr, on = max(g["videos"], 1), max(g["trig"], 1), max(g["onsets"], 1)
            print(f"  {gk}: {int(g['videos'])} | {g['trig'] / v:.2f} | {g['braked'] / v:.2f} | {g['early'] / v:.2f} | "
                  f"{int(g['onsets'])} | {g['red_before'] / on:.2f} | {g['cue_win'] / on:.2f} | "
                  f"{g['to_end'] / tr:.1f} / {g['vehd_to_end'] / max(g['vehd_n'], 1):.1f} "
                  f"({g['vehd_ahead'] / max(g['vehd_n'], 1):.2f}; {int(g['vehd_off_edge'])})")
        print("nearest oncoming Brake onset - ego brake onset (s), per (role, C, D):")
        for gk in sorted(t_off, key=str):
            xs = sorted(t_off[gk])
            print(f"  {gk}: {len(xs)} brakes; median {xs[len(xs) // 2]}, 10% {xs[len(xs) // 10]}, "
                  f"90% {xs[9 * len(xs) // 10]}")
    _report_extra(acts_hist, offs, cue_)


def _report_extra(acts_hist, offs, cue_="Wait2X"):
    print("\ndistractor action labels in [o-2s, o-0.5s] (frames), per (role, cause, distractor):")
    for key in sorted(acts_hist):
        h = acts_hist[key]
        tot = max(sum(h.values()), 1)
        print(f"  {key}: " + ", ".join(f"{k} {v / tot:.2f}" for k, v in sorted(h.items(), key=lambda x: -x[1])))
    print(f"first distractor {cue_} relative to each brake onset (s; None = never in the clip), cause + distractor:")
    for key in sorted(offs):
        xs = [x for x in offs[key] if x is not None]
        xs.sort()
        med = xs[len(xs) // 2] if xs else None
        print(f"  {key}: {len(offs[key])} brakes, {len(offs[key]) - len(xs)} without any {cue_}; median "
              f"{med if med is None else round(med, 1)}, range {xs[0] if xs else None} .. {xs[-1] if xs else None}")


if __name__ == "__main__":
    main()
