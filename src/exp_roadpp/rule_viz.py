"""Failure clips of a finished agent-head rule run (2026-12-16, the user: look at the failures of Car:MovAway /
Car:MovTow). Called by prim_rules --pr_viz_spec (`viz_main`), which computes the cases with the run's own atoms
(`viz_cases`); this module only draws.

One mp4 per case (FN: a missed onset, FP: a false alarm episode of R, TP: a detected onset):
  left    the camera frame, the target agent's box (green: the head's label is on, as annotated; cyan: off), the
          other road users thin (grey: vehicles, magenta: pedestrians / cyclists)
  right   the case, the frame's time to the onset, label / R alarm / masked; the closest rule of R and its missing
          literals; the target's active states (self: atoms without windows), in a fixed order (the GEO order), of a
          ladder only its tightest cut, each with how long it has held (the windows @[a-b) of the rules); green: a
          state family of a rule firing now, yellow: used by some rule of R
  bottom  a timeline of the clip: label, detection window / false episode, masked frames, R alarms, the current frame
Writes <sync>/<time>_rule_viz_<tag>/: <kind>_<video>_<track>_f<frame>.mp4, index.md (the rules of R, every clip with
its key frame's states), cases.json.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

VH, PW, TH = 720, 880, 140          # video height, panel width, timeline height
KIND_COL = {"FN": (60, 60, 230), "FP": (0, 140, 255), "TP": (60, 200, 60), "ON": (230, 160, 40)}       # BGR
KIND_TXT = {"FN": "missed onset (FN)", "FP": "false alarm (FP)", "TP": "detected onset (TP)",
            "ON": "annotated onset"}
WHITE, GREY, YELLOW, GREEN, RED, BLUE = (235, 235, 235), (150, 150, 150), (0, 215, 255), (80, 220, 80), \
    (60, 60, 235), (230, 160, 40)
FONT = 0                            # cv2.FONT_HERSHEY_SIMPLEX


def case_name(c):
    t = c["onset"] if c["onset"] is not None else c["episode"][0]
    return f"{c['kind']}_{c['vid']}_{str(c['uid'])[:8]}_f{t}.mp4"


def family(state):
    """"opening>0.43" -> "opening>"; "hd_same" -> "hd_same"."""
    m = re.match(r"^(.*?(?:>=|<|>))", state)
    return m.group(1) if m else state


def rule_families(texts):
    """Per rule the families of its self: literals."""
    return [{family(s) for s in re.findall(r"self:([^ @&|,()]+)", t)} for t in texts]


def _txt(cv2, img, s, x, y, col=WHITE, sc=0.7, th=2):
    cv2.putText(img, s, (x, y), FONT, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, sc, col, th, cv2.LINE_AA)


def _wrap(s, n):
    out, cur = [], ""
    for w in s.split(" "):
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def _held(a, fps):
    return f"{a / fps:.1f}s" if a < 80 else ">8s"


def draw_video(cv2, img, fr, case):
    H, W = img.shape[:2]
    for o in fr["others"]:
        g, b = o[0], o[1:]
        x1, y1, x2, y2 = (int(v) for v in np.array(b) * [W, H, W, H])
        cv2.rectangle(img, (x1, y1), (x2, y2), GREY if g == "v" else (200, 80, 200), 2)
    if fr["box"] is not None:
        x1, y1, x2, y2 = (int(v) for v in np.array(fr["box"]) * [W, H, W, H])
        col = GREEN if fr["label"] else (255, 255, 0)
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), col, 7)
        if max(x2 - x1, y2 - y1) < 80:
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(x2 - x1, y2 - y1) + 60, YELLOW, 5)
        _txt(cv2, img, "target", x1, max(y1 - 14, 40), col, 1.6, 4)
    elif not case.get("ego"):       # (an ego head: no target box)
        _txt(cv2, img, "target not visible", 30, H - 40, YELLOW, 1.8, 4)
    return img


def draw_panel(cv2, fr, case, head, texts, fams, fps):
    p = np.full((VH, PW, 3), 28, np.uint8)
    k = case["kind"]
    _txt(cv2, p, f"{k}  {head}", 20, 42, KIND_COL[k], 1.1, 3)
    w_ = cv2.getTextSize(f"{k}  {head}", FONT, 1.1, 3)[0][0]
    _txt(cv2, p, KIND_TXT[k], 20 + w_ + 25, 42, KIND_COL[k], 0.75, 2)
    t = fr["t"]
    if case["onset"] is not None:
        _txt(cv2, p, f"frame {t}   {(t - case['onset']) / fps:+.1f} s from the onset", 20, 82, WHITE, 0.8, 2)
    else:
        a, b = case["episode"]
        _txt(cv2, p, f"frame {t}   false episode {(b - a + 1) / fps:.1f} s ({(t - a) / fps:+.1f} s)", 20, 82,
             WHITE, 0.8, 2)
    x = 20
    lab = case.get("label_name", "label")
    for s, c in ((f"{lab} {'ON' if fr['label'] else 'off'}", GREEN if fr["label"] else GREY),
                 ("R alarm " + (" ".join(f"#{i + 1}" for i in fr["fired"]) if fr["alarm"] else "-"),
                  RED if fr["alarm"] else GREY),
                 ("masked" if fr["masked"] else "", GREY)):
        if s:
            _txt(cv2, p, s, x, 122, c, 0.8, 2)
            x += cv2.getTextSize(s, FONT, 0.8, 2)[0][0] + 35
    y = 160
    cl = fr.get("closest")
    if cl:
        kk, have, need, miss = cl
        line = f"closest rule #{kk + 1} ({have}/{need})" + (": missing " + ", ".join(miss) if miss else ": all hold")
        for ln in _wrap(line, 60)[:3]:
            _txt(cv2, p, ln, 20, y, YELLOW if miss else GREEN, 0.62, 2)
            y += 28
    y += 6
    cv2.line(p, (15, y), (PW - 15, y), GREY, 1)
    y += 32
    _txt(cv2, p, case.get("states_title", "target's active states (held for)"), 20, y, WHITE, 0.72, 2)
    y += 38
    fire_f = set().union(*[fams[i] for i in fr["fired"]]) if fr["fired"] else set()
    used = set().union(*fams) if fams else set()
    st = fr["states"]
    rows = (VH - y - 6) // 33
    cols_x = (20,) if case.get("one_col") else (20, PW // 2 + 10)   # one_col: long text lines (gap_viz)
    cap = rows * len(cols_x)
    show = st if len(st) <= cap else st[:cap - 1]
    for i, (n, a) in enumerate(show):
        cx, cy = cols_x[i // rows], y + (i % rows) * 33
        f_ = family(n)
        col = GREEN if f_ in fire_f else YELLOW if f_ in used else WHITE
        _txt(cv2, p, f"{n}  {_held(a, fps)}" if a is not None else n, cx, cy, col, 0.75, 2)
    if len(st) > cap:
        _txt(cv2, p, f"+{len(st) - cap + 1} more", cols_x[-1], y + (rows - 1) * 33, GREY, 0.7, 2)
    return p


def draw_timeline(cv2, case, W, i_now, lead):
    fr = case["frames"]
    n = len(fr)
    th_ = max(TH, 14 + 30 * (3 + len(case.get("alarm_names") or [None])) + 12)
    tl = np.full((th_, W, 3), 18, np.uint8)
    x0, x1 = 150, W - 20
    X = lambda i: int(x0 + (x1 - x0) * i / max(n, 1))
    lab = case.get("label_name", "label")
    rows = [(lab, [f["label"] for f in fr], GREEN),
            ("window" if case["onset"] is not None else "false ep.", None, (0, 165, 255)),
            ("masked", [f["masked"] for f in fr], GREY), ("R alarm", [f["alarm"] for f in fr], RED)]
    if case.get("alarm_names"):      # (2026-12-19, gap_viz) named alarm rows: rules at budget 1, the GBM at budget 1
        rows = rows[:3] + [(nm, [f["alarms"][j] for f in fr], c) for j, (nm, c) in
                           enumerate(zip(case["alarm_names"], (RED, BLUE, YELLOW)))]
    t0 = fr[0]["t"]
    if case["onset"] is not None:
        win = [case["onset"] <= f["t"] < case["onset"] + lead for f in fr]
    else:
        win = [case["episode"][0] <= f["t"] <= case["episode"][1] for f in fr]
    rows[1] = (rows[1][0], win, rows[1][2])
    for r, (name, v, col) in enumerate(rows):
        y = 14 + r * 30
        _txt(cv2, tl, name, 10, y + 18, WHITE, 0.6, 2)
        cv2.rectangle(tl, (x0, y), (x1, y + 20), (45, 45, 45), -1)
        for i, on in enumerate(v):
            if on:
                cv2.rectangle(tl, (X(i), y), (X(i + 1), y + 20), col, -1)
    for s in range(0, n, 10):             # 1 s ticks
        cv2.line(tl, (X(s), th_ - 10), (X(s), th_ - 2), GREY, 1)
    xn = (X(i_now) + X(i_now + 1)) // 2
    cv2.line(tl, (xn, 6), (xn, th_ - 2), WHITE, 3)
    return tl


def render_case(job):
    """job = (case, video mp4, out mp4, playback fps, head, rule texts, data fps, event lead) -> out path or ""
    (no video)."""
    import cv2
    case, video, out, fps_out, head, texts, fps, lead = job
    fams = rule_families(texts)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return ""
    frames = case["frames"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]["t"])
    tmp = tempfile.mkdtemp()
    try:
        size = None
        for i, fr in enumerate(frames):
            ok, img = cap.read()
            if not ok:
                img = np.zeros((1280, 1920, 3), np.uint8)
                _txt(cv2, img, "no frame", 40, 120, RED, 3, 5)
            img = draw_video(cv2, img, fr, case)
            img = cv2.resize(img, (int(img.shape[1] * VH / img.shape[0]) // 2 * 2, VH))
            top = np.concatenate([img, draw_panel(cv2, fr, case, head, texts, fams, fps)], axis=1)
            full = np.concatenate([top, draw_timeline(cv2, case, top.shape[1], i, lead)], axis=0)
            size = full.shape
            cv2.imwrite(os.path.join(tmp, f"v{i:05d}.png"), full)
        cap.release()
        ff = shutil.which("ffmpeg")
        if ff:
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps_out), "-i",
                            os.path.join(tmp, "v%05d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True)
        else:                           # no ffmpeg: OpenCV's mp4v (VLC plays it)
            wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (size[1], size[0]))
            for i in range(len(frames)):
                wr.write(cv2.imread(os.path.join(tmp, f"v{i:05d}.png")))
            wr.release()
        key = key_frame(case)
        cv2.imwrite(out[:-4] + ".png", cv2.imread(os.path.join(tmp, f"v{key:05d}.png")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def key_frame(case):
    """Index of the clip's key frame: 1 s into the detection window (FN / TP), the episode's first frame (FP)."""
    t = case["onset"] + 10 if case["onset"] is not None else case["episode"][0]
    return min(range(len(case["frames"])), key=lambda i: abs(case["frames"][i]["t"] - t))


def write_index(out, args, spec_path, texts, cases, pick, done, counts):
    md = [f"# Failure clips of R: {args.pr_head} ({args.pr_tag})", "",
          f"Spec: `{spec_path}`. Test cases: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          + f"; rendered {sum(bool(d) for d in done)} of {len(pick)} (random, seed {args.pr_viz_seed}); playback "
          f"{args.pr_viz_fps} fps (data 10 fps).", "",
          "Left: the video, the target's box (green: label on as annotated, cyan: off). Right: the target's active "
          "states (tightest cut of each ladder, how long each has held; green: a family of a rule firing now, yellow: "
          "used by R). Bottom: label / detection window (FN, TP: the first 2 s after the annotated onset) or the "
          "false episode / masked frames / R alarms.", "", "## Rules of R", ""]
    md += [f"{i + 1}. `{t}`" for i, t in enumerate(texts)]
    md += ["", "## Clips", "", "| clip | kind | video | track | frame | fired / closest rule at the key frame | "
           "target's states at the key frame |", "|---|---|---|---|---|---|---|"]
    summ = []
    for c, d in zip(pick, done):
        fr = c["frames"][key_frame(c)]
        cl = fr.get("closest")
        why = (f"fired {', '.join(f'#{i + 1}' for i in fr['fired'])}" if fr["fired"] else
               f"closest #{cl[0] + 1} {cl[1]}/{cl[2]}, missing {', '.join(cl[3])}" if cl else "-")
        st = ", ".join(f"{n} ({a / 10:.1f}s)" for n, a in fr["states"])
        t = c["onset"] if c["onset"] is not None else c["episode"][0]
        md.append(f"| {Path(d).name if d else '(no video)'} | {c['kind']} | {c['vid']} | {str(c['uid'])[:8]} | {t} | "
                  f"{why} | {st} |")
        summ.append({**{k: v for k, v in c.items() if k != "frames"}, "clip": Path(d).name if d else "",
                     "key_frame": fr})
    (out / "index.md").write_text("\n".join(md) + "\n")
    (out / "cases.json").write_text(json.dumps({"counts": counts, "rules": texts, "clips": summ}, indent=1))
