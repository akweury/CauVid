"""Why does the ego brake in a SUMO dataset? Every ego AV-Brake onset sorted into one scene category from the
simulator's state (2026-12-03, the user: visualize the L0 brakes that R1 does not cause; on sumo_ped_l0 R1 explains
~43% of the brakes, the learned rules leave 137 / 321 test onsets uncovered).

Categories (the first that holds, `classify`), from the world state 1 s before the onset (`residual_clips.event_context`
plus the checks below): an injected rule the ego executed (R1 pedestrian, R3 lead braking, other), a red / amber
light ahead (within the last 2 s), a slower or braking lead within LEAD_M, a pedestrian on a crossing ahead within
PED_M (SUMO's own yielding, no R1), inside the junction / approaching it (<= NEAR_M to the stop line) by the route's
turn, after the junction, open road.

Outputs (<output_dir>/sync/<time>_brake_causes/): brake_causes.md / .json (counts, per-onset contexts), 1_categories.png
(share of the onsets per category), 2_scenes.png (distance to the stop line vs speed 1 s before, by category, the
non-R1 onsets), 3_examples.png (a montage: per non-R1 category a few onsets at the onset frame, top view + camera)
and cases/<category>/<vid>_<frame>/<k>_<time>s.png (frames around each example onset, `synth/sumo/render`).

    ./run_roadpp_docker.sh --gpu none --brake_causes -- --exp sumo_ped_l0 --machine dgx-jing
"""
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

LEAD_M = 25.0            # m of free gap: a lead that close counts
LEAD_SLOWER = 0.5        # m/s slower than the ego, or
LEAD_BRAKING = -1.0      # m/s^2 acceleration of the lead
PED_M = 25.0             # m ahead of the ego
PED_LATERAL = 8.0        # m to the side of the ego's heading
LOOK_FRAMES = 20         # frames before the onset checked for the light
TIMES = (-2, -1, 0, 1)   # s from the onset of the example frames
ORDER = ("R1 pedestrian (injected)", "R3 lead brakes (injected)", "other injected rule", "red / amber light",
         "slower lead", "pedestrian ahead (no R1)", "in junction, turning", "in junction, straight",
         "approach, turning", "approach, straight", "after junction", "car following", "open road")
NEAR_M = 60.0       # m to the junction for "approach" (2026-12-04: 30 m left SUMO's junction slow-down that begins
                    # 30-60 m before the stop line as "open road"; brake_random v2b: at 60 m no open-road brake remains)


def heading(angle):
    """SUMO angle (deg, clockwise from north) -> unit vector (x east, y north)."""
    a = math.radians(angle)
    return math.sin(a), math.cos(a)


def red_ahead(world, w_on, look=LOOK_FRAMES):
    """The ego's next signal red or amber at some frame of the last `look` frames before the onset."""
    for i in range(max(0, w_on - look), w_on + 1):
        tl = world[i].get("tl")
        if tl and tl.get("state", "")[:1] in ("r", "R", "y", "Y"):
            return True
    return False


def slower_lead(frame):
    """A vehicle ahead on the ego's lane within LEAD_M free gap that is slower or braking."""
    e = frame["veh"].get("ego")
    if e is None:
        return False
    for vid, v in frame["veh"].items():
        if vid == "ego" or v["lane"] != e["lane"] or v["lane_pos"] <= e["lane_pos"]:
            continue
        gap = v["lane_pos"] - v["length"] - e["lane_pos"]
        if gap <= LEAD_M and (v["speed"] < e["speed"] - LEAD_SLOWER or v.get("acc", 0.0) < LEAD_BRAKING):
            return True
    return False


def ped_ahead(frame):
    """A pedestrian on a crossing / walking area (internal edge ":...") ahead of the ego within PED_M, at most
    PED_LATERAL to the side."""
    e = frame["veh"].get("ego")
    if e is None:
        return False
    hx, hy = heading(e["angle"])
    for p in frame["ped"].values():
        if not p.get("road", "").startswith(":"):
            continue
        dx, dy = p["x"] - e["x"], p["y"] - e["y"]
        along, side = dx * hx + dy * hy, abs(-dx * hy + dy * hx)
        if 0 < along <= PED_M and side <= PED_LATERAL:
            return True
    return False


def classify(ctx, red, lead, ped, near_m=NEAR_M, follow=False):
    """The first category of ORDER that holds for an onset's context (`residual_clips.event_context`) and the
    light / lead / pedestrian checks; follow: a lead decelerating / closing in the 2 s before
    (`brake_random.car_following`) turns "open road" into "car following"."""
    rules = set(ctx.get("rules_fired") or [])
    if "R1" in rules:
        return ORDER[0]
    if "R3" in rules:
        return ORDER[1]
    if rules:
        return ORDER[2]
    if red:
        return ORDER[3]
    if lead:
        return ORDER[4]
    if ped:
        return ORDER[5]
    turning = ctx.get("turn") in ("left", "right")
    if ctx.get("inside"):
        return ORDER[6] if turning else ORDER[7]
    if not ctx.get("after") and ctx.get("dist_m", 1e9) <= near_m:
        return ORDER[8] if turning else ORDER[9]
    if ctx.get("after"):
        return ORDER[10]
    return ORDER[11] if follow else ORDER[12]


def charts(rows, counts, out):
    """1_categories.png and 2_scenes.png (matplotlib, Agg)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    total = max(sum(counts.values()), 1)
    cats = [c for c in ORDER if counts.get(c)]
    colors = {c: plt.cm.tab20(i % 20) for i, c in enumerate(ORDER)}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(cats) + 1.2))
    y = list(range(len(cats)))[::-1]
    vals = [counts[c] for c in cats]
    ax.barh(y, vals, color=["#c0392b" if c == ORDER[0] else "#7f8c8d" for c in cats])
    for yi, v in zip(y, vals):
        ax.text(v + total * 0.005, yi, f"{v} ({v / total:.0%})", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=9)
    ax.set_xlabel("ego AV-Brake onsets")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title(f"Why the ego brakes ({total} onsets): R1 red, the rest grey", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "1_categories.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for c in cats:
        if c == ORDER[0]:
            continue
        pts = [(r["ctx"]["dist_m"] if not r["ctx"]["after"] else -5.0, r["ctx"]["speed_1s_before"])
               for r in rows if r["category"] == c]
        if pts:
            ax.scatter(*zip(*pts), s=10, alpha=0.6, color=colors[c], label=f"{c} ({len(pts)})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("m to the stop line 1 s before (0: in the junction, -5: after it)")
    ax.set_ylabel("ego speed 1 s before (m/s)")
    ax.set_title("Non-R1 brakes: where and how fast", fontsize=10)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "2_scenes.png", dpi=150)
    plt.close(fig)


def montage(examples, out, cols):
    """3_examples.png: per category (rows) the onset-frame image of its examples (columns)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    cats = [c for c in ORDER if examples.get(c)]
    if not cats:
        return
    fig, axes = plt.subplots(len(cats), cols, figsize=(5.5 * cols, 2.6 * len(cats)), squeeze=False)
    for i, c in enumerate(cats):
        for j in range(cols):
            ax = axes[i][j]
            ax.axis("off")
            if j < len(examples[c]) and examples[c][j].exists():
                ax.imshow(mpimg.imread(examples[c][j]))
            if j == 0:
                ax.set_title(c, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out / "3_examples.png", dpi=110)
    plt.close(fig)


def main():
    from src.exp_roadpp import config, residual_clips, rtpt_utils, utils_pipe
    from src.exp_roadpp.synth.sumo import render as sumo_render
    from src.exp_roadpp.synth.sumo.run import ego_brake_onsets
    from src.exp_roadpp.brake_random import car_following
    parser = utils_pipe.get_parser()
    parser.add_argument("--bc_videos", type=int, default=0, help="the first videos (sorted; 0: all)")
    parser.add_argument("--bc_examples", type=int, default=3, help="rendered example onsets per non-R1 category")
    parser.add_argument("--bc_seed", type=int, default=0)
    parser.add_argument("--bc_near_m", type=float, default=NEAR_M, help="m to the junction for 'approach'")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    dataset = Path(args.dataset_path)
    maps = json.loads((dataset / "meta" / "maps.json").read_text())
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    vids = sorted(p.name[:-len("_gt.json")] for p in (dataset / "gt").glob("*_gt.json"))
    vids = vids[:args.bc_videos or None]
    print(f"[Brake causes] {dataset}: {len(vids)} videos")
    rows = []
    rtpt = rtpt_utils.start("brake-causes", len(vids))
    for vid in vids:
        rtpt_utils.step(rtpt, "videos")
        _labels, data, world, _firings = sumo_render._video(dataset, vid)
        for onset in ego_brake_onsets(data, labels_json):
            ctx = residual_clips.event_context(dataset, vid, onset, maps)
            if ctx is None:
                continue
            w_on = min(max(onset - 1, 0), len(world) - 1)
            w_before = max(w_on - 10, 0)
            red = red_ahead(world, w_on)
            lead = slower_lead(world[w_before])
            ped = ped_ahead(world[w_before]) or ped_ahead(world[w_on])
            follow = car_following(world, w_on)
            rows.append({"vid": vid, "onset": onset,
                         "category": classify(ctx, red, lead, ped, args.bc_near_m, follow),
                         "red": red, "slower_lead": lead, "ped_ahead": ped, "car_following": follow, "ctx": ctx})
    counts = Counter(r["category"] for r in rows)
    out = config.sync_dir(args, "brake_causes")
    charts(rows, counts, out)

    rng = random.Random(args.bc_seed)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    examples = {}
    for c in ORDER[1:]:
        picks = rng.sample(by_cat[c], min(args.bc_examples, len(by_cat[c])))
        examples[c] = []
        for r in picks:
            case = out / "cases" / c.replace(" ", "_").replace("/", "") / f"{r['vid']}_{r['onset']}"
            annotated = set(sumo_render._video(dataset, r["vid"])[1]["frames"])     # gt frames (fewer than world)
            for k, s in enumerate(TIMES):
                f = r["onset"] + int(s * 10)
                if str(f) in annotated and 1 <= f:
                    x = r["ctx"]
                    title = (f"{c}\nAV-Brake {'onset' if s == 0 else f'{s:+d} s'} | {x['dist_m']} m to stop line, "
                             f"turn {x['turn']}, v {x['speed_1s_before']:.1f} m/s, lead gap {x['leader_gap_m']}")
                    sumo_render.render(dataset, r["vid"], f, case / f"{k}_{s:+d}s.png", title=title)
            examples[c].append(case / f"{TIMES.index(0)}_+0s.png")
    montage(examples, out, args.bc_examples)

    total = max(len(rows), 1)
    non_r1 = [r for r in rows if r["category"] != ORDER[0]]
    md = [f"# Why the ego brakes: {dataset.name} ({len(vids)} videos, {len(rows)} AV-Brake onsets)", "",
          "Category = the first that holds (module doc). Non-R1: the onsets R1 does not explain.", "",
          "| category | onsets | share | share of non-R1 |", "|---|---|---|---|"]
    md += [f"| {c} | {counts[c]} | {counts[c] / total:.3f} | "
           + (f"{counts[c] / max(len(non_r1), 1):.3f}" if c != ORDER[0] else "-") + " |" for c in ORDER if counts.get(c)]
    md += ["", "Charts: 1_categories.png, 2_scenes.png, 3_examples.png; frames: cases/<category>/<vid>_<onset>/."]
    (out / "brake_causes.md").write_text("\n".join(md) + "\n")
    (out / "brake_causes.json").write_text(json.dumps({"counts": counts, "rows": rows}, indent=1, default=str))
    print("\n".join(md))
    print(f"[Brake causes] {out}")


if __name__ == "__main__":
    main()
