"""Generates a SUMO synthetic dataset in the roadpp layout: one simulation per video (its own traffic,
drivers, signal offset and ego route), 20 s of the ego as the video, cut by a clip mode chosen per video
(`simulate.CLIP_MODES`: from the departure, up to the junction, or anywhere in between).

Videos are sampled in rounds of --batch until every event of --targets has enough instances (rule tests
of `check_rules`, e.g. R1 = a pedestrian starts crossing while the ego moves, or head onsets such as
av:AV-TurLft), at most --num. Each round weights the clip modes by how many of the still missing
instances they yield per video (`clip_weights`), every mode keeping at least MIN_SHARE: N3 (a light
turning red while the ego drives) comes from depart clips, N4 (green while the ego waits) from junction
clips, and the random clips keep the clip ends from being tied to events.

    <data root>/synthetic/<name>/
        gt/label.json                   the roadpp label.json (same vocabulary)
        gt/{vid}_gt.json                ROAD++ ground truth (`labels.build_video`)
        meta/gt_rules.json              injected rules (exact) and SUMO's own rules (approximate)
        meta/firings/{vid}.json         every rule trigger of the clip: time, frames, fired, executed, visible
        meta/world/{vid}.json.gz        world state per frame (oracle, debugging)
        meta/generation.json            settings, counts per video, summary (rewritten after every round)
        meta/results/{vid}.json         the video's result (clip mode, events, onsets): a resumed run counts it
        meta/rule_check.json            the rules' lift in the labels (`check_rules`)
        meta/maps.json                  multi-map datasets: {"maps": {map id: spec}, "videos": {vid: map id}}
        meta/map_split.json             multi-map datasets: the videos split by map (unseen test maps),
                                        for step_dataset "split_from": "meta/map_split.json"
        sumo/                           network(s) and route files (reproducible inputs)

--maps 0: the one junction of sumo_junction_v0..v3; --maps K: K random junctions (`scenario.random_spec`),
video i on map i % K.

Long videos (--layout grid, generator GRID_VERSION): K random grids of 4-5 x 4-5 junctions
(`scenario.random_grid_spec`); the ego drives a random walk through it, the clip is --clip_s (default
122 s) from its departure; the order rule R4 (right turn -> left turn at the next junction) is added by
the routes. The split is by video (meta/video_split.json, "split_from" of the exp). --cut_from <long
dataset> then cuts every long video into --cut_s clips (default 20 s) that overlap by --cut_overlap_s
(default 3 s = step07's min_context, so the evaluated frames of the cuts tile those of the long video
exactly), labelled from the same world states, each in its long video's split: the paired short dataset.

    ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_long_v3 --layout grid --maps 40 --workers 16
    ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_long_v3_20s --cut_from sumo_long_v3 --workers 16

Shift benchmark (--shift, generator SHIFT_VERSION; `rules.R3_SHIFT`): R3 with a spurious cue (the lead's IncatLft)
whose effect differs between the environments A and B and flips in "flip"; every video draws its environment
(`shift_env`, independent of its map); meta/envs.json, meta/shift_split_iid.json (train / val / test from A and B)
and meta/shift_split_flip.json (the same train / val, test = the flip videos) for the exps sumo_shift_v3 and
sumo_shift_v3_flip:

    ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_shift_v3 --shift --maps 40 --num 8000 --workers 16

Server: ./run_roadpp_docker.sh --gpu none --sumo_gen -- --name sumo_maps_v7 --maps 40 --workers 16
Then the pipeline, if the rule check at the end says ok: ./run_roadpp_docker.sh --gpu N -- --exp sumo_maps_v7
(stratified split over all maps) and --exp sumo_maps_v7_unseen (test on unseen maps)."""
import argparse
import gzip
import json
import math
import random
import shutil
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from src.exp_roadpp.synth.sumo import check_rules, labels, rules, scenario, simulate, traffic

MIN_FRAMES = 100            # shorter ego clips (e.g. the ego never departed) are dropped
GRID_VERSION = "sumo_grid_v3"   # long videos on grids (--layout grid); its cuts: GRID_VERSION + "/cut<s>s"
                                # grid v1: R1-R4; v2: + R5 (a pedestrian seen, then occluded -> the ego brakes near it);
                                # v3: R5' (brakes near a pedestrian seen at the junction ahead, in view or not)
MEMORY_S = 3.0              # s: the rule net's memory without slot ranges; R5' instances hidden longer need more
CUT_OVERLAP_S = 3.0         # s, as step07's min_context (3 slots of 1 s): the evaluated frames tile exactly
VERSION = "sumo_v8"             # v2: R1 on the driver's camera view; v3: p = 1, no refractory;
                                # v4: E1 rule set (R1 crossing pedestrian, R2, R3 lead brake; random depart lane)
                                # v5: multi-map (--maps), rules as v4
                                # v6: the ego's signal head past the far side of the junction (in view while waiting)
                                # v7: the clip ends 1.5-5 s after the ego enters the junction (`simulate.clip_window`),
                                #     so it holds the wait at a red light and the change to green
                                # v8: clip modes mixed per video (depart, junction, random); videos are sampled
                                #     until every target event has enough instances (--targets)
SHIFT_VERSION = "sumo_shift_v3"     # --shift: sumo_v8 + R3 with a spurious cue by environment (`rules.R3_SHIFT`);
                                    # v2: ego headway, no dawdling, no natural indicators, milder lead brakes
                                    # v3: recorded signals = the engine's; A (1.0, 0.4), B (0.7, 0.7), flip (0.4, 1.0)
SHIFT_SHARES = {"flip": 0.1, "A": 0.45, "B": 0.45}  # environments of the videos (flip: only the flip test)
SHIFT_FRACTIONS = (0.7, 0.15, 0.15)  # train / val / test of the A and B videos, per environment (val >= flip test)
DEFAULT_SHIFT_TARGETS = "R3:A=1500,R3:B=1500,R3:flip=400"


def shift_env(seed, i):
    """The environment of video i (shift benchmark): drawn per video, so it does not follow the map (i % maps)."""
    r, acc = random.Random(seed * 104_729 + i * 31 + 7).random(), 0.0
    for env, share in SHIFT_SHARES.items():
        acc += share
        if r < acc:
            return env
    return env


def conf_role(seed, i):
    """The confounding benchmark's role of video i (traffic.CONF_ROLES): train (P(D | C) = rho) / ind / flip."""
    r, acc = random.Random(seed * 15_485_863 + i * 37 + 11).random(), 0.0
    for role, share in traffic.CONF_ROLES.items():
        acc += share
        if r < acc:
            return role
    return role


def _conf_params(result):
    """The route parameters a re-simulation needs to rebuild the source video (its confounding role)."""
    c = (result or {}).get("confound")
    return {"confound_role": c["role"]} if c else None


def _write_conf_splits(out, seed):
    """Controlled confounding: meta/conf_split_ind.json and meta/conf_split_flip.json with the same train / val (the
    train-role videos, 85 / 15) and the test = the ind videos (C and D independent) / the flip videos (P(D | C) and
    P(D | not C) swapped); the exps sumo_conf<rho> / sumo_conf<rho>_flip read them ("split_from")."""
    roles, cd = {}, Counter()
    for f in sorted((out / "meta" / "results").glob("sumo_*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "ok" and r.get("confound") and (out / "gt" / f"{r['vid']}_gt.json").exists():
            roles[r["vid"]] = r["confound"]["role"]
            cd[(r["confound"]["role"], r["confound"]["cause"], r["confound"]["distractor"])] += 1
    tr = sorted(v for v, ro in roles.items() if ro == "train")
    random.Random(seed * 3_571).shuffle(tr)
    n_val = round(len(tr) * 0.15)
    val, train = sorted(tr[:n_val]), sorted(tr[n_val:])
    for name in ("ind", "flip"):
        test = sorted(v for v, ro in roles.items() if ro == name)
        (out / "meta" / f"conf_split_{name}.json").write_text(json.dumps(
            {"splits": {"train": train, "val": val, "test": test}}, indent=1))
    print(f"[SUMO] confound split: train {len(train)}, val {len(val)}, test ind "
          f"{sum(ro == 'ind' for ro in roles.values())}, flip {sum(ro == 'flip' for ro in roles.values())}; "
          "(role, cause, distractor): " + ", ".join(f"{k} {v}" for k, v in sorted(cd.items())))


def _clip_firings(log, frames, num_frames, visible):
    """The triggers of the rule log inside the clip, with their frames (1-based) and visibility."""
    t0 = frames[0]["t"]
    out = []
    for e in log:
        k_body = int(round((e["t_body"] - t0) / simulate.DT))
        k_fire = int(round((e["t_fire"] - t0) / simulate.DT)) if e.get("t_fire") is not None else None
        if not (0 <= k_body < num_frames or (k_fire is not None and 0 <= k_fire < num_frames)):
            continue
        agent, body = e["agent"], e["body_agent"]
        out.append({**e, "frame_body": k_body + 1, "frame_fire": None if k_fire is None else k_fire + 1,
                    "agent_is_ego": agent == "ego",
                    "body_visible": k_body in visible.get(body, ()),
                    "agent_visible": agent == "ego" or (k_fire is not None and k_fire in visible.get(agent, ()))})
    return out


def _onsets(video, labels_json):
    """Onsets per head "<class>:<label>" of a generated video, as step_dataset counts them."""
    from src.exp_roadpp.step_dataset import head_onsets
    from src.exp_roadpp.step_dataset_language import Language
    from src.exp_roadpp import utils_data
    data = video["data"]
    lang = Language("cpu")
    atoms = lang.video2atoms("av", data["av_action_tubes"], data["frames"])
    atoms += lang.video2atoms("agents", data["agent_tubes"], data["frames"])
    return head_onsets([utils_data.add_labels_to_atom(a, labels_json) for a in atoms])


def generate_one(job):
    i, out, net_file, spec, map_id, labels_json, seed, clip_mode, clip_frames, env = job[:10]
    role = job[10] if len(job) > 10 else None
    vid = f"sumo_{i:05d}"
    gt_file = out / "gt" / f"{vid}_gt.json"
    result_file = out / "meta" / "results" / f"{vid}.json"
    if gt_file.exists():
        if result_file.exists():                            # resumed: the video's earlier result
            return {**json.loads(result_file.read_text()), "resumed": True}
        return {"vid": vid, "status": "exists"}
    rng = random.Random(seed)
    route_file = out / "sumo" / f"{vid}.rou.xml"
    try:
        info = traffic.write_routes(route_file, rng, spec=traffic.with_edge_lengths(spec, net_file), clip_s=clip_frames * simulate.DT,
                                    params={"confound_role": role} if role else None)
    except RuntimeError as e:                               # grids: no ego route inside the grid
        return {"vid": vid, "status": "no_route", "error": str(e)}
    extra = ("R5",) if scenario.is_grid(spec) else ()
    sim = simulate.simulate(net_file, route_file, seed, rng, info["ego_depart"], clip_mode, clip_frames, extra,
                            env=env)
    frames = sim["frames"]
    num_frames = min(clip_frames, len(frames))
    long_clip = clip_frames > simulate.CLIP_FRAMES
    if num_frames < (clip_frames if long_clip else MIN_FRAMES):    # long clips: the full length or dropped
        return {"vid": vid, "status": "short", "frames": num_frames, "clip": sim["clip"], "env": env}
    meta = {"seed": seed, "map": map_id, "ego_route": info["ego_route"], "ego_turns": info.get("ego_turns"),
            "clip": sim["clip"]}
    if env is not None:
        meta.update(env=env, lead_brakes=sim["lead_brakes"])
    if info.get("confound"):
        meta["confound"] = info["confound"]
        if sim.get("v1") is not None or info["confound"].get("kind") in traffic.SCRIPT_KINDS:
            meta["confound"]["v1"] = sim.get("v1")      # V1: when the lead car / truck braked; V2: the lights' switch
    return _write_video(out, vid, frames, num_frames, sim["firings"], labels_json, meta)


def _write_video(out, vid, frames, num_frames, log, labels_json, extra):
    """Labels one clip (frames: its world states and the margin), writes gt, firings, world and the result."""
    gt_file = out / "gt" / f"{vid}_gt.json"
    result_file = out / "meta" / "results" / f"{vid}.json"
    video, visible = labels.build_video(vid, frames, labels_json, num_frames)
    firings = _clip_firings(log, frames, num_frames, visible)
    (out / "meta" / "firings" / f"{vid}.json").write_text(json.dumps(firings))
    with gzip.open(out / "meta" / "world" / f"{vid}.json.gz", "wt") as f:
        json.dump(frames, f)
    agents_per_frame = sum(len(fr["annos"]) for fr in video["data"]["frames"].values()) / num_frames
    events = check_rules.video_events(video["data"], labels_json)
    # injected instances the labels hold (executed, body and agent in view), for --targets: "R5:executed",
    # and "R5:hidden3s", those whose pedestrian was out of view for >= MEMORY_S at the brake (memory needed)
    r5 = [f for f in firings if f["rule"] == "R5" and f.get("executed") and f["body_visible"] and f["agent_visible"]]
    events["R5:executed"] = len(r5)
    events["R5:hidden3s"] = sum(1 for f in r5 if f.get("hidden_s", 0.0) >= MEMORY_S)
    if extra.get("env"):                        # shift: R3 instances per environment, for --targets "R3:flip"
        events[f"R3:{extra['env']}"] = events["R3"]
    result = {"vid": vid, "status": "ok", **extra, "frames": num_frames, "agents_per_frame": round(agents_per_frame, 2),
              "events": events,
              "onsets": dict(_onsets(video, labels_json)),
              "firings": Counter(f"{f['rule']}:{'executed' if f.get('executed') else 'fired' if f['fired'] else 'not_fired'}"
                                 + (":visible" if f["body_visible"] and f["agent_visible"] else "") for f in firings)}
    result_file.write_text(json.dumps(result))
    tmp = gt_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(video))
    tmp.rename(gt_file)                         # last: a video exists only when complete
    return result


def summary(results):
    ok = [r for r in results if r["status"] == "ok"]
    onsets, firings = Counter(), Counter()
    for r in ok:
        onsets.update(r["onsets"])
        firings.update(r["firings"])
    return {"videos": len(ok), "dropped": Counter(r["status"] for r in results if r["status"] != "ok"),
            "mean_frames": round(sum(r["frames"] for r in ok) / max(1, len(ok)), 1),
            "mean_agents_per_frame": round(sum(r["agents_per_frame"] for r in ok) / max(1, len(ok)), 2),
            "clip": {"modes": Counter(r.get("clip", {}).get("mode") for r in ok),
                     "entered_junction": sum(r.get("clip", {}).get("enter_s") is not None for r in ok),
                     "mean_start_s": round(sum(r.get("clip", {}).get("start_s", 0) for r in ok) / max(1, len(ok)), 1)},
            "events": dict(event_counts(ok)), "events_by_mode": _events_by_mode(ok),
            "onsets": dict(onsets.most_common()), "firings": dict(sorted(firings.items()))}


# --- sampling until every target event has enough instances (--targets) ---
DEFAULT_TARGETS = "R1=400,R2=400,R3=400,N1=200,N3=150,N4=200"
BATCH = 64                  # videos per sampling round (then the counts and the clip mode weights are updated)
MIN_SHARE = 0.15            # every clip mode keeps this share of a round (no clip type disappears)
MIN_RATE_VIDEOS = 10        # videos of a mode before its event rates steer the weights


def parse_targets(text):
    """"R1=400,av:AV-TurLft=300" -> {event: count}; events are rule tests (`check_rules.TESTS`) or heads
    "<class>:<label>" (onsets as step_dataset counts them)."""
    out = {}
    for item in filter(None, (x.strip() for x in (text or "").split(","))):
        name, _, n = item.rpartition("=")
        if not name or not n.isdigit():
            raise ValueError(f"--targets item {item!r}: expected <event>=<count>")
        out[name] = int(n)
    return out


def _count(r, event):
    return (r.get("events") or {}).get(event, 0) or (r.get("onsets") or {}).get(event, 0)


def event_counts(ok, events=None):
    """Counter {event: instances} over the ok results, for the rule tests and the head onsets (or events)."""
    c = Counter()
    for r in ok:
        for e in (events if events is not None else list(r.get("events") or {}) + list(r.get("onsets") or {})):
            c[e] += _count(r, e)
    return c


def _events_by_mode(ok):
    return {m: {"videos": sum(1 for r in ok if r.get("clip", {}).get("mode") == m),
                **{e: n for e, n in sorted(event_counts([r for r in ok if r.get("clip", {}).get("mode") == m],
                                                        check_rules.TESTS).items())}}
            for m in simulate.CLIP_MODES}


def clip_weights(ok, targets, counts, modes=simulate.CLIP_MODES):
    """Weights of the clip modes for the next round: each mode by the share of the missing instances
    it yields per video (from the videos made so far), at least MIN_SHARE each; equal until every mode has
    MIN_RATE_VIDEOS videos. A single mode (grids: "depart") gets weight 1."""
    if len(modes) == 1:
        return [1.0]
    need = {e: t - counts.get(e, 0) for e, t in targets.items() if counts.get(e, 0) < t}
    by_mode = {m: [r for r in ok if r.get("clip", {}).get("mode") == m] for m in modes}
    if not need or any(len(v) < MIN_RATE_VIDEOS for v in by_mode.values()):
        return [1.0 / len(modes)] * len(modes)
    score = {m: sum(min(sum(_count(r, e) for r in rs) / len(rs), need[e]) / targets[e] for e in need)
             for m, rs in by_mode.items()}
    total = sum(score.values())
    if total <= 0:
        return [1.0 / len(modes)] * len(modes)
    return [MIN_SHARE + (1 - len(modes) * MIN_SHARE) * score[m] / total for m in modes]


def _check_version(out, version=None):
    """A dataset folder is only resumed (videos that exist are skipped) by the generator version that made
    it: sumo_maps_v4 was made by sumo_v5, then "resumed" by sumo_v6, which skipped all 492 videos and only
    rewrote the metadata as sumo_v6. meta/version.txt holds the version of the videos."""
    if not (out / "gt").exists() or not any((out / "gt").glob("sumo_*_gt.json")):
        return                                      # a new dataset
    version_file = out / "meta" / "version.txt"
    made_by = version_file.read_text().strip() if version_file.exists() else "unknown (before sumo_v6)"
    version = version or VERSION
    if made_by != version:
        raise SystemExit(f"[SUMO] {out} has videos of generator {made_by}, this is {version}: generate into a new "
                         f"dataset (--name), or delete the folder first.")


def _earlier_results(out):
    """{vid: result} of an earlier run of the same version (meta/generation.json), for videos that exist
    but have no meta/results/<vid>.json."""
    gen_file = out / "meta" / "generation.json"
    if not gen_file.exists():
        return {}
    return {r["vid"]: r for r in json.loads(gen_file.read_text()).get("videos", []) if r.get("status") == "ok"}


def _write_generation(gen_file, args, targets, results, stop, version=VERSION):
    """meta/generation.json (rewritten after every round); returns the summary."""
    report = {"stop": stop, "targets": targets, **summary(results)}
    gen = {"version": version, "args": {k: v for k, v in vars(args).items() if k != "device"},
           "settings": {"traffic": traffic.DEFAULTS, "maps": args.maps,
                        "map_family": {"p_three_arms": scenario.P_THREE_ARMS, "angle_jitter": scenario.ANGLE_JITTER,
                                       "lanes": scenario.LANES, "speeds": scenario.SPEEDS,
                                       "approach_s": scenario.APPROACH_S, "controls": scenario.CONTROLS},
                        "R1": rules.R1, "R2": rules.R2, "R3": rules.R3, "R5": rules.R5,
                        "layout": args.layout, "clip_frames": _clip_frames(args), "dt": simulate.DT,
                        "grid_family": {"rows": scenario.GRID_ROWS, "cols": scenario.GRID_COLS,
                                        "block_m": scenario.BLOCK_M, "fringe_m": scenario.FRINGE_M,
                                        "controls": scenario.GRID_CONTROLS, "turn_weights": scenario.TURN_WEIGHTS,
                                        "traffic": traffic.GRID_DEFAULTS} if args.layout == "grid" else None,
                        "shift": {"R3_SHIFT": rules.R3_SHIFT, "shares": SHIFT_SHARES, "fractions": SHIFT_FRACTIONS}
                        if getattr(args, "shift", False) else None,
                        "clip_modes": simulate.CLIP_MODES, "post_junction_s": simulate.POST_JUNCTION_S,
                        "sampling": {"batch": args.batch, "min_share": MIN_SHARE, "min_rate_videos": MIN_RATE_VIDEOS}},
           "summary": report, "videos": sorted(results, key=lambda r: r["vid"])}
    gen_file.write_text(json.dumps(gen, indent=1, default=list))
    return report


def _write_map_split(out, maps, assign):
    """meta/map_split.json: the generated videos (also those of an earlier, resumed run) split by map
    (`scenario.map_split`), in the layout of step_dataset's split.json."""
    by_map = scenario.map_split(maps)
    split_of = {m: sp for sp, ms in by_map.items() for m in ms}
    splits = {"train": [], "val": [], "test": []}
    for vid, m in assign.items():
        if (out / "gt" / f"{vid}_gt.json").exists():
            splits[split_of[m]].append(vid)
    if len(splits["val"]) < len(splits["test"]):
        # step07 chooses the thresholds on val and needs val >= test videos (maps have 12 or 13 videos,
        # minus the dropped ones); val and test maps are dealt symmetrically, so they may swap
        by_map["val"], by_map["test"] = by_map["test"], by_map["val"]
        splits["val"], splits["test"] = splits["test"], splits["val"]
    (out / "meta" / "map_split.json").write_text(json.dumps({"maps": by_map, "splits": splits}, indent=1))
    print("[SUMO] map split: " + ", ".join(f"{sp} {len(by_map[sp])} maps / {len(v)} videos" for sp, v in splits.items()))


DEFAULT_GRID_TARGETS = "R1=800,R2=400,R3=800,R4=400,R5:executed=300,R5:hidden3s=150,N4=300"


def _clip_frames(args):
    return int(round((args.clip_s if args.clip_s else 122.0 if args.layout == "grid" else 20.0) / simulate.DT))


def _write_video_split(out, vids, seed, fractions=(0.7, 0.15, 0.15)):
    """meta/video_split.json {"splits": {"train", "val", "test": [vids]}}: a random split by video (long
    videos; their cuts inherit it), val >= test (step07 chooses the thresholds on val)."""
    vids = sorted(vids)
    random.Random(seed * 7_919 + 3).shuffle(vids)
    n_val = n_test = max(1, round(len(vids) * fractions[1]))
    splits = {"val": sorted(vids[:n_val]), "test": sorted(vids[n_val:n_val + n_test]),
              "train": sorted(vids[n_val + n_test:])}
    (out / "meta" / "video_split.json").write_text(json.dumps({"splits": splits}, indent=1))
    print("[SUMO] video split: " + ", ".join(f"{sp} {len(v)}" for sp, v in splits.items()))
    return splits


def _write_shift_splits(out, env_of, seed):
    """Shift benchmark: meta/envs.json {vid: env} and two split files with the same train / val (the A and B
    videos, SHIFT_FRACTIONS per environment): meta/shift_split_iid.json (test: held-out A and B videos) and
    meta/shift_split_flip.json (test: the flip videos). The exps sumo_shift_v3 / sumo_shift_v3_flip read them
    ("split_from"); a model trained on one is trained on the same videos as on the other."""
    env_of = {v: e for v, e in sorted(env_of.items()) if (out / "gt" / f"{v}_gt.json").exists()}
    (out / "meta" / "envs.json").write_text(json.dumps(env_of, indent=1))
    splits = {"train": [], "val": [], "test": []}
    for env in ("A", "B"):
        vids = [v for v, e in env_of.items() if e == env]
        random.Random(seed * 7_919 + (1 if env == "A" else 2)).shuffle(vids)
        n_val = n_test = round(len(vids) * SHIFT_FRACTIONS[1])
        splits["val"] += vids[:n_val]
        splits["test"] += vids[n_val:n_val + n_test]
        splits["train"] += vids[n_val + n_test:]
    splits = {sp: sorted(vs) for sp, vs in splits.items()}
    flip = sorted(v for v, e in env_of.items() if e == "flip")
    for name, test in (("iid", splits["test"]), ("flip", flip)):
        (out / "meta" / f"shift_split_{name}.json").write_text(json.dumps(
            {"splits": {"train": splits["train"], "val": splits["val"], "test": test},
             "envs": {sp: dict(Counter(env_of[v] for v in vs)) for sp, vs in
                      (("train", splits["train"]), ("val", splits["val"]), ("test", test))}}, indent=1))
    print(f"[SUMO] shift split: train {len(splits['train'])}, val {len(splits['val'])}, test iid "
          f"{len(splits['test'])}, test flip {len(flip)}" + ("" if len(splits["val"]) >= len(flip) else
                                                           " (val < flip test: step07 wants val >= test)"))


# --- counterfactuals: the same simulation with and without an intervention (2026-12-02) ---
CF_VERSION = "sumo_cf_v1"
CF_INTERVENTION = {"kind": "lead_brake", "drop": 4.0, "decel": 3.0}
CF_LEAD_M = (15.0, 40.0)        # the lead: the vehicle ahead of the ego in its lane, this far
CF_QUIET = 30                   # frames around t0 without a factual brake of the lead or the ego
CF_T0 = (50, 140)               # clip frames where t0 may lie (5 s of history; the reaction inside the clip)


def cf_moment(frames, rng):
    """(t0, lead id) of a factual clip: the ego follows a lead in its lane (CF_LEAD_M), both moving (> 4 m/s), and
    neither brakes (acc > -1) in the CF_QUIET frames around t0; the first such frame from a random start, else None."""
    lo, hi = CF_T0[0], min(CF_T0[1], len(frames) - CF_QUIET - 1)
    if hi <= lo:
        return None
    start = rng.randint(lo, hi)
    for t in list(range(start, hi)) + list(range(lo, start)):
        ego = frames[t]["veh"].get("ego")
        if ego is None or ego["speed"] < 4.0:
            continue
        ahead = [(v["lane_pos"] - ego["lane_pos"], vid) for vid, v in frames[t]["veh"].items()
                 if vid != "ego" and v["lane"] == ego["lane"] and v["lane_pos"] > ego["lane_pos"]]
        if not ahead:
            continue
        gap, lead = min(ahead)
        if not CF_LEAD_M[0] <= gap <= CF_LEAD_M[1] or frames[t]["veh"][lead]["speed"] < 4.0:
            continue
        quiet = all(frames[s]["veh"].get(a, {"acc": 0.0})["acc"] > -1.0
                    for s in range(max(0, t - CF_QUIET), min(len(frames), t + CF_QUIET)) for a in ("ego", lead))
        if quiet:
            return t, lead
    return None


def cf_one(job):
    """One source video -> its factual re-simulation (<vid>_fx) and its counterfactual (<vid>_cf: the lead brakes
    at t0), both with the source's seed, routes, map and clip window. Returns the pair's record or None."""
    src, out, vid, result, net_file, spec, labels_json = job
    try:
        with gzip.open(src / "meta" / "world" / f"{vid}.json.gz", "rt") as f:
            fact = json.load(f)
        moment = cf_moment(fact, random.Random(result["seed"] * 31 + 5))
        if moment is None:
            return {"vid": vid, "status": "no_moment"}
        t0, lead = moment
        start = int(round(result["clip"]["start_s"] / simulate.DT))
        window = (start, start + result["frames"])
        rec = {"vid": vid, "t0": t0, "lead": lead, "t_sim": fact[t0]["t"], "window": window, "status": "ok"}
        for suffix, iv in (("_fx", None), ("_cf", {**CF_INTERVENTION, "vehicle": lead, "t_sim": fact[t0]["t"]})):
            rng = random.Random(result["seed"])
            route_file = out / "sumo" / f"{vid}{suffix}.rou.xml"
            info = traffic.write_routes(route_file, rng, spec=traffic.with_edge_lengths(spec, net_file), clip_s=simulate.CLIP_FRAMES * simulate.DT,
                                        params=_conf_params(result))
            sim = simulate.simulate(net_file, route_file, result["seed"], rng, info["ego_depart"],
                                    result["clip"]["mode"], simulate.CLIP_FRAMES, (), intervention=iv,
                                    force_window=window)
            frames = sim["frames"]
            n = min(result["frames"], len(frames) - simulate.MARGIN_FRAMES)
            if n < t0 + CF_QUIET:
                return {"vid": vid, "status": f"short{suffix}"}
            if suffix == "_fx":     # the re-simulation must repeat the source up to t0
                same = all(abs(frames[t]["veh"].get("ego", {}).get("x", 1e9) - fact[t]["veh"]["ego"]["x"]) < 1e-3
                           for t in range(0, t0 + 1, 10))
                rec["fx_matches_source"] = bool(same)
            else:
                rec["applied"] = bool(iv.get("applied"))
            _write_video(out, f"{vid}{suffix}", frames, n, sim["firings"], labels_json,
                         {"seed": result["seed"], "map": result.get("map"), "clip": sim["clip"], "source": vid,
                          "t0": t0, "lead": lead, "intervention": iv})
        return rec
    except Exception as e:                                  # one failed pair must not stop the others
        return {"vid": vid, "status": f"error: {e!r}"[:200]}


def cf_dataset(args, src, out):
    """--cf_from: counterfactual pairs of the source dataset's videos listed in --cf_split_file (its "splits"
    [--cf_split], e.g. the test videos of the exp the models were trained on): <vid>_fx and <vid>_cf, and
    meta/cf_pairs.json {vid: t0, lead, applied, fx_matches_source}."""
    _check_version(out, CF_VERSION)
    for d in ("gt", "sumo", "meta/firings", "meta/world", "meta/results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "meta" / "version.txt").write_text(CF_VERSION)
    shutil.copy(src / "gt" / "label.json", out / "gt" / "label.json")
    labels_json = json.loads((out / "gt" / "label.json").read_text())
    # the source's traffic settings (as `main` applies them before the pool forks): else the re-simulation differs
    gen_args = json.loads((src / "meta" / "generation.json").read_text()).get("args", {})
    for key in ("person_rate", "vehicle_rate"):
        if gen_args.get(key) is not None:
            traffic.DEFAULTS[key] = gen_args[key]
    traffic.DEFAULTS["ego_straight"] = bool(gen_args.get("ego_straight"))
    traffic.set_scene(gen_args.get("leads"), gen_args.get("cross"), bool(gen_args.get("lead_only")),
                      gen_args.get("ped_scene"), gen_args.get("bike_scene"), gen_args.get("bike_class"),
                      gen_args.get("confound"),
                      gen_args.get("confound_kind"), gen_args.get("confound_ps"))
    if gen_args.get("class_shares"):
        traffic.set_class_shares({k: float(v) for k, v in (x.split("=") for x in gen_args["class_shares"].split(",") if x)})
    print(f"[SUMO] source settings: person_rate {traffic.DEFAULTS.get('person_rate')}, vehicle_rate "
          f"{traffic.DEFAULTS.get('vehicle_rate')}, class_shares {gen_args.get('class_shares')}")
    vids = json.loads(Path(args.cf_split_file).read_text())["splits"][args.cf_split]
    vids = sorted(vids)[:args.cf_max]
    maps = json.loads((src / "meta" / "maps.json").read_text())
    jobs = []
    for vid in vids:
        rf = src / "meta" / "results" / f"{vid}.json"
        if not rf.exists():
            continue
        result = json.loads(rf.read_text())
        m = maps["videos"].get(vid)
        if m is None or result.get("status") != "ok":
            continue
        jobs.append((src, out, vid, result, src / "sumo" / maps["maps"][m]["net"], maps["maps"][m]["spec"], labels_json))
    print(f"[SUMO] counterfactual pairs of {len(jobs)} videos of {src.name} ({args.cf_split}) -> {out}")
    with Pool(args.workers) as pool:
        recs = list(tqdm_iter(pool.imap_unordered(cf_one, jobs), len(jobs)))
    ok = {r["vid"]: r for r in recs if r and r.get("status") == "ok"}
    (out / "meta" / "cf_pairs.json").write_text(json.dumps({"intervention": CF_INTERVENTION, "pairs": ok,
                                                           "failed": Counter(r["status"] for r in recs
                                                                             if r and r.get("status") != "ok")},
                                                          indent=1, default=str))
    print(f"[SUMO] {len(ok)} pairs; intervention applied {sum(r.get('applied', False) for r in ok.values())}, "
          f"factual re-simulation repeats the source {sum(r.get('fx_matches_source', False) for r in ok.values())}; "
          f"failed {dict(Counter(r['status'] for r in recs if r and r.get('status') != 'ok'))}")


# --- do(distractor): interventional pairs of the confounding benchmark (2026-12-09) ---
DO_VERSION = "sumo_do_v1"


def do_one(job):
    """One source video of the confounding benchmark -> two re-simulations with its seed, routes, map and clip window:
    <vid>__ped1 with the distractor pedestrian forced on, <vid>__ped0 forced off (traffic `confound_do`; the
    pedestrian's position is drawn in both, so they differ only in its presence). The ego's brakes come from the
    simulation: the interventional outcome, not an assumption. Returns the pair's record. job[7] (V2, --do_target):
    "cause" forces the ego's light instead (arm 1 red, arm 0 green; the same arm names)."""
    src, out, vid, result, net_file, spec, labels_json = job[:7]
    target = job[7] if len(job) > 7 else "distractor"
    do_key = "confound_do_cause" if target == "cause" else "confound_do"
    try:
        start = int(round(result["clip"]["start_s"] / simulate.DT))
        window = (start, start + result["frames"])
        rec = {"vid": vid, "cause": result["confound"]["cause"], "source_distractor": result["confound"]["distractor"],
               "status": "ok", "onsets": {}, "target": target}
        ego = {}
        for arm in (1, 0):
            rng = random.Random(result["seed"])
            route_file = out / "sumo" / f"{vid}__ped{arm}.rou.xml"
            info = traffic.write_routes(route_file, rng, spec=traffic.with_edge_lengths(spec, net_file), clip_s=simulate.CLIP_FRAMES * simulate.DT,
                                        params={**(_conf_params(result) or {}), do_key: bool(arm)})
            sim = simulate.simulate(net_file, route_file, result["seed"], rng, info["ego_depart"],
                                    result["clip"]["mode"], simulate.CLIP_FRAMES, (), force_window=window)
            frames = sim["frames"]
            n = min(result["frames"], len(frames) - simulate.MARGIN_FRAMES)
            if n < MIN_FRAMES:
                return {"vid": vid, "status": f"short_ped{arm}"}
            ego[arm] = [(fr["veh"].get("ego", {}).get("x"), fr["veh"].get("ego", {}).get("y")) for fr in frames[:n]]
            r_ = _write_video(out, f"{vid}__ped{arm}", frames, n, sim["firings"], labels_json,
                              {"seed": result["seed"], "map": result.get("map"), "clip": sim["clip"], "source": vid,
                               "ego_route": info["ego_route"], "ego_turns": info.get("ego_turns"),
                               "confound": info.get("confound")})
            rec["onsets"][f"ped{arm}"] = r_.get("onsets", {})
        # SUMO draws per simulation: a person may shift the ego's random draws; record how far the arms' egos part
        dev = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(ego[1], ego[0])
               if None not in a and None not in b]
        rec["ego_max_dev_m"] = round(max(dev), 3) if dev else None
        return rec
    except Exception as e:                                  # one failed pair must not stop the others
        return {"vid": vid, "status": f"error: {e!r}"[:200]}


def do_dataset(args, src, out):
    """--do_from: interventional pairs (do_one) of the source's videos in --do_split_file [--do_split] (default the
    train videos: the interventions are a cost paid at training time), at most --do_max per cause class (must stop /
    not), in a fixed shuffled order (the first k pairs are a nested sample for the k-curve). meta/do_pairs.json:
    {vid: cause, source distractor, onsets per arm, ego deviation}; meta/do_split.json: {"splits": {"int": [...]}}."""
    _check_version(out, DO_VERSION)
    for d in ("gt", "sumo", "meta/firings", "meta/world", "meta/results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "meta" / "version.txt").write_text(DO_VERSION)
    shutil.copy(src / "gt" / "label.json", out / "gt" / "label.json")
    labels_json = json.loads((out / "gt" / "label.json").read_text())
    gen_args = json.loads((src / "meta" / "generation.json").read_text()).get("args", {})
    for key in ("person_rate", "vehicle_rate"):
        if gen_args.get(key) is not None:
            traffic.DEFAULTS[key] = gen_args[key]
    traffic.DEFAULTS["ego_straight"] = bool(gen_args.get("ego_straight"))
    traffic.set_scene(gen_args.get("leads"), gen_args.get("cross"), bool(gen_args.get("lead_only")),
                      gen_args.get("ped_scene"), gen_args.get("bike_scene"), gen_args.get("bike_class"),
                      gen_args.get("confound"),
                      gen_args.get("confound_kind"), gen_args.get("confound_ps"))
    if gen_args.get("confound") is None:
        raise SystemExit(f"[SUMO] --do_from {src.name}: not a confounding benchmark (no --confound)")
    if args.do_target == "cause" and gen_args.get("confound_kind") != "tlveh":
        raise SystemExit("--do_target cause: V2 only (--confound_kind tlveh: the ego's light forced red / green)")
    vids = sorted(json.loads(Path(args.do_split_file).read_text())["splits"][args.do_split])
    random.Random(17).shuffle(vids)
    maps = json.loads((src / "meta" / "maps.json").read_text())
    jobs, per_class = [], Counter()
    for vid in vids:
        rf = src / "meta" / "results" / f"{vid}.json"
        if not rf.exists():
            continue
        result = json.loads(rf.read_text())
        m = maps["videos"].get(vid)
        if m is None or result.get("status") != "ok" or not result.get("confound"):
            continue
        c_ = bool(result["confound"]["cause"])
        if per_class[c_] >= args.do_max:
            continue
        per_class[c_] += 1
        jobs.append((src, out, vid, result, src / "sumo" / maps["maps"][m]["net"], maps["maps"][m]["spec"], labels_json,
                     args.do_target))
    print(f"[SUMO] do({args.do_target}) pairs of {len(jobs)} videos of {src.name} ({args.do_split}; must stop "
          f"{per_class[True]}, not {per_class[False]}) -> {out}")
    with Pool(args.workers) as pool:
        recs = list(tqdm_iter(pool.imap_unordered(do_one, jobs), len(jobs)))
    order = {j[2]: i for i, j in enumerate(jobs)}
    ok = {r["vid"]: {**r, "order": order[r["vid"]]} for r in recs if r and r.get("status") == "ok"}
    # the arms' map entries (prim_rules / concept_loop read the junction control and right of way from meta/maps.json;
    # 2026-12-09: without it every arm had no control, so bk:must_yield never held)
    (out / "meta" / "maps.json").write_text(json.dumps(
        {**{k: v for k, v in maps.items() if k != "videos"},
         "videos": {f"{v}__ped{a}": maps["videos"][v] for v in ok for a in (1, 0)}}))
    (out / "meta" / "do_pairs.json").write_text(json.dumps(
        {"source": src.name, "split": args.do_split, "target": args.do_target, "pairs": ok,
         "failed": Counter(r["status"] for r in recs if r and r.get("status") != "ok")}, indent=1, default=str))
    arms = sorted(ok, key=lambda v: ok[v]["order"])
    (out / "meta" / "do_split.json").write_text(json.dumps(
        {"splits": {"int": [f"{v}__ped{a}" for v in arms for a in (1, 0)]}}, indent=1))
    devs = [r["ego_max_dev_m"] for r in ok.values() if r.get("ego_max_dev_m") is not None]
    print(f"[SUMO] {len(ok)} pairs; ego deviation between the arms: max {max(devs, default=0):.3f} m, "
          f"{sum(d > 0.01 for d in devs)} pairs > 1 cm; failed "
          f"{dict(Counter(r['status'] for r in recs if r and r.get('status') != 'ok'))}")


# --- why did the ego brake? but-for causes by removal (2026-12-02) ---
WHY_VERSION = "sumo_why_v1"
WHY_REMOVE_BEFORE = 40      # frames before the brake onset the candidate is removed (it must not act any more)
WHY_LOOK = 10               # frames before the onset where the candidates are taken
WHY_MATCH = (-5, 10)        # the brake "remains" if the ego has an AV-Brake onset this many frames around it
WHY_TAIL = 25               # frames simulated after the onset (the labels need some after it)
WHY_MAX_PEDS = 2


def ego_brake_onsets(video_data, labels_json):
    """The ego's AV-Brake onset frames (1-based) of a ROAD++ video's data, as `check_rules` counts onsets."""
    lf, _first = check_rules.label_frames(video_data, labels_json)
    return check_rules.onsets(lf["ego"].get("AV-Brake", []), 1)


def why_candidates(fr):
    """The candidate causes of an ego brake in one world frame: its lead (nearest ahead in its lane, <= 60 m), the
    nearest vehicle in the junction (<= 40 m, not the lead), the nearest WHY_MAX_PEDS persons on a crossing or a
    walking area of the junction (<= 50 m), and its signal if red or yellow."""
    ego = fr["veh"].get("ego")
    if ego is None:
        return []
    d = lambda a: math.hypot(a["x"] - ego["x"], a["y"] - ego["y"])
    out = []
    ahead = [(v["lane_pos"] - ego["lane_pos"], vid) for vid, v in fr["veh"].items()
             if vid != "ego" and v["lane"] == ego["lane"] and 0 < v["lane_pos"] - ego["lane_pos"] <= 60]
    lead = min(ahead)[1] if ahead else None
    if lead:
        out.append({"kind": "lead", "id": lead})
    inj = sorted((d(v), vid) for vid, v in fr["veh"].items()
                 if vid not in ("ego", lead) and v["road"].startswith(":") and d(v) <= 40)
    if inj:
        out.append({"kind": "junction_vehicle", "id": inj[0][1]})
    peds = sorted((d(p), pid) for pid, p in fr["ped"].items() if p["road"].startswith(":") and d(p) <= 50)
    out += [{"kind": "pedestrian", "id": pid} for _dist, pid in peds[:WHY_MAX_PEDS]]
    for sid in sorted(v for v in fr["veh"] if v.startswith(("lead", "cross", "bike"))):   # the scripted vehicles
        if all(c["id"] != sid for c in out):                             # (--lead_only / --leads / --cross),
            out.append({"kind": "other_vehicle", "id": sid})             # wherever they are: is one
    tl = fr.get("tl")                                                     # a cause or only a distractor?
    if tl and tl.get("state") and tl["state"][0] in "rRyY":
        out.append({"kind": "red_light", "id": "tl"})
    return out


def why_one(job):
    """The ego brakes of one source video and, for each, which candidates are but-for causes: the video simulated
    again (seed, routes, map, clip window of the source) once as it was (fx: the brake must be there) and once per
    candidate with the candidate removed WHY_REMOVE_BEFORE frames before the onset (a person / vehicle taken out,
    the red light turned green): a cause if the brake is gone."""
    src, vid, result, net_file, spec, labels_json = job
    try:
        gt = json.loads((src / "gt" / f"{vid}_gt.json").read_text())
        onsets = [f for f in ego_brake_onsets(gt["data"], labels_json) if WHY_REMOVE_BEFORE < f <= result["frames"] - WHY_TAIL]
        if not onsets:
            return {"vid": vid, "status": "no_brake", "events": []}
        with gzip.open(src / "meta" / "world" / f"{vid}.json.gz", "rt") as f:
            fact = json.load(f)
        firings = json.loads((src / "meta" / "firings" / f"{vid}.json").read_text())
        start = int(round(result["clip"]["start_s"] / simulate.DT))
        window = (start, start + min(result["frames"], max(onsets) + WHY_TAIL))

        def run(iv):
            rng = random.Random(result["seed"])
            route_file = Path("/tmp") / f"why_{vid}_{random.random():.9f}.rou.xml"
            try:
                info = traffic.write_routes(route_file, rng, spec=traffic.with_edge_lengths(spec, net_file), clip_s=simulate.CLIP_FRAMES * simulate.DT,
                                        params=_conf_params(result))
                sim = simulate.simulate(net_file, route_file, result["seed"], rng, info["ego_depart"],
                                        result["clip"]["mode"], simulate.CLIP_FRAMES, (), intervention=iv,
                                        force_window=window)
            finally:
                route_file.unlink(missing_ok=True)
            n = len(sim["frames"]) - simulate.MARGIN_FRAMES
            if n < 2:
                return []
            video, _visible = labels.build_video(vid, sim["frames"], labels_json, n)
            return ego_brake_onsets(video["data"], labels_json)

        near = lambda ons, t: any(t + WHY_MATCH[0] <= o <= t + WHY_MATCH[1] for o in ons)
        fx = run(None)
        events = []
        for tb in onsets:
            ev = {"t_brake": tb, "status": "ok"}
            if not near(fx, tb):
                ev["status"] = "fx_mismatch"            # the re-simulation does not repeat this brake
                events.append(ev)
                continue
            ev["injected"] = [{"rule": e["rule"], "body_agent": e["body_agent"]} for e in firings
                              if e["rule"] in ("R1", "R3") and e["agent_is_ego"] and e.get("executed")
                              and e.get("frame_fire") is not None and tb - 15 <= e["frame_fire"] <= tb + 5]
            cands = why_candidates(fact[max(0, tb - 1 - WHY_LOOK)])
            t_int, t_until = fact[max(0, tb - 1 - WHY_REMOVE_BEFORE)]["t"], fact[tb - 1]["t"]
            for c in cands:
                iv = {"t_sim": t_int, "t_until": t_until}
                if c["kind"] == "pedestrian":
                    iv.update(kind="remove_person", person=c["id"])
                elif c["kind"] == "red_light":
                    iv.update(kind="tl_green")
                else:
                    iv.update(kind="remove_vehicle", vehicle=c["id"])
                ons = run(iv)
                c.update(applied=bool(iv.get("applied")), brake_remains=near(ons, tb))
                c["cause"] = c["applied"] and not c["brake_remains"]
            ev["candidates"] = cands
            ev["causes"] = [c for c in cands if c["cause"]]
            ev["label"] = ("single" if len(ev["causes"]) == 1 else "several" if ev["causes"]
                           else "none_of_candidates" if cands else "no_candidates")
            events.append(ev)
        return {"vid": vid, "status": "ok", "events": events}
    except Exception as e:
        return {"vid": vid, "status": f"error: {e!r}"[:200], "events": []}


def why_dataset(args, src, out):
    """--why_from: the but-for causes of the ego's brakes in the source videos of --why_split_file [--why_split]
    (no new videos: the models read the source's own test videos); meta/why_events.json."""
    _check_version(out, WHY_VERSION)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "version.txt").write_text(WHY_VERSION)
    labels_json = json.loads((src / "gt" / "label.json").read_text())
    gen_args = json.loads((src / "meta" / "generation.json").read_text()).get("args", {})
    for key in ("person_rate", "vehicle_rate"):
        if gen_args.get(key) is not None:
            traffic.DEFAULTS[key] = gen_args[key]
    traffic.DEFAULTS["ego_straight"] = bool(gen_args.get("ego_straight"))
    traffic.set_scene(gen_args.get("leads"), gen_args.get("cross"), bool(gen_args.get("lead_only")),
                      gen_args.get("ped_scene"), gen_args.get("bike_scene"), gen_args.get("bike_class"),
                      gen_args.get("confound"),
                      gen_args.get("confound_kind"), gen_args.get("confound_ps"))
    if gen_args.get("class_shares"):
        traffic.set_class_shares({k: float(v) for k, v in (x.split("=") for x in gen_args["class_shares"].split(",") if x)})
    vids = sorted(json.loads(Path(args.why_split_file).read_text())["splits"][args.why_split])[:args.why_max]
    maps = json.loads((src / "meta" / "maps.json").read_text())
    jobs = []
    for vid in vids:
        rf = src / "meta" / "results" / f"{vid}.json"
        if not rf.exists():
            continue
        result = json.loads(rf.read_text())
        m = maps["videos"].get(vid)
        if m is not None and result.get("status") == "ok":
            jobs.append((src, vid, result, src / "sumo" / maps["maps"][m]["net"], maps["maps"][m]["spec"], labels_json))
    print(f"[SUMO] why: the ego's brakes in {len(jobs)} videos of {src.name} ({args.why_split}) -> {out}")
    with Pool(args.workers) as pool:
        recs = list(tqdm_iter(pool.imap_unordered(why_one, jobs), len(jobs)))
    events = [{"vid": r["vid"], **e} for r in recs for e in r["events"]]
    ok = [e for e in events if e["status"] == "ok"]
    summary = {"videos": len(recs), "video_status": dict(Counter(r["status"] for r in recs)),
               "brakes": len(events), "fx_mismatch": sum(e["status"] == "fx_mismatch" for e in events),
               "labels": dict(Counter(e["label"] for e in ok)),
               "cause_kinds": dict(Counter(c["kind"] for e in ok for c in e["causes"])),
               "candidate_kinds": dict(Counter(c["kind"] for e in ok for c in e["candidates"])),
               "not_applied": sum(not c["applied"] for e in ok for c in e["candidates"]),
               "injected_agrees": sum(1 for e in ok if e["injected"]
                                      and any(c["id"] == i["body_agent"] for c in e["causes"] for i in e["injected"])),
               "injected_events": sum(1 for e in ok if e["injected"])}
    (out / "meta" / "why_events.json").write_text(json.dumps({"settings": {
        "remove_before": WHY_REMOVE_BEFORE, "look": WHY_LOOK, "match": WHY_MATCH, "tail": WHY_TAIL},
        "summary": summary, "events": events}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print(f"[SUMO] why: {out}/meta/why_events.json")


def tqdm_iter(it, total):
    try:
        from tqdm import tqdm
        return tqdm(it, total=total, desc="Counterfactual pairs")
    except ImportError:
        return it


# --- the paired short dataset: every long video cut into overlapping short clips ---
def cut_one(job):
    src, out, vid, labels_json, cut, stride, parent = job
    with gzip.open(src / "meta" / "world" / f"{vid}.json.gz", "rt") as f:
        frames = json.load(f)
    log = json.loads((src / "meta" / "firings" / f"{vid}.json").read_text())
    results = []
    for k, start in enumerate(range(0, parent["frames"] - cut + 1, stride)):
        cid = f"{vid}_c{k}"
        if (out / "gt" / f"{cid}_gt.json").exists() and (out / "meta" / "results" / f"{cid}.json").exists():
            results.append({**json.loads((out / "meta" / "results" / f"{cid}.json").read_text()), "resumed": True})
            continue
        sub = frames[start:start + cut + simulate.MARGIN_FRAMES]
        results.append(_write_video(out, cid, sub, cut, log, labels_json,
                                    {"parent": vid, "cut": k, "start_s": round(start * simulate.DT, 1),
                                     "seed": parent.get("seed"), "map": parent.get("map"),
                                     "clip": {"mode": "cut", "start_s": round(start * simulate.DT, 1)}}))
    return results


def cut_dataset(args, src, out):
    """--cut_from: the long dataset src cut into --cut_s clips with --cut_overlap_s overlap, labelled from
    its world states (labels restart at every cut, as in a short simulation); the split of every cut is
    its long video's (meta/video_split.json)."""
    cut = int(round(args.cut_s / simulate.DT))
    stride = cut - int(round(args.cut_overlap_s / simulate.DT))
    version = (src / "meta" / "version.txt").read_text().strip() + f"/cut{args.cut_s:g}s"
    _check_version(out, version)
    for d in ("gt", "meta/firings", "meta/world", "meta/results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "meta" / "version.txt").write_text(version)
    for f in ("gt/label.json", "meta/gt_rules.json"):
        shutil.copy(src / f, out / f)
    labels_json = json.loads((out / "gt" / "label.json").read_text())
    parents = {r["vid"]: r for r in (json.loads(f.read_text()) for f in sorted((src / "meta" / "results").glob("*.json")))
               if r.get("status") == "ok" and (src / "gt" / f"{r['vid']}_gt.json").exists()}
    print(f"[SUMO] cutting {len(parents)} videos of {src.name} into {args.cut_s:g} s clips (stride "
          f"{stride * simulate.DT:g} s) -> {out}")
    jobs = [(src, out, vid, labels_json, cut, stride, r) for vid, r in parents.items()]
    results = []
    with Pool(args.workers) as pool:
        for batch in pool.imap_unordered(cut_one, jobs):
            results += batch
    results.sort(key=lambda r: r["vid"])
    long_split = json.loads((src / "meta" / "video_split.json").read_text())["splits"]
    split_of = {v: sp for sp, vs in long_split.items() for v in vs}
    splits = {sp: sorted(r["vid"] for r in results if split_of.get(r["parent"]) == sp) for sp in long_split}
    (out / "meta" / "video_split.json").write_text(json.dumps({"splits": splits, "from": src.name}, indent=1))
    print("[SUMO] video split (from the long videos): " + ", ".join(f"{sp} {len(v)}" for sp, v in splits.items()))
    if (src / "meta" / "maps.json").exists():
        maps = json.loads((src / "meta" / "maps.json").read_text())
        (out / "meta" / "maps.json").write_text(json.dumps(
            {"maps": maps["maps"], "videos": {r["vid"]: maps["videos"][r["parent"]] for r in results}}, indent=1))
    if not (out / "sumo").exists():
        (out / "sumo").symlink_to((src / "sumo").resolve(), target_is_directory=True)     # the maps (render)
    report = _write_generation(out / "meta" / "generation.json", args, {}, results,
                               f"cut from {src.name}", version)
    print(json.dumps(report, indent=1, default=list))
    check_rules.print_report(check_rules.check(out))


def main():
    from src.exp_roadpp import config
    parser = argparse.ArgumentParser(description="SUMO synthetic dataset in the roadpp layout")
    parser.add_argument("--name", default="sumo_maps_v7")
    parser.add_argument("--maps", type=int, default=40, help="random junctions (or grids); 0: the v0-v3 junction")
    parser.add_argument("--layout", choices=("junction", "grid"), default="junction",
                        help="grid: long videos on random grids of junctions (GRID_VERSION, rule R4)")
    parser.add_argument("--clip_s", type=float, default=None, help="clip length in s (default: 20; grid: 122)")
    parser.add_argument("--cut_from", default=None, help="name of a long dataset to cut into --cut_s clips "
                        "(the paired short dataset; no simulation)")
    parser.add_argument("--why_from", default=None, help="name of a source dataset: the but-for causes of the ego's "
                        "brakes in its videos (candidates removed, simulated again)")
    parser.add_argument("--why_split_file", default=None, help="a split json ({'splits': {...}})")
    parser.add_argument("--why_split", default="test")
    parser.add_argument("--why_max", type=int, default=1500)
    parser.add_argument("--cf_from", default=None, help="name of a source dataset: counterfactual pairs of its videos "
                        "(the same simulation with and without an intervention, CF_INTERVENTION)")
    parser.add_argument("--cf_split_file", default=None, help="a split json ({'splits': {...}}) of the videos to use")
    parser.add_argument("--cf_split", default="test")
    parser.add_argument("--cf_max", type=int, default=1500)
    parser.add_argument("--do_from", default=None, help="name of a confounding benchmark (--confound): do(distractor) "
                        "pairs of its videos, the pedestrian forced on / off (2026-12-09, interventions for rule selection)")
    parser.add_argument("--do_split_file", default=None, help="a split json ({'splits': {...}}) of the videos to use")
    parser.add_argument("--do_split", default="train")
    parser.add_argument("--do_max", type=int, default=100, help="pairs per cause class (must stop / not) at most")
    parser.add_argument("--do_target", default="distractor", choices=["distractor", "cause"],
                        help="(2026-12-11, V2) what the pairs intervene on: the distractor (arms __ped1 / __ped0: present "
                             "/ gone) or the cause (tlveh: the ego's light red / green; the same arm names, so prim_rules "
                             "--pr_int reads them as before, with --pr_int_agent __tl__)")
    parser.add_argument("--cut_s", type=float, default=20.0)
    parser.add_argument("--cut_overlap_s", type=float, default=CUT_OVERLAP_S)
    parser.add_argument("--num", type=int, default=3000, help="simulations at most (with --targets: stop earlier "
                        "once every target is reached)")
    parser.add_argument("--targets", default=None,
                        help="instances per event to reach, e.g. R1=400,N4=200,av:AV-TurLft=300 (rule tests of "
                             "check_rules or heads); empty: exactly --num simulations; default "
                             f"{DEFAULT_TARGETS} (grid: {DEFAULT_GRID_TARGETS})")
    parser.add_argument("--class_shares", default=None,
                        help="vehicle class shares, e.g. Bus=0.10,Cyc=0.08,Mobike=0.08 (default: traffic.VEHICLE_CLASSES; "
                             "rare classes more frequent for their heads' onsets)")
    parser.add_argument("--person_rate", type=float, default=None,
                        help=f"pedestrians per s (junction layout; default {traffic.DEFAULTS['person_rate']}): more "
                             "for the Ped heads' onsets")
    parser.add_argument("--lead_only", action="store_true",
                        help="junction layout: no traffic, no pedestrians, but one lead vehicle departing 1.5-5 s "
                             "before the ego on its first edge (half of them on the ego's route; L0 + lead)")
    parser.add_argument("--leads", type=str, default=None,
                        help="scripted scene (2026-12-07): vehicles ahead of the ego on its first edge, \"n\" or \"lo-hi\" "
                             "(ids lead, lead2, ...; no other traffic, no pedestrians)")
    parser.add_argument("--confound_kind", type=str, default="stop", choices=list(traffic.CONF_KINDS),
                        help="(2026-12-10) stop: the cause is the junction control (pair 1); pedped: B1, the cause is a "
                             "crossing pedestrian pedc, the distractor a sidewalk pedestrian pedd (same class); pedwait: B1b, the "
                             "distractor waits at the crossing (Wait2X) in the same window as the cause's crossing")
    parser.add_argument("--confound_ps", type=float, default=None,
                        help="(2026-12-11, V1g: --confound_kind vehvehg; V2: tlveh) the shortcut's precision P_s = P(ego brake event "
                             "| the truck brakes) in train; --confound is its recall R_s = P(the truck brakes | event). "
                             "Default P_s = R_s; (1, 1) = V1's rho 1")
    parser.add_argument("--confound", type=float, default=None,
                        help="controlled confounding, pair 1 (2026-12-08): rho = P(distractor | cause) in the train "
                             "videos (cause: the ego must stop - all-way stop or the side road of a priority junction, "
                             "the ego straight, no traffic; distractor: one pedestrian walking along the sidewalk near "
                             "the junction, never crossing); 10%% of the videos each with C, D independent (test ind) "
                             "and swapped (test flip); meta/conf_split_{ind,flip}.json")
    parser.add_argument("--bike_scene", type=str, default=None,
                        help="scripted scene (2026-12-08): one two-wheeler (--bike_class), no other traffic: along "
                             "(ahead of the ego on its edge), cross (on another arm, meeting the ego near the "
                             "junction), hook (ahead going straight while the ego turns right), mix (any per video)")
    parser.add_argument("--bike_class", type=str, default=None, help="Cyc (bicycle, default) or Mobike (motorbike)")
    parser.add_argument("--ped_scene", type=str, default=None,
                        help="scripted scene (2026-12-08): one pedestrian, no other traffic: cross (over the crossing "
                             "of the ego's approach or exit arm, the ego straight), side (along a sidewalk of the "
                             "ego's arms, never crossing), turn (over the exit arm's crossing while the ego turns "
                             "right), mix (any of them per video)")
    parser.add_argument("--cross", type=str, default=None,
                        help="scripted scene: vehicles on the other incoming arms (left / right / opposite), \"n\" or "
                             "\"lo-hi\", departing -3..10 s around the ego (ids cross1, ...)")
    parser.add_argument("--ego_straight", action="store_true",
                        help="junction layout: the ego only drives straight (no turn slow-downs; L0 curriculum)")
    parser.add_argument("--vehicle_rate", type=float, default=None,
                        help=f"vehicles per s (junction layout; default {traffic.DEFAULTS['vehicle_rate']})")
    parser.add_argument("--head_target", type=int, default=0,
                        help="also a target of this many onsets for every head seen so far (2026-11-25: every head "
                             "needs >= 100 evaluation onsets; the eval videos are ~22%% of all); stops at --num at "
                             "the latest, as heads that hardly ever happen never reach it")
    parser.add_argument("--shift", action="store_true",
                        help=f"shift benchmark ({SHIFT_VERSION}): R3 with a spurious cue by environment "
                             f"(rules.R3_SHIFT); default targets {DEFAULT_SHIFT_TARGETS}")
    parser.add_argument("--batch", type=int, default=BATCH, help="simulations per sampling round")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None, help="dataset folder (default: <data root>/synthetic/<name>)")
    parser.add_argument("--label_json", default=None, help="default: the roadpp gt/label.json of the machine")
    parser.add_argument("--machine", default="dgx-jing")
    parser.add_argument("--device", default="cpu", help="unused (docker script)")
    parser.add_argument("--split_only", action="store_true",
                        help="only rewrite meta/map_split.json of an existing multi-map dataset (no simulation)")
    args = parser.parse_args()

    out = Path(args.out) if args.out else config.synthetic_dataset_path(args.machine, args.name)
    if args.why_from:
        if not args.why_split_file:
            raise SystemExit("--why_from needs --why_split_file (e.g. <output>/<exp>/step_dataset_output/atoms/split.json)")
        return why_dataset(args, config.synthetic_dataset_path(args.machine, args.why_from), out)
    if args.cf_from:
        if not args.cf_split_file:
            raise SystemExit("--cf_from needs --cf_split_file (e.g. <output>/<exp>/step_dataset_output/atoms/split.json)")
        return cf_dataset(args, config.synthetic_dataset_path(args.machine, args.cf_from), out)
    if args.do_from:
        if not args.do_split_file:
            raise SystemExit("--do_from needs --do_split_file (e.g. <output>/<exp>/step_dataset_output/atoms/split.json)")
        return do_dataset(args, config.synthetic_dataset_path(args.machine, args.do_from), out)
    if args.cut_from:
        return cut_dataset(args, config.synthetic_dataset_path(args.machine, args.cut_from), out)
    grid = args.layout == "grid"
    if grid and not args.maps:
        raise SystemExit("--layout grid needs --maps K (random grids)")
    if args.shift and grid:
        raise SystemExit("--shift is for the junction layout (20 s clips)")
    if args.targets is None:
        args.targets = DEFAULT_GRID_TARGETS if grid else DEFAULT_SHIFT_TARGETS if args.shift else DEFAULT_TARGETS
    version = GRID_VERSION if grid else SHIFT_VERSION if args.shift else VERSION
    clip_frames = _clip_frames(args)
    modes = ("depart",) if grid else simulate.CLIP_MODES          # long clips start at the departure
    if args.confound is not None and args.confound_kind == "tlveh":
        modes = ("depart",)     # V2: the red is held (no release): the clip from the departure, the switch mid-clip
    if args.split_only:
        index = json.loads((out / "meta" / "maps.json").read_text())
        _write_map_split(out, index["maps"], index["videos"])
        return
    label_src = Path(args.label_json) if args.label_json else config.roadpp_dataset_path(args.machine) / "gt" / "label.json"
    _check_version(out, version)
    for d in ("gt", "sumo", "meta/firings", "meta/world", "meta/results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "meta" / "version.txt").write_text(version)
    if not (out / "gt" / "label.json").exists():
        shutil.copy(label_src, out / "gt" / "label.json")
    labels_json = json.loads((out / "gt" / "label.json").read_text())
    (out / "meta" / "gt_rules.json").write_text(json.dumps(
        {"version": version, "rules": rules.GT_RULES + (rules.GT_RULES_GRID if grid else [])
                                      + (rules.GT_RULES_SHIFT if args.shift else []),
         "natural_rules": rules.NATURAL_RULES}, indent=2))
    targets = parse_targets(args.targets)
    for key in ("person_rate", "vehicle_rate"):
        if getattr(args, key) is not None:
            traffic.DEFAULTS[key] = getattr(args, key)          # before the pool forks: the workers inherit it
            print(f"[SUMO] {key} {traffic.DEFAULTS[key]}")
    if traffic.set_scene(args.leads, args.cross, args.lead_only, args.ped_scene, args.bike_scene,
                         args.bike_class, args.confound, args.confound_kind, args.confound_ps):     # before the pool forks
        print(f"[SUMO] scripted scene, no other traffic: {traffic.DEFAULTS['leads']} vehicles ahead of the ego, "
              f"{traffic.DEFAULTS['cross']} on the other arms, pedestrian scene {traffic.DEFAULTS['ped_scene']}, "
              f"two-wheeler scene {traffic.DEFAULTS['bike_scene']} ({traffic.DEFAULTS['bike_class']})")
    if args.ego_straight:
        traffic.DEFAULTS["ego_straight"] = True                 # before the pool forks: the workers inherit it
        print("[SUMO] the ego only drives straight through the junction")
    if args.class_shares:
        shares = {k: float(v) for k, v in (x.split("=") for x in args.class_shares.split(",") if x)}
        traffic.set_class_shares(shares)                 # before the pool forks: the workers inherit it
        print(f"[SUMO] vehicle class shares: {({c: v[1] for c, v in traffic.VEHICLE_CLASSES.items()})}")
    if args.maps:
        maps = scenario.build_maps(out / "sumo", args.maps, args.seed, args.layout)
        kinds = Counter(maps[m]["name"].split("_")[0] if grid else
                        maps[m]["spec"]["control"] + f"/{len(maps[m]['spec']['arms'])}arm" for m in maps)
        print(f"[SUMO] {args.maps} maps: {dict(kinds)}")
    else:
        net_file = scenario.build_network(out / "sumo")
    print(f"[SUMO] {version}: up to {args.num} simulations of {clip_frames * simulate.DT:g} s -> {out}; "
          f"targets: {targets or 'none (all ' + str(args.num) + ')'}")

    def job(i, mode):
        seed = args.seed * 1_000_003 + i
        env = shift_env(args.seed, i) if args.shift else None
        role = conf_role(args.seed, i) if args.confound is not None else None
        if args.maps:
            m = f"map_{i % args.maps:03d}"
            return (i, out, out / "sumo" / maps[m]["net"], maps[m]["spec"], m, labels_json, seed, mode, clip_frames,
                    env, role)
        return (i, out, net_file, None, None, labels_json, seed, mode, clip_frames, env, role)

    gen_file = out / "meta" / "generation.json"
    earlier = _earlier_results(out)
    start, results, i, rounds = time.time(), [], 0, 0
    explicit = dict(targets)

    def head_targets(ok):
        """The explicit targets and --head_target for every head with an onset so far (counted per round)."""
        if not args.head_target:
            return explicit
        # the traffic light states (TL:Red, ..) are inputs of the models, not learned heads
        heads = {e for r in ok for e in (r.get("onsets") or {}) if not e.startswith("TL:")}
        return {**{h: args.head_target for h in sorted(heads)}, **explicit}

    with Pool(args.workers) as pool:
        while True:
            ok = [r for r in results if r["status"] == "ok"]
            targets = head_targets(ok)
            counts = event_counts(ok, targets)
            missing = {e: t - counts[e] for e, t in targets.items() if counts[e] < t}
            if targets and not missing:
                stop = "targets reached"
                break
            if i >= args.num:
                stop = f"--num {args.num} reached" + (f", missing {missing}" if missing else "")
                break
            weights = clip_weights(ok, targets, counts, modes)
            n = min(args.batch, args.num - i)
            drawn = random.Random(args.seed * 7_919 + i).choices(modes, weights, k=n)
            batch = list(pool.imap_unordered(generate_one, [job(i + k, drawn[k]) for k in range(n)]))
            results += [earlier.get(r["vid"], r) if r["status"] == "exists" else r for r in batch]
            i, rounds = i + n, rounds + 1
            ok = [r for r in results if r["status"] == "ok"]
            targets = head_targets(ok)
            counts = event_counts(ok, targets)
            short = sorted((counts[e], e) for e, t in targets.items() if counts[e] < t)
            print(f"[SUMO] round {rounds}: {i} simulations, {len(ok)} videos ({time.time() - start:.0f} s); "
                  f"modes {dict(zip(modes, (round(w, 2) for w in weights)))}; "
                  + (f"{len(targets) - len(short)} of {len(targets)} targets reached; short: "
                     + ", ".join(f"{e} {c}/{targets[e]}" for c, e in short[:12]) + (" ..." if len(short) > 12 else "")
                     if args.head_target else ", ".join(f"{e} {counts[e]}/{t}" for e, t in targets.items())))
            _write_generation(gen_file, args, targets, results, f"running, round {rounds}", version)
    results.sort(key=lambda r: r["vid"])
    report = _write_generation(gen_file, args, targets, results, stop, version)
    print(f"[SUMO] stop: {stop}")
    if args.maps:
        assign = {f"sumo_{k:05d}": f"map_{k % args.maps:03d}" for k in range(i)
                  if (out / "gt" / f"sumo_{k:05d}_gt.json").exists()}
        (out / "meta" / "maps.json").write_text(json.dumps({"maps": maps, "videos": assign}, indent=1))
        _write_map_split(out, maps, assign)
    if grid:
        _write_video_split(out, [r["vid"] for r in results if r["status"] == "ok"], args.seed)
    if args.shift:
        _write_shift_splits(out, {f"sumo_{k:05d}": shift_env(args.seed, k) for k in range(i)}, args.seed)
    if args.confound is not None:
        _write_conf_splits(out, args.seed)
    print(json.dumps(report, indent=1, default=list))
    print(f"[SUMO] done: {gen_file}")
    check_rules.print_report(check_rules.check(out))


if __name__ == "__main__":
    main()
