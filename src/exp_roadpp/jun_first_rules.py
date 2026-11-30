"""Will car X enter the junction before the ego? Hand-written rules, checked against the simulator (2026-11-30, the
user: estimate what happens first and next, not absolute times; the relation: X enters the junction before the ego).

Rows: (video, car X, frame t) with X in view (a GT box at t), X and the ego both on an incoming road ("<arm>2C", any
arm for X): neither has entered the junction yet (once the ego is in, nothing is predicted).
Truth (simulator, visible or not): X enters the junction (an internal junction edge, road ":...") before the ego, or X
enters and the ego does not in the recorded states. The ego enters first (or at the same step): no. Neither enters
before the recorded states end (the clip + 1 s): unknown, out of every number.
One prediction per pair (video, X): the rows of a pair where a rule holds count once, right iff X enters first (the
truth is the same for all rows of a pair). Recall: pairs where X enters first, predicted by a rule row at least
--xf_lead frames before X enters, of those with any row that early.

Literals (simulator truth at the row's frame unless "label:"; each also negated with "!"; an unknown literal and its
negation are both False):
  car_position:same_road_as_ego / opposite_road / left_road / right_road   X's road relative to the ego's
  car_same_lane_as_ego, car_ahead_of_ego_same_lane      (same lane: X ahead cannot be passed)
  car_stopped (< 0.3 m/s), car_braking (< -1.5 m/s^2), car_stopped_or_braking, car_hazard_lights
  ego_stopped, ego_stopped_or_braking
  vehicle_between_car_and_stop_line, vehicle_between_ego_and_stop_line   any vehicle ahead on its own lane
  junction_has_traffic_light, junction_without_traffic_light   (the map's control)
  ego_traffic_light:green / amber / red / none                  the ego's signal (simulator)
  car_traffic_light:green / amber / red   X's road's signal: the ego's by the background knowledge of `hand_rules.
      tl_arm_bk` (same / opposite road = the ego's; left / right = the opposite); unknown without a signal
  car_closer_to_stop_line_than_ego     X's distance to its stop line below the ego's
  car_arrives_before_ego               distance / max(speed, 0.5 m/s) of X below the ego's (an order, not a time)
  car_distance_to_stop_line:<Xm, ego_distance_to_stop_line:<Xm
  label:<Action>                       X holds that label atom at t (e.g. label:HazLit, label:Stop)
Rules: `hand_rules` syntax (" & ", " | ", " unless ", ";", "name:="); --xf_rules @<name> for a saved set.

    ./run_roadpp_docker.sh --gpu 3 --jun_first_rules -- --exp sumo_maps_v8 --machine dgx-jing --run_id 20261125-v8_lab
Writes <output_dir>/sync/<date-time>_jun_first_<rule set | hash>/jun_first.md / .json and keyframes/fail|missed/.
"""
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import arm_former, config, hand_rules, step05, utils_data, utils_pipe

STOP_MS, BRAKE_MS2, MIN_MS = 0.3, -1.5, 0.5
HAZARD_BIT = 4                      # SUMO VEH_SIGNAL_BLINKER_EMERGENCY
EGOTL = {"red": 0, "amber": 1, "green": 2, "none": 3}
POSITIONS = {"own": "same_road_as_ego", "opp": "opposite_road", "left": "left_road", "right": "right_road"}

BOOL_LITS = [f"car_position:{p}" for p in POSITIONS.values()] + \
    ["car_same_lane_as_ego", "car_ahead_of_ego_same_lane", "car_stopped", "car_braking", "car_stopped_or_braking",
     "car_hazard_lights", "ego_stopped", "ego_stopped_or_braking", "vehicle_between_car_and_stop_line",
     "vehicle_between_ego_and_stop_line", "junction_has_traffic_light", "junction_without_traffic_light",
     "car_closer_to_stop_line_than_ego", "car_arrives_before_ego"] + \
    [f"ego_traffic_light:{c}" for c in EGOTL]
TL_LITS = [f"car_traffic_light:{c}" for c in ("green", "amber", "red")]
NUM_LIT = re.compile(r"!?(car_distance_to_stop_line|ego_distance_to_stop_line):<([0-9.]+)m")
LABEL_LIT = re.compile(r"!?label:([A-Za-z]+)")

XF_RULE_SETS = {
    # xf_basic (2026-11-30): X goes first when nothing holds it and the ego is held (or it is simply ahead)
    "xf_basic": {
        "rules": "ahead_same_lane:= car_ahead_of_ego_same_lane; "
                 "green_ego_red:= car_traffic_light:green & !ego_traffic_light:green & !car_stopped_or_braking; "
                 "free_earlier:= junction_without_traffic_light & car_arrives_before_ego & !car_stopped_or_braking & "
                 "!vehicle_between_car_and_stop_line; "
                 "green_earlier:= car_traffic_light:green & car_arrives_before_ego & !car_stopped_or_braking & "
                 "!vehicle_between_car_and_stop_line",
    },
}


def _bk_tl(ego_code, pos):
    """X's road's signal code from the ego's (`hand_rules.tl_arm_bk`): -1 unknown."""
    arm = {"own": "ego", "opp": "opp", "left": "left", "right": "right"}.get(pos)
    if arm is None or ego_code not in (0, 1, 2):
        return -1
    return int(hand_rules.tl_arm_bk(torch.tensor([ego_code]), arm)[0])


def video_rows(vid, video_atoms, boxes, world, num_atoms, classes_ok, angles, signalised):
    """Rows of one video: [(agent n, frame t, sumo id, features dict, label vector)] and per sumo id (truth, the
    video frame X enters or -1)."""
    X = step05.build_video_tensor(video_atoms, num_atoms)
    _vb, _cls, has = step05._agent_boxes(boxes, vid, video_atoms, X)
    agent_ids = step05.video_agent_ids(video_atoms)
    sumo = {n: (uid.split("-", 1)[1] if uid and "-" in uid else uid) for uid, n in agent_ids.items() if uid}
    first_in = {}
    for k, w in enumerate(world):
        for sid, v in w["veh"].items():
            if v["road"].startswith(":") and sid not in first_in:
                first_in[sid] = k
    ego_in = first_in.get("ego")
    rows, pairs = [], {}
    for t in range(1, min(X.shape[0], len(world) + 1)):
        w = world[t - 1]["veh"]
        e = w.get("ego")
        if e is None or not e["road"].endswith("2C"):
            continue
        ego_arm = arm_former.arm_of(e["road"])
        ego_code = arm_former.ego_tl(world[t - 1])
        e_dist = e["lane_len"] - e["lane_pos"]
        e_ahead = bool(arm_former.ahead_car(world[t - 1], "ego"))
        for n in torch.nonzero(has[t]).flatten().tolist():
            sid = sumo.get(n)
            v = w.get(sid) if sid else None
            if v is None or v["cls"] not in classes_ok or not v["road"].endswith("2C"):
                continue
            ci = arm_former.arm_class(v["road"], ego_arm, angles)
            pos = arm_former.CLASSES[ci] if 0 <= ci < len(arm_former.CLASSES) else None
            x_dist = v["lane_len"] - v["lane_pos"]
            same_lane = v["lane"] == e["lane"]
            f = {**{f"car_position:{p}": pos == k for k, p in POSITIONS.items()},
                 "car_same_lane_as_ego": same_lane,
                 "car_ahead_of_ego_same_lane": same_lane and v["lane_pos"] > e["lane_pos"],
                 "car_stopped": v["speed"] < STOP_MS, "car_braking": v.get("acc", 0.0) < BRAKE_MS2,
                 "car_stopped_or_braking": v["speed"] < STOP_MS or v.get("acc", 0.0) < BRAKE_MS2,
                 "car_hazard_lights": bool(v.get("signals", 0) & HAZARD_BIT),
                 "ego_stopped": e["speed"] < STOP_MS,
                 "ego_stopped_or_braking": e["speed"] < STOP_MS or e.get("acc", 0.0) < BRAKE_MS2,
                 "vehicle_between_car_and_stop_line": bool(arm_former.ahead_car(world[t - 1], sid)),
                 "vehicle_between_ego_and_stop_line": e_ahead,
                 "junction_has_traffic_light": bool(signalised),
                 "junction_without_traffic_light": not signalised,
                 "car_closer_to_stop_line_than_ego": x_dist < e_dist,
                 "car_arrives_before_ego": x_dist / max(v["speed"], MIN_MS) < e_dist / max(e["speed"], MIN_MS),
                 **{f"ego_traffic_light:{c}": ego_code == i for c, i in EGOTL.items()},
                 "car_tl": _bk_tl(ego_code, pos) if signalised else -1,
                 "car_distance_to_stop_line": x_dist, "ego_distance_to_stop_line": e_dist}
            rows.append((n, t, sid, f, X[t, n].clone()))
            if sid not in pairs:
                x_in = first_in.get(sid)
                if x_in is not None and x_in >= t - 1 and (ego_in is None or x_in < ego_in):
                    y = 1
                elif ego_in is not None and (x_in is None or ego_in <= x_in):
                    y = 0
                else:
                    y = -1
                pairs[sid] = (y, x_in + 1 if x_in is not None else -1)
    return rows, pairs


def build(split, atom_dir, dataset, num_atoms, max_videos, classes_ok, index):
    """The table of a split: meta (rows, 3) [video index, agent, frame], y (rows,) the pair's truth (1 / 0 / -1),
    event (rows,) the video frame X enters (-1 none), feats {name: (rows,) tensor}, labels (rows, num_atoms) bool,
    pair (rows,) pair index, vids, pairs [(video index, sumo id)]."""
    atoms = utils_data.load_json(atom_dir / f"{split}_atoms_compressed.json")
    boxes = torch.load(atom_dir / f"{split}_boxes.pt", map_location="cpu")
    vids = sorted(atoms)[:max_videos or None]
    meta, ys, events, feats, labs, pair_idx, keys = [], [], [], [], [], [], {}
    for v, vid in enumerate(tqdm(vids, desc=f"{split}: rows")):
        world = arm_former.load_world(str(dataset), vid)
        entry = index["maps"].get(index["videos"].get(vid)) or {}
        signalised = (entry.get("spec", entry).get("control") == "traffic_light")
        angles = arm_former.map_angles(dataset, vid, index)
        rows, pairs = video_rows(vid, atoms[vid], boxes, world, num_atoms, classes_ok, angles, signalised)
        for n, t, sid, f, lab in rows:
            y, ev = pairs[sid]
            meta.append((v, n, t))
            ys.append(y)
            events.append(ev)
            feats.append(f)
            labs.append(lab)
            pair_idx.append(keys.setdefault((v, sid), len(keys)))
    names = list(feats[0]) if feats else []
    return {"meta": torch.tensor(meta, dtype=torch.long).reshape(-1, 3), "y": torch.tensor(ys, dtype=torch.long),
            "event": torch.tensor(events, dtype=torch.long), "pair": torch.tensor(pair_idx, dtype=torch.long),
            "feats": {k: torch.tensor([f[k] for f in feats]) for k in names},
            "labels": torch.stack(labs) if labs else torch.zeros((0, num_atoms), dtype=torch.bool),
            "vids": vids, "pairs": list(keys)}


def literal_column(t, lit, label_actions):
    """(rows,) bool of one literal (`BOOL_LITS`, `TL_LITS`, `NUM_LIT`, `LABEL_LIT`, each optionally negated)."""
    neg, body = lit.startswith("!"), lit.lstrip("!")
    m = NUM_LIT.fullmatch(body)
    if body in BOOL_LITS:
        col = t["feats"][body].bool()
    elif body in TL_LITS:
        code = t["feats"]["car_tl"]
        hit = code == EGOTL[body.split(":")[1]]
        return ((code >= 0) & ~hit) if neg else hit
    elif m:
        col = t["feats"][m.group(1)].float() < float(m.group(2))
    elif LABEL_LIT.fullmatch(body):
        idx = label_actions.get(body.split(":")[1], [])
        col = t["labels"][:, idx].any(dim=1) if idx else torch.zeros(len(t["y"]), dtype=torch.bool)
    else:
        raise ValueError(f"unknown literal {lit!r}")
    return ~col if neg else col


def known_literals(spec):
    """Every literal name the spec may use (for `hand_rules.parse_rules`)."""
    lits = BOOL_LITS + TL_LITS + [m.group(0).lstrip("!") for m in NUM_LIT.finditer(spec)] + \
        [m.group(0).lstrip("!") for m in LABEL_LIT.finditer(spec)]
    return {p + x: None for x in lits for p in ("", "!")}


def evaluate(t, m, lead):
    """Per prediction (pair) numbers of the rows m: predictions (known truth), right ones, unknown ones, precision,
    recall of the pairs where X enters first predicted >= lead frames before X enters, of those with a row that
    early."""
    known = t["y"] >= 0
    pairs_m = set(t["pair"][m & known].tolist())
    right = set(t["pair"][m & known & (t["y"] == 1)].tolist())
    unknown = set(t["pair"][m & ~known].tolist())
    early = (t["y"] == 1) & (t["event"] >= 0) & (t["meta"][:, 2] <= t["event"] - lead)
    possible = set(t["pair"][early].tolist())
    caught = set(t["pair"][early & m].tolist())
    p = len(right) / max(len(pairs_m), 1)
    r = len(caught) / max(len(possible), 1)
    return {"predictions": len(pairs_m), "right": len(right), "unknown": len(unknown), "precision": p,
            "recall_pairs": len(possible), "caught": len(caught), "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9), "rows": int((m & known).sum())}


def render_cases(t, rules, labels, cols, dataset, atom_dir, out_dir, num, lead, rng):
    """Keyframes of num wrong predictions (fail: the first rule row of a pair where the ego entered first) and num
    misses (missed: the latest row lead frames before X enters); the right column at the reference frame: every
    rule's literals, the unsatisfied red."""
    from src.exp_roadpp.synth.sumo import render as sumo_render
    atoms = utils_data.load_json(atom_dir / "val_atoms_compressed.json")
    union = torch.zeros(len(t["y"]), dtype=torch.bool)
    for r in rules:
        union |= hand_rules.rule_holds(t, r, cols)
    fail, missed = {}, {}
    for i in torch.nonzero(union & (t["y"] == 0)).flatten().tolist():
        fail.setdefault(int(t["pair"][i]), i)
    caught = set(t["pair"][union].tolist())
    for i in torch.nonzero((t["y"] == 1) & (t["event"] >= 0)).flatten().tolist():
        p = int(t["pair"][i])
        if p not in caught and int(t["meta"][i, 2]) <= int(t["event"][i]) - lead:
            missed[p] = i
    cases = [("fail", i) for i in rng.sample(sorted(fail.values()), min(num, len(fail)))] + \
        [("missed", i) for i in rng.sample(sorted(missed.values()), min(num, len(missed)))]
    done = []
    for kind, i in cases:
        v, n, ref = t["meta"][i].tolist()
        vid = t["vids"][v]
        tube = {a: uid for uid, a in step05.video_agent_ids(atoms[vid]).items()}.get(n)
        case = f"{kind}_{vid}_a{n}_f{ref}"
        truth = "X enters first" if t["y"][i] == 1 else "the ego enters first"
        lines = []
        for r, lab in zip(rules, labels):
            parts = [(f"{lab}:", "black")] if lab else []
            for j, c in enumerate(r[0]):
                if j:
                    parts.append(("&", "black"))
                ok = bool(t["F"][i, [cols[x] for x in c]].any())
                parts.append((f"({' | '.join(c)})" if len(c) > 1 else c[0], "black" if ok else "red"))
            for e in r[1]:
                blk = bool(hand_rules._conj_holds({"F": t["F"][i:i + 1]}, e, cols)[0])
                parts += [("unless", "black"), (" & ".join(" | ".join(c) for c in e), "red" if blk else "black")]
            lines.append(parts)
        head = "predicted: X enters before the ego" if kind == "fail" else "missed: X enters before the ego"
        num_frames = len(sumo_render._video(Path(dataset), vid)[1]["frames"])     # as `jun_keyframes`
        for s in (-1, 0, 1, 2, 4):
            f = ref + int(round(s * 10))
            if not 1 <= f <= num_frames:
                continue
            sumo_render.render(Path(dataset), vid, f, out_dir / kind / case / f"{s:+g}s.png", highlight=tube,
                               title=f"{head}, {s:+g} s | truth: {truth}", cam_keep={tube},
                               title_rich=lines if s == 0 else None)
        done.append({"case": f"{kind}/{case}", "truth": truth})
        print(f"  {kind}/{case}")
    return done


def main():
    parser = utils_pipe.get_parser()
    parser.add_argument("--xf_rules", type=str, default="@xf_basic", help="rules (hand_rules syntax) or @<saved set>")
    parser.add_argument("--xf_train_videos", type=int, default=300, help="train videos (the first; 0: all)")
    parser.add_argument("--xf_val_videos", type=int, default=200, help="val videos (the first; 0: all)")
    parser.add_argument("--xf_classes", type=str, default="Car", help="classes of X (the simulator's), comma separated")
    parser.add_argument("--xf_lead", type=int, default=10, help="recall: a rule row this many frames before X "
                                                               "enters at least")
    parser.add_argument("--xf_vis", type=int, default=10, help="keyframes of this many val failures and misses")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id         # as `hand_rules` (get_step_05_input needs it)
    cfg = step05.get_cfg(config.get_step_05_input(args))
    unique_atoms = utils_data.load_json(cfg["unique_atoms_file"])
    num_atoms = len(unique_atoms)
    label_actions = {}
    for i, sig in enumerate(unique_atoms):
        label_actions.setdefault(step05._atom_name(sig).split(":")[-1], []).append(i)
    atom_dir = args.output_dir / "step_dataset_output" / "atoms"
    dataset = Path(args.dataset_path)
    index = json.loads((dataset / "meta" / "maps.json").read_text())
    set_name = args.xf_rules[1:] if args.xf_rules.startswith("@") else None
    spec = XF_RULE_SETS[set_name]["rules"] if set_name else args.xf_rules
    rules, labels = hand_rules.parse_rules(spec, known_literals(spec))
    lits = sorted({x for r in rules for x in hand_rules.rule_literals(r)})
    classes_ok = set(args.xf_classes.split(","))

    data = {}
    for sp, cap in (("train", args.xf_train_videos), ("val", args.xf_val_videos)):
        t = build(sp, atom_dir, dataset, num_atoms, cap, classes_ok, index)
        t["F"] = torch.stack([literal_column(t, x, label_actions) for x in lits], dim=1) if len(t["y"]) else \
            torch.zeros((0, len(lits)), dtype=torch.bool)
        data[sp] = t
    cols = {x: i for i, x in enumerate(lits)}

    out = []
    for r, lab in list(zip(rules, labels)) + [(None, None)]:
        res = {"rule": (f"[{lab}] " if lab else "") + hand_rules.rule_text(r) if r else "UNION of the rules"}
        for sp, t in data.items():
            if r is None:
                m = torch.zeros(len(t["y"]), dtype=torch.bool)
                for rr in rules:
                    m |= hand_rules.rule_holds(t, rr, cols)
            else:
                m = hand_rules.rule_holds(t, r, cols)
            res[sp] = evaluate(t, m, args.xf_lead)
        out.append(res)
    base = {sp: evaluate(t, torch.ones(len(t["y"]), dtype=torch.bool), args.xf_lead) for sp, t in data.items()}

    tag = set_name or hashlib.md5(spec.encode()).hexdigest()[:6]
    run_out = config.sync_dir(args, f"jun_first_{tag}")
    md = ["# Will car X enter the junction before the ego?", "",
          f"Rows: X ({args.xf_classes}) in view, X and the ego both on an incoming road (neither in the junction). "
          f"Truth (simulator): X enters before the ego (or X enters and the ego does not). One prediction per "
          f"(video, X): right iff X enters first; unknown (neither enters before the recorded states end) out of P. "
          f"Recall: pairs where X enters first with a rule row >= {args.xf_lead} frames before X enters, of those "
          f"with a row that early. Train {len(data['train']['vids'])} videos, val {len(data['val']['vids'])} videos.",
          "", "| split | rows | pairs (known) | X first | base P | unknown pairs |", "|---|---|---|---|---|---|"]
    for sp, b in base.items():
        md.append(f"| {sp} | {b['rows']} | {b['predictions']} | {b['right']} | {b['precision']:.3f} | {b['unknown']} |")
    md += ["", "| train P | train R | val P | val predictions (right / all) | val unknown | val R (caught / "
               "possible) | val F1 | rule |", "|---|---|---|---|---|---|---|---|"]
    for x in out:
        tr, va = x["train"], x["val"]
        md.append(f"| {tr['precision']:.3f} | {tr['recall']:.3f} | {va['precision']:.3f} | {va['right']} / "
                  f"{va['predictions']} | {va['unknown']} | {va['recall']:.3f} ({va['caught']} / "
                  f"{va['recall_pairs']}) | {va['f1']:.3f} | {x['rule']} |")
    (run_out / "jun_first.md").write_text("\n".join(md) + "\n")
    utils_data.save_json({"rules": spec, "classes": args.xf_classes, "lead": args.xf_lead, "base": base,
                          "results": out}, run_out / "jun_first.json")
    print("\n".join(md))
    if args.xf_vis > 0:
        done = render_cases(data["val"], rules, labels, cols, dataset, atom_dir, run_out / "keyframes",
                            args.xf_vis, args.xf_lead, random.Random(0))
        utils_data.save_json({"rules": spec, "cases": done}, run_out / "keyframes" / "cases.json")
    print(f"[Jun first] run folder (download it): {run_out}")


if __name__ == "__main__":
    main()
