"""Box predicate atoms (2026-12-03, step 2 of the box predicate invention): the observable approximations of the
hidden SUMO concepts that `box_invent.py` found (the concept teacher), as input atoms. Computed from the boxes only
(the step_dataset box file: the same on ROAD++), so they transfer; the SUMO truth only chose them.

Source: a box_invent predicates.json (--box_preds <path>). Kept: the concept entries of the row types in TYPES whose
test F1 beats the trivial F1 by >= MIN_GAIN. Atom "bp:<row type>_<concept>" holds on the agent of that row type at
frame t when the box predicate (one part, or an AND / OR of two) holds on its box quantities (`box_invent.VideoBoxes`).
The ego's atoms go on the ego agent (it has no box: its quantities are the scene's, read from the other boxes).

Onsets (--box_pred_onsets True, 2026-12-04): for the scene / distance concepts (ONSET_CONCEPTS: the junction, the
lead, the pedestrians in the path; not the ego's own speed / acceleration, which would restate the brake), how long
the predicate has held, in the age bins of `duration.py` (ONSET_RANGES): "bp:ego_to_junction_lt_15[0-10)" = the ego
came within ~15 m of the junction less than 1 s ago. The onset atoms made R1 learnable (a crossing that just began);
the distance-bound brakes (approach, car following, a pedestrian in the path) need the same "just became" form.
"""
import hashlib
import json

import torch

from src.exp_roadpp import box_depth, box_invent, box_oracle, duration

TYPES = ("ego",)             # the vehicle / pedestrian concepts barely beat the trivial F1 (quick run 2026-12-03)
MIN_GAIN = 0.1
ONSET_CONCEPTS = ("to_junction", "junction_reach", "in_junction", "after_junction", "lead_", "ped_")
ONSET_RANGES = [(0, 0), (0, 1), (0, 2), (2, 3), (4, 5)]     # bins of duration.BINS: [0-5) [0-10) [0-20) [10-40) [40+)


def _onset_concept(name):
    concept = name.split("_", 1)[1]
    return concept.startswith(ONSET_CONCEPTS)


def load(path, world_dir=None, onsets=False):
    """The kept predicates of a predicates.json: [{"name", "row_type", "parts", "op", "gain"}], sorted by name.
    A spec with oracle families (box_invent --bi_oracle, `box_oracle`) or oracle depth reads the SUMO world states of
    world_dir in `box_atoms` (the tag needs none: `step05.grid_tag` loads the spec without world_dir)."""
    spec = json.loads(open(path).read())
    oracle = list(spec.get("oracle") or [])
    depth = list(spec.get("depth") or [])
    quantities = box_invent.QUANTITIES + box_oracle.names(oracle) + box_depth.names(depth)
    if spec.get("quantities") != quantities:
        raise ValueError(f"{path}: made with another box_invent grammar ({spec.get('version')}); rerun box_invent")
    preds = []
    for p in spec["predicates"]:
        if "concept" not in p or p.get("row_type") not in TYPES or p.get("gain", 0) < MIN_GAIN:
            continue
        preds.append({"name": f"{p['row_type']}_{p['concept']}", "row_type": p["row_type"], "op": p["op"],
                      "parts": [(quantities.index(q["quantity"]), q["side"], float(q["cut"]))
                                for q in p["parts"]], "gain": p["gain"]})
    preds.sort(key=lambda p: p["name"])
    if not preds:
        raise ValueError(f"{path}: no concept predicate of the types {TYPES} with gain >= {MIN_GAIN}")
    return {"version": box_invent.VERSION, "path": str(path), "preds": preds, "oracle": oracle, "depth": depth,
            "onsets": [k for k, p in enumerate(preds) if _onset_concept(p["name"])] if onsets else [],
            "world_dir": str(world_dir) if (oracle or "oracle" in depth) and world_dir else None}


def tag(spec):
    """File tag: the version and a short hash of the kept predicates (other predicates, other data)."""
    key = json.dumps([[p["name"], p["op"], p["parts"]] for p in spec["preds"]] + list(spec.get("oracle") or [])
                     + [f"z{d}" for d in spec.get("depth") or []])
    return f"_bp{spec['version']}{hashlib.md5(key.encode()).hexdigest()[:6]}" + ("o" if spec.get("onsets") else "")


def vocabulary(spec):
    """The predicates, then their onset atoms (predicate by predicate, range by range)."""
    out = [["pred", "boxp", "boxp_label", p["name"], "agent_class_label", "bp"] for p in spec["preds"]]
    for k in spec.get("onsets") or []:
        out += [["pred", "boxp", "boxp_label", spec["preds"][k]["name"] + duration.range_name(i, j),
                 "agent_class_label", "bp"] for i, j in ONSET_RANGES]
    return out


def num_atoms(spec):
    return len(spec["preds"]) + len(spec.get("onsets") or []) * len(ONSET_RANGES)


def holds(q, pred):
    """Whether a predicate holds on one quantity vector (nan: false)."""
    vals = []
    for qi, side, cut in pred["parts"]:
        x = q[qi]
        vals.append(x == x and (x < cut if side == "<" else x > cut))
    if pred["op"] == "or":
        return any(vals)
    return all(vals)


def box_atoms(spec, tubes, agent_ids, T, N, video_id=None):
    """(T, N, num_atoms) bool box predicate atoms of one video: tubes = its box file entry, agent_ids {tube_uid: n}
    of `step05.video_agent_ids` (None: the ego); video_id: needed by a spec with oracle families."""
    out = torch.zeros((T, N, len(spec["preds"])), dtype=torch.bool)
    vb = box_invent.VideoBoxes(tubes or {})
    vo = vd = None
    oracle, depth = spec.get("oracle") or [], spec.get("depth") or []
    if oracle or depth:
        if video_id is None:
            raise ValueError("box_atoms: an oracle / depth spec needs the video id")
        if (oracle or "oracle" in depth) and not spec.get("world_dir"):
            raise ValueError(f"{spec['path']}: oracle families {oracle} / depth {depth} need the SUMO world states "
                             "(world_dir)")
        frames = box_oracle.load_world(spec["world_dir"], video_id) if spec.get("world_dir") else None
        vo = box_oracle.VideoOracle(frames, vb, video_id, oracle) if oracle else None
        vd = box_depth.VideoDepth(vb, depth, frames, video_id) if depth else None
    by_type = {}
    for k, p in enumerate(spec["preds"]):
        by_type.setdefault(p["row_type"], []).append((k, p))
    for uid, n in agent_ids.items():
        if n is None or n >= N:
            continue
        tp = vb.row_type(uid) if uid is not None else "ego"
        preds = by_type.get(tp)
        if not preds:
            continue
        frames = range(T) if uid is None else [int(f) for f in vb.tubes[uid][1] if 0 <= f < T] \
            if uid in vb.tubes else []
        for t in frames:
            q = (vb.quantities(uid, t) + (vo.quantities(uid, t) if vo else [])
                 + (vd.quantities(uid, t) if vd else []))
            for k, p in preds:
                if holds(q, p):
                    out[t, n, k] = True
    if spec.get("onsets"):
        out = torch.cat([out, duration.age_atoms(out[:, :, spec["onsets"]], ONSET_RANGES)], dim=2)
    return out
