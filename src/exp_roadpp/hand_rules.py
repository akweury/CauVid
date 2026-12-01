"""Hand-written rules of one head, evaluated on train and val (2026-11-28).

A rule is conditions joined by " & ", a condition one literal as `step05_mine.literal_text` writes it
("Car:IncomLane(own)@1", "!Car:Stop(own)@2", "veh:Jun(other)@1") or several joined by " | " (any of them; brackets
optional); " unless " followed by such a conjunction drops the rows where that holds (several allowed: "A & B
unless C & D unless E" = A & B & !(C & D) & !E); rules are separated by ";", an optional "name:=" labels a rule.
Box literals (2026-11-28; no atom says this, read from the agent's GT box at the row's frame t, `box_columns`):
  box:edge_left / box:edge_right / box:edge_bottom  the box's side within --hr_edge of that image border;
  box:to_left / box:to_right / box:to_bottom        over the last --hr_move frames the box centre moved left / right,
                                                    its bottom moved down (by more than 0.002 of the image);
  box:leaving   (edge_left & to_left) | (edge_right & to_right) | (edge_bottom & to_bottom): leaving the image;
  box:h_grow    over the last --hr_move frames the box height grew (the width does not matter);
  box:new       a box at t but none at t - --hr_move: the agent just appeared (no history; its negated shape and
                state literals hold without saying anything);
  box:lower_left the box centre in the image's lower left quarter (x < 0.5, y > 0.5; 2026-11-28);
  the edge literals, box:new and box:lower_left need only the box at t, the others also the box at t - --hr_move;
each also negated ("!box:leaving"; false where the agent has no box at t or t - --hr_move).
Traffic light size (2026-11-28): the height (share of the image height) of the largest "TL" box at the row's frame;
  literals "tl:h>=0.03", "tl:h<0.2" (any number; false without a traffic light in view) and "tl:none" / "tl:any".
Readable names (2026-11-30): the simulator / arm literals below also have full names (`READABLE`, e.g. incgt:lane =
car_on_incoming_lane); rules may use either, reports and keyframes print the full ones.
Junction literals (2026-11-28, the user: without a traffic light, Car:Jun only where a junction is seen):
  jun:pred  the junction-in-view model of `jun_visible` (atoms only, no_jun variant; run --jun_visible first);
  jun:seen  the simulator's truth (>= its min_px of a junction surface in the image; the upper bound);
  each also negated ("!jun:pred").
Arm literals (2026-11-28, the user: which arm of the junction the car is on, relative to the ego's):
  arm:own / arm:opp / arm:left / arm:right / arm:jun  predicted by the `arm_former` scene Transformer
      (rule_lab/arm_former_scene.pt; run --arm_former first) over the agents of the row's frame;
  armgt:<class>  the simulator's arm (the upper bound; unknown after the ego left the junction);
  each also negated ("!arm:own": the arm known and not own); unknown (no box, not a vehicle): both False.
Leader literal (2026-11-28, the user; simulator truth, a test before a predicted version):
  leadgt:waiting  the car has a vehicle ahead on its own incoming lane within `arm_former.LEAD_M` m (free gap) that
      has not entered the junction (the ego counts); "!leadgt:waiting": on an incoming lane without one; unknown
      (not on an incoming edge, e.g. already in the junction or leaving it): both False.
  slowgt:approach  the car is on its incoming edge (not in the junction yet) and stopped (< 0.3 m/s) or braking
      (< -1.5 m/s^2), the simulator's instantaneous values (2026-11-28, the user: it will not enter); negated: on the
      incoming edge, neither; unknown as leadgt.
  stopgt:approach  the car is on its incoming edge and stopped (< 0.3 m/s): waiting before the junction.
  aheadgt:car  any vehicle between the car and the stop line on its own incoming lane (no distance limit).
  jtlgt:yes / jtlgt:none  the junction is signalised or not (the map's control).
  egojungt:before  the ego is still before the junction (on its incoming edge).
  tl_arm_<ego|opp|left|right>:<green|amber|red>  the arm's signal: the ego's (egotlgt) by the background knowledge
      opp = ego, left = right = the opposite (`tl_arm_bk`); unknown on unsignalised junctions or without the ego's signal.
  incgt:lane  the car is on an incoming edge ("<arm>2C"; on the single-junction maps it will enter the junction, every
      route is <arm>2C C2<arm>); "!incgt:lane": on another edge (outgoing, or inside the junction).
  The table "traffic light size" gives the precision of the at-risk rows (and of the first rule's rows) per decile
  of that height (train deciles) and without a traffic light, to choose the range. Per rule on the head's at-risk rows (as
`pair_table`): rows, precision, row recall, onsets, onset recall, and its negative rows by what the agent does
(`pair_table.fp_classes`: early / later / after / never). Last: the union of the rules (the head predicted if any
holds). An unknown literal stops with the closest names.
Known outcomes only (2026-11-28, the user): a row without a hit where the agent leaves the view within the hit window
is dropped from every number (base P, rule P, failures, traffic light table); onset recall is unchanged (hits are
known).
Failures (negative rows, 2026-11-28, the user): is it the timing (the agent does the head, but earlier / later than the
hit window: early, later, after) or does the agent do something else (never)? For the "never" rows: the agent's
label atoms of its own class (not the head) that switch on within the hit window and within the horizon, as shares
of those rows ("nothing new": none switches on).

    ./run_roadpp_docker.sh --gpu 3 --hand_rules -- --exp sumo_maps_v8 --machine dgx-jing --shape_phases True \\
        --run_id 20261125-v8_lab --hr_head Car:Jun
Every run writes one folder <output_dir>/sync/<date-time>_hand_<head>_<rule set name | rule hash>[_eventual]/:
hand_<head>.md / .json and keyframes/fail|missed/ (--hr_vis val failures and misses of the union,
`jun_keyframes`) with keyframes/cases.json.
"""
import bisect
import difflib
import hashlib
import random
import re
import types
from pathlib import Path

import torch
from tqdm import tqdm

from src.exp_roadpp import arm_former, config, geo3d, jun_visible, step05, step05_mine, utils_data, utils_pipe
from src.exp_roadpp.pair_table import collect, fp_classes, split_tables

# Car:Jun (the car enters the junction within the hit window): hypotheses from the length-1 table
# Saved rule sets: --hr_rules @<name> (also --kf_rule); each with the scope it was evaluated on (--hr_scope @<name>
# takes it too). car_jun_side_gt (2026-11-29, the user): Car:Jun of the cars on the left / right arm, with the
# simulator's truth (armgt, stopgt); evaluated with --hr_eventual True (no timing, outcomes the video shows only,
# onsets with the agent in view the --hr_lead frames before): val 200 videos, onset recall 0.933 (28 / 30).
RULE_SETS = {
    "car_jun_side_gt": {
        "rules": "left_move:= armgt:left & box:to_right unless box:lower_left & box:to_left & box:to_bottom; "
                 "right_move:= armgt:right & box:to_left unless box:lower_left & box:to_left & box:to_bottom; "
                 "side_wait:= (armgt:left | armgt:right) & stopgt:approach",
        "scope": "(armgt:left | armgt:right)",
    },
    # car_jun_best_gt (2026-11-29, the user: the best so far, truth atoms): every arm on an incoming lane; own arm only
    # within 10 m of the stop line; no vehicle waiting ahead on the lane (leadgt). --hr_eventual True, val 200 videos:
    # P 0.260 (base 0.172), onset recall 0.993 (133 / 134); per arm P own 0.435, opp 0.304, left / right 0.119
    "car_jun_best_gt": {
        "rules": "own_10_free:= armgt:own & incgt:lane & distgt:<10m & !leadgt:waiting; "
                 "opp_free:= armgt:opp & incgt:lane & !leadgt:waiting; "
                 "side_free:= (armgt:left | armgt:right) & incgt:lane & !leadgt:waiting",
        "scope": "",
    },
    # car_jun_all_pred (2026-11-29, the user): car_jun_all_gt with the predicted atoms (arm_former heads) instead of
    # the simulator's: arm:<class>, inc:lane, stop:approach
    "car_jun_all_pred": {
        "rules": "left_move:= arm:left & box:to_right unless box:lower_left & box:to_left & box:to_bottom; "
                 "right_move:= arm:right & box:to_left unless box:lower_left & box:to_left & box:to_bottom; "
                 "side_wait:= (arm:left | arm:right) & stop:approach; "
                 "own_ahead:= arm:own & inc:lane; "
                 "opp_ahead:= arm:opp & inc:lane",
        "scope": "",
    },
    # car_jun_all_gt (2026-11-29, the user): car_jun_side_gt plus the own-arm and opposite-arm cars on an incoming
    # lane (incgt:lane: on the single-junction maps such a car will enter); all Car:Jun, no scope
    "car_jun_all_gt": {
        "rules": "left_move:= armgt:left & box:to_right unless box:lower_left & box:to_left & box:to_bottom; "
                 "right_move:= armgt:right & box:to_left unless box:lower_left & box:to_left & box:to_bottom; "
                 "side_wait:= (armgt:left | armgt:right) & stopgt:approach; "
                 "own_ahead:= armgt:own & incgt:lane; "
                 "opp_ahead:= armgt:opp & incgt:lane",
        "scope": "",
    },
    # car_jun_formal_gt (2026-11-30, the user): the formal rules, simulator truth. Common to every arm, the car
    # approaches freely: on its incoming lane, moving and not braking (!slowgt), no vehicle at all between it and the
    # stop line (!aheadgt). Then it enters the junction if the junction has no signal (free), or its arm's signal is
    # green (green_<arm>; tl_arm_* from the ego's signal and the background knowledge `tl_arm_bk`)
    "car_jun_formal_gt": {
        "rules": "free:= car_on_incoming_lane & !car_stopped_or_braking_before_junction & "
                 "!vehicle_between_car_and_stop_line & junction_without_traffic_light; "
                 "green_ego:= car_position:same_road_as_ego & car_on_incoming_lane & "
                 "!car_stopped_or_braking_before_junction & !vehicle_between_car_and_stop_line & "
                 "traffic_light_ego_road:green; "
                 "green_opp:= car_position:opposite_road & car_on_incoming_lane & "
                 "!car_stopped_or_braking_before_junction & !vehicle_between_car_and_stop_line & "
                 "traffic_light_opposite_road:green; "
                 "green_left:= car_position:left_road & car_on_incoming_lane & "
                 "!car_stopped_or_braking_before_junction & !vehicle_between_car_and_stop_line & "
                 "traffic_light_left_road:green; "
                 "green_right:= car_position:right_road & car_on_incoming_lane & "
                 "!car_stopped_or_braking_before_junction & !vehicle_between_car_and_stop_line & "
                 "traffic_light_right_road:green",
        "scope": "ego_before_junction",     # the ego not in the junction yet: no prediction afterwards
    },
    # car_jun_formal_head_gt (2026-11-30, the user: a queue-head start rule for the recall): car_jun_formal_gt plus the
    # car stopped at the head of its queue (stopped on the incoming lane, no vehicle between it and the stop line), on
    # any signal. Not "and green": the formal_gt misses (val) start 8 frames before entering, the light turns green 8 -
    # 9 frames before, under the --hr_lead 10 frames a rule has to fire; the queue head waiting will enter eventually.
    # head_tl / head_free split by junction control to read the precision of each.
    "car_jun_formal_head_gt": {
        "rules": None,                  # car_jun_formal_gt's rules plus head_tl / head_free (set below)
        "scope": "ego_before_junction",
    },
}
RULE_SETS["car_jun_formal_head_gt"]["rules"] = RULE_SETS["car_jun_formal_gt"]["rules"] + "; " \
    "head_tl:= car_on_incoming_lane & car_stopped_before_junction & !vehicle_between_car_and_stop_line & " \
    "junction_has_traffic_light; " \
    "head_free:= car_on_incoming_lane & car_stopped_before_junction & !vehicle_between_car_and_stop_line & " \
    "junction_without_traffic_light"
# car_jun_near_gt (2026-11-30, the user: predict Car:Jun only when the car is near the junction, otherwise not):
# every rule of car_jun_formal_head_gt also needs the car within NEAR_M of its stop line. 20 m: the recall needs a rule
# row >= --hr_lead 10 frames (1 s) before the onset, at most ~10 - 14 m at these maps' speeds.
NEAR_M = 20
RULE_SETS["car_jun_near_gt"] = {
    "rules": "; ".join(f"{r.strip()} & distance_to_stop_line:<{NEAR_M}m"
                       for r in RULE_SETS["car_jun_formal_head_gt"]["rules"].split(";") if r.strip()),
    "scope": RULE_SETS["car_jun_formal_head_gt"]["scope"],
}
# (2026-11-30, the user: no car_closest_to_junction_on_its_road; head_tl with the light, or without head_tl; the 20 m
# and --hr_tail kept) car_jun_near_tl_gt: car_jun_near_gt with head_tl split per road, each needing that road's green;
# car_jun_near_nohead_gt: car_jun_near_gt without head_tl
_NEAR_RULES = [r.strip() for r in RULE_SETS["car_jun_near_gt"]["rules"].split(";") if r.strip()]
_HEAD_TL = "car_position:{p} & car_on_incoming_lane & car_stopped_before_junction & " \
           f"!vehicle_between_car_and_stop_line & traffic_light_{{r}}:green & distance_to_stop_line:<{NEAR_M}m"
RULE_SETS["car_jun_near_tl_gt"] = {
    "rules": "; ".join([r for r in _NEAR_RULES if not r.startswith("head_tl:=")] +
                       [f"head_tl_{a}:= " + _HEAD_TL.format(p=p, r=r)
                        for a, p, r in (("ego", "same_road_as_ego", "ego_road"), ("opp", "opposite_road", "opposite_road"),
                                        ("left", "left_road", "left_road"), ("right", "right_road", "right_road"))]),
    "scope": RULE_SETS["car_jun_near_gt"]["scope"],
}
RULE_SETS["car_jun_near_nohead_gt"] = {
    "rules": "; ".join(r for r in _NEAR_RULES if not r.startswith("head_tl:=")),
    "scope": RULE_SETS["car_jun_near_gt"]["scope"],
}
# Ablations of vehicle_between_car_and_stop_line (2026-11-30, the user; hard to predict from boxes: about half of the
# true leaders have no box, the lane of the side roads cannot be told): car_jun_near_nohead_noahead_moving_gt drops it
# from the moving rules (free, green_*; a moving car behind a leader enters eventually too), keeps it in head_free (the
# queue head); car_jun_near_nohead_noahead_gt drops it from every rule.
_NOHEAD_RULES = [r.strip() for r in RULE_SETS["car_jun_near_nohead_gt"]["rules"].split(";") if r.strip()]
_NO_AHEAD = " & !vehicle_between_car_and_stop_line"
RULE_SETS["car_jun_near_nohead_noahead_moving_gt"] = {
    "rules": "; ".join(r if r.startswith("head_free:=") else r.replace(_NO_AHEAD, "") for r in _NOHEAD_RULES),
    "scope": RULE_SETS["car_jun_near_nohead_gt"]["scope"],
}
RULE_SETS["car_jun_near_nohead_noahead_gt"] = {
    "rules": "; ".join(r.replace(_NO_AHEAD, "") for r in _NOHEAD_RULES),
    "scope": RULE_SETS["car_jun_near_nohead_gt"]["scope"],
}
# car_jun_near_first_gt (2026-11-30, the user: of several cars on one arm only the closest to the junction is
# predicted to enter, the others not): car_jun_near_gt, every rule also needs car_closest_to_junction_on_its_road
RULE_SETS["car_jun_near_first_gt"] = {
    "rules": "; ".join(f"{r.strip()} & car_closest_to_junction_on_its_road"
                       for r in RULE_SETS["car_jun_near_gt"]["rules"].split(";") if r.strip()),
    "scope": RULE_SETS["car_jun_near_gt"]["scope"],
}


# Readable literal names (2026-11-30, the user: every predicate name clear and full). Rules may use either name; the
# code computes on the short internal one (`to_internal`), reports and keyframes print the readable one
# (`to_readable`). Simulator truth unless "predicted_" (the arm_former heads). "road" = an arm of the junction.
_POSITIONS = {"own": "same_road_as_ego", "opp": "opposite_road", "left": "left_road", "right": "right_road",
              "jun": "in_junction"}
READABLE = {
    "incgt:lane": "car_on_incoming_lane",                            # on a road into the junction, not in it yet
    "stopgt:approach": "car_stopped_before_junction",                # on the incoming lane, speed < 0.3 m/s
    "slowgt:approach": "car_stopped_or_braking_before_junction",     # ... or deceleration > 1.5 m/s^2
    "aheadgt:car": "vehicle_between_car_and_stop_line",              # any vehicle ahead on its lane, any distance
    "leadgt:waiting": "vehicle_ahead_within_20m",                    # a vehicle ahead on its lane within 20 m
    "jtlgt:yes": "junction_has_traffic_light",
    "jtlgt:none": "junction_without_traffic_light",
    "egojungt:before": "ego_before_junction",
    "jun:seen": "junction_in_view",                                  # the simulator: junction surface in the image
    "jun:pred": "predicted_junction_in_view",                        # the `jun_visible` model
    "nn_jun": "neural_car_jun_probability",                          # the arm_former jun baseline (nn_jun:>=p)
    "jun:lab": "junction_in_view_by_labels",                         # another agent has the Jun label now
    "jun:lab2s": "junction_in_view_by_labels_2s",                    # ... at some frame of the last 2 s
    "firstgt:road": "car_closest_to_junction_on_its_road",        # no vehicle on its incoming road (any lane) closer
    "egomovgt:yes": "ego_moving",
    "oppmovgt:yes": "opposite_road_vehicle_moving",
    "inc:lane": "predicted_car_on_incoming_lane",
    "stop:approach": "predicted_car_stopped_before_junction",
    "slow:approach": "predicted_car_stopped_or_braking_before_junction",   # predicted stop | the Brake label
    "between:car": "predicted_vehicle_between_car_and_stop_line",   # `arm_former.between_symbolic`
    "near:yes": f"predicted_distance_to_stop_line:<{NEAR_M}m",       # predicted incoming lane & the near head
    "vjtl:yes": "video_junction_has_traffic_light",                  # a TL box seen up to now
    "vjtl:none": "video_junction_without_traffic_light",
    **{f"vtl:{c}": f"video_ego_traffic_light:{c}" for c in ("green", "amber", "red")},
    **{f"vtl_arm_{a}:{c}": f"video_traffic_light_{r}:{c}" for a, r in (("ego", "ego_road"), ("opp", "opposite_road"),
                                                                     ("left", "left_road"), ("right", "right_road"))
       for c in ("green", "amber", "red")},
    **{f"egotlgt:{c}": f"ego_traffic_light:{c}" for c in ("green", "amber", "red", "none")},
    **{f"tl_arm_{a}:{c}": f"traffic_light_{r}:{c}" for a, r in (("ego", "ego_road"), ("opp", "opposite_road"),
                                                               ("left", "left_road"), ("right", "right_road"))
       for c in ("green", "amber", "red")},
    **{f"armgt:{k}": f"car_position:{v}" for k, v in _POSITIONS.items()},
    **{f"arm:{k}": f"predicted_car_position:{v}" for k, v in _POSITIONS.items()},
    "distgt:<": "distance_to_stop_line:<",                           # distance_to_stop_line:<10m
    "leavegt:<": "leaves_view_within:<",                             # leaves_view_within:<1s
}


# (2026-12-01, the user) the general arm_former heads (`arm_former.HEADS`, current state only, none a ROAD++ label)
# as literals: af_<head>:<class> predicted (`ArmPredictor.head_rows`; unknown outside the head's domain),
# afgt_<head>:<class> the simulator's (`ArmPredictor.head_truth_rows`); "!..." known and another class. lane and
# conflict left out (2026-12-01 arm_former: balanced accuracy 0.54 / 0.57).
AF_HEADS = {"out": "car_on_outgoing_lane", "speed": "car_speed", "accel": "car_accelerating",
            "ahead": "vehicle_ahead_on_lane", "lead20": "vehicle_ahead_on_lane_within_20m",
            "lead_stop": "vehicle_ahead_on_lane_stopped", "first": "car_first_on_its_road",
            "ped_front": "pedestrian_on_crossing_ahead", "dist": "distance_band_to_stop_line",
            "ego_before": "ego_approaching_junction", "ego_dist": "ego_distance_band"}
AF_LITS = [f"{p}{k}_{h}:{c}" for k in ("af", "afgt") for h in AF_HEADS for c in arm_former.HEADS[h] for p in ("", "!")]
READABLE.update({**{f"af_{h}": f"predicted_{v}" for h, v in AF_HEADS.items()},
                 **{f"afgt_{h}": v for h, v in AF_HEADS.items()}})


# (2026-12-01, the user: method 1, ground-plane geometry) geo_<k>:<class>: `geo3d` from the boxes and the labels, no
# model; the same code on SUMO and roadpp
GEO_LITS = [f"{p}{k}:{c}" for k, cs in geo3d.LITS.items() for c in cs for p in ("", "!")]
READABLE.update({"geo_dist": "camera_distance_band", "geo_ahead": "geometric_vehicle_ahead_on_lane",
                 "geo_lead20": "geometric_vehicle_ahead_within_20m", "geo_lead_stop": "geometric_vehicle_ahead_stopped"})


# (2026-12-01, the user: rules on roadpp without any model) lab:<Label>: the row's agent holds the label (action or
# location, any of its atoms) at the row's frame; "!lab:<Label>": it does not. From the label atoms only, the same on
# SUMO and roadpp. Not the junction label (the head of Car:Jun).
LAB_NAMES = ("Stop", "Brake", "MovAway", "MovTow", "Mov", "TurLft", "TurRht", "MovLft", "MovRht", "IncatLft",
             "IncatRht", "HazLit", "XingFmLft", "XingFmRht", "VehLane", "OutgoLane", "IncomLane", "LftPav", "RhtPav",
             "parking", "LftParking", "rightParking", "BusStop", "xing")
LAB_LITS = [f"{p}lab:{x}" for x in LAB_NAMES for p in ("", "!")]
READABLE.update({f"lab:{x}": f"has_label_{x}" for x in LAB_NAMES})


# (2026-12-01, the user: the direction model as a predicate) dir:<same / opposite / crossing>: the direction of the
# row's vehicle relative to the ego, the class of `dir_model` (rule_lab/dir_model.pkl of this experiment, trained on
# the human labels of roadpp; inputs: the box over the last second and the labels at t); "!dir:<d>": known and
# another class; unknown without a box
DIR_CLASSES = ("same", "opposite", "crossing")
DIR_LITS = [f"{p}dir:{d}" for d in DIR_CLASSES for p in ("", "!")]
READABLE["dir"] = "predicted_direction"


def af_head(x):
    """("af" / "afgt", head) of an AF_LITS literal, None for another literal."""
    kind = x.lstrip("!").split(":")[0]
    k, _, h = kind.partition("_")
    return (k, h) if k in ("af", "afgt") and h in AF_HEADS else None


def _swap(text, table):
    """text with every literal name of table (from -> to) replaced, whole names only (longest first)."""
    for a in sorted(table, key=len, reverse=True):
        end = "" if a.endswith("<") else r"(?![\w])"
        text = re.sub(r"(?<![\w:])" + re.escape(a) + end, table[a], text)
    return text


def to_internal(text):
    """A rules spec with the readable names (`READABLE`) as the internal ones."""
    return _swap(text, {v: k for k, v in READABLE.items()})


def to_readable(text):
    """A rule text (or spec) with the internal names as the readable ones."""
    return _swap(text, READABLE)


def resolve(text, key):
    """A saved rule set's rules / scope (key) for "@<name>", else text itself; internal literal names."""
    if text and text.startswith("@"):
        name = text[1:]
        if name not in RULE_SETS:
            raise ValueError(f"unknown rule set {name!r}; saved: {sorted(RULE_SETS)}")
        return to_internal(RULE_SETS[name][key])
    return to_internal(text) if text else text



# car_jun_near_nohead_pred12 (2026-11-30, the user: replace the simulator facts by predictions, steps 1 - 2):
# car_jun_near_nohead_gt with the car's position / incoming lane / stopped / stopped-or-braking predicted (arm_former
# heads, the Brake label) and the traffic light facts read from the video's TL labels. Still simulator truth:
# vehicle_between_car_and_stop_line, distance_to_stop_line, the scope ego_before_junction.
_PRED12 = {**{f"car_position:{v}": f"predicted_car_position:{v}" for v in _POSITIONS.values()},
           "car_on_incoming_lane": "predicted_car_on_incoming_lane",
           "car_stopped_before_junction": "predicted_car_stopped_before_junction",
           "car_stopped_or_braking_before_junction": "predicted_car_stopped_or_braking_before_junction",
           "junction_has_traffic_light": "video_junction_has_traffic_light",
           "junction_without_traffic_light": "video_junction_without_traffic_light",
           **{f"traffic_light_{r}:{c}": f"video_traffic_light_{r}:{c}"
              for r in ("ego_road", "opposite_road", "left_road", "right_road") for c in ("green", "amber", "red")}}
RULE_SETS["car_jun_near_nohead_pred12"] = {
    "rules": _swap(RULE_SETS["car_jun_near_nohead_gt"]["rules"], _PRED12),
    "scope": RULE_SETS["car_jun_near_nohead_gt"]["scope"],
}
# car_jun_near_nohead_pred123 (2026-11-30, the user: replace vehicle_between_car_and_stop_line by symbolic rules):
# car_jun_near_nohead_pred12 with predicted_vehicle_between_car_and_stop_line (`arm_former.between_symbolic`: another
# vehicle of the same predicted road on an incoming lane, closer to the junction in the image, on the same lane by its
# box; only vehicles with a box)
RULE_SETS["car_jun_near_nohead_pred123"] = {
    "rules": _swap(RULE_SETS["car_jun_near_nohead_pred12"]["rules"],
                   {"vehicle_between_car_and_stop_line": "predicted_vehicle_between_car_and_stop_line"}),
    "scope": RULE_SETS["car_jun_near_nohead_gt"]["scope"],
}
# (2026-11-30, the user: every simulator fact with a predicted substitute replaced; then distance_to_stop_line by the
# arm_former head "near") car_jun_near_nohead_noahead_pred12: car_jun_near_nohead_noahead_gt with `_PRED12`; still
# simulator truth: distance_to_stop_line, the scope ego_before_junction. car_jun_near_nohead_noahead_pred: also the
# distance predicted; only the scope is truth.
RULE_SETS["car_jun_near_nohead_noahead_pred12"] = {
    "rules": _swap(RULE_SETS["car_jun_near_nohead_noahead_gt"]["rules"], _PRED12),
    "scope": RULE_SETS["car_jun_near_nohead_noahead_gt"]["scope"],
}
RULE_SETS["car_jun_near_nohead_noahead_pred"] = {
    "rules": _swap(RULE_SETS["car_jun_near_nohead_noahead_pred12"]["rules"],
                   {f"distance_to_stop_line:<{NEAR_M}m": f"predicted_distance_to_stop_line:<{NEAR_M}m"}),
    "scope": RULE_SETS["car_jun_near_nohead_noahead_gt"]["scope"],
}
# (2026-11-30, the user: the scope ego_before_junction replaced by the junction in view, the JunVisibility model)
# *_jv: the same rules, scope predicted_junction_in_view; nothing is simulator truth in car_jun_near_nohead_noahead_pred_jv.
# Not the same set of frames: the junction can be in view after the ego entered it.
for _k in ("car_jun_near_nohead_noahead_pred12", "car_jun_near_nohead_noahead_pred"):
    RULE_SETS[_k + "_jv"] = {"rules": RULE_SETS[_k]["rules"], "scope": "predicted_junction_in_view"}
# (2026-11-30, the user: stopped cars are never predicted) *_nostop: without head_free (the only rule that predicted
# a stopped car); car_jun_near_nohead_noahead_pred_jv_nostop uses no simulator truth.
for _k in ("car_jun_near_nohead_noahead_gt", "car_jun_near_nohead_noahead_pred_jv"):
    RULE_SETS[_k + "_nostop"] = {
        "rules": "; ".join(r.strip() for r in RULE_SETS[_k]["rules"].split(";")
                           if r.strip() and not r.strip().startswith("head_free:=")),
        "scope": RULE_SETS[_k]["scope"]}

CAR_JUN = "; ".join([
    "Car:IncomLane(own)@1 & !Car:Stop(own)@1",                         # approaching on the incoming lane, moving
    "Car:IncomLane(own)@2 & !Car:IncomLane(own)@1 & !Car:Stop(own)@1",  # just left the incoming lane
    "Car:Stop(own)@2 & !Car:Stop(own)@1",                              # moves off after a stop
    "Car:Brake(own)@2 & !Car:Brake(own)@1 & !Car:Stop(own)@1",         # releases the brake
    "Car:IncomLane(own)@1 & !Car:Stop(own)@1 & TL:Green(other)@1",     # approaching, green light
    "Car:IncomLane(own)@1 & TL:Red(other)@1",                          # approaching, red light (expected low)
    "Car:XingFmRht(own)@1", "Car:XingFmLft(own)@1",                    # crossing in front of the AV
    "Car:IncatLft(own)@1 & !Car:Stop(own)@1", "Car:IncatRht(own)@1 & !Car:Stop(own)@1",   # indicating, moving
])


def _conj(text):
    """A conjunction: a list of conditions, a condition a list of literal texts (any of them holds)."""
    return [[x.strip(" ()") for x in c.split("|")] for c in text.split("&")]


def parse_rules(spec, lit_of):
    """(rules, labels): a rule is (body, exceptions), the body a conjunction (`_conj`), the exceptions a list of
    conjunctions (" unless ")."""
    rules, labels = [], []
    for r in (r.strip() for r in spec.split(";")):
        if not r:
            continue
        name, sep, body = r.partition(":=")
        labels.append(name.strip() if sep else None)
        parts = (body if sep else r).split(" unless ")
        rules.append((_conj(parts[0]), [_conj(p) for p in parts[1:]]))
    for r in rules:
        for t in rule_literals(r):
            if t not in lit_of:
                close = difflib.get_close_matches(to_readable(t), [to_readable(c) for c in lit_of], 5)
                raise ValueError(f"unknown literal {to_readable(t)!r}; close: {close}")
    return rules, labels


def rule_literals(r):
    return [t for conj in [r[0]] + r[1] for c in conj for t in c]


def rule_text(r):
    """The rule as text, readable literal names (`to_readable`)."""
    conj = lambda q: " & ".join(c[0] if len(c) == 1 else "(" + " | ".join(c) + ")" for c in q)
    return to_readable(conj(r[0]) + "".join(f" unless {conj(e)}" for e in r[1]))


def _conj_holds(t, conj, col):
    m = torch.ones(len(t["F"]), dtype=torch.bool, device=t["F"].device)
    for c in conj:
        m &= t["F"][:, [col[x] for x in c]].any(dim=1)
    return m


def rule_holds(t, r, col):
    """(rows,) where the rule r holds (its body and none of its exceptions); col: literal text -> column of t["F"]."""
    m = _conj_holds(t, r[0], col)
    for e in r[1]:
        m &= ~_conj_holds(t, e, col)
    return m


def rows_next(model, training_data, ids, h, possible, head_mask, S, w, device, desc, sel, store):
    """`rule_direct.head_rows`, storing per row (in store) the frames to the agent's next onset of the atoms sel."""
    for vid in tqdm(ids, desc=desc):
        can = possible(vid)
        for frames in training_data["frames"][vid].split(128):
            rows = step05._video_rows(model, training_data, vid, frames, device)
            if len(rows["inputs"]) == 0:
                continue
            keep, y = step05_mine._head_rows(rows, can, head_mask, S, w)
            keep, y = keep[:, h], y[:, h]
            if keep.any():
                store.append(rows["first"][keep][:, sel].to(torch.int16).cpu())
                yield vid, rows["inputs"][keep], y[keep], rows["rows"][keep], rows["first"][keep][:, h]


BOX_NAMES = ("edge_left", "edge_right", "edge_bottom", "to_left", "to_right", "to_bottom", "leaving", "h_grow", "new",
             "lower_left")
NOW_ONLY = ("edge_left", "edge_right", "edge_bottom", "new", "lower_left")    # need only the box at t (the others also at t - k)
BOX_LITS = [f"box:{x}" for x in BOX_NAMES] + [f"!box:{x}" for x in BOX_NAMES]
MOVE_EPS = 0.002
LEAVE_NEVER = 10 ** 9


ARM_MODEL = "arm_former_scene.pt"      # in <output_dir>/rule_lab (`arm_former`)
JUN_LITS = ["jun:seen", "!jun:seen", "jun:pred", "!jun:pred"]
# (2026-12-01, the user: jun:seen on roadpp, no simulator) jun:lab: another agent of the frame (not the row's own) holds
# the Jun location label at the row's frame (the junction is in view); jun:lab2s: at some frame of the last
# LAB_WINDOW frames (2 s; an empty junction in view between two cars). Current / past labels only; the same labels on
# SUMO (`synth/sumo/labels.py`), so the same literal on both datasets.
JUN_LAB = {"jun:lab": 1, "jun:lab2s": 20}                            # frames back, the row's frame included
JUN_LITS += [f"{p}{x}" for x in JUN_LAB for p in ("", "!")]


def jun_literals(spec):
    """The junction literals written in a rules spec (each also negated)."""
    return [x for x in JUN_LITS if re.search(r"(?<![!\w])" + re.escape(x) + r"(?![\w])", spec)]


ARM_LITS = [f"{p}{k}:{c}" for k in ("arm", "armgt") for c in arm_former.CLASSES for p in ("", "!")]


LEAD_LITS = ["leadgt:waiting", "!leadgt:waiting", "slowgt:approach", "!slowgt:approach", "stopgt:approach",
             "!stopgt:approach", "incgt:lane", "!incgt:lane"] + \
    [f"{p}egotlgt:{c}" for c in ("green", "amber", "red", "none") for p in ("", "!")] + \
    [f"{p}{k}:yes" for k in ("egomovgt", "oppmovgt") for p in ("", "!")] + \
    ["aheadgt:car", "!aheadgt:car", "jtlgt:yes", "!jtlgt:yes", "jtlgt:none", "!jtlgt:none",
     "egojungt:before", "!egojungt:before", "firstgt:road", "!firstgt:road"]
TL_ARMS = ("ego", "opp", "left", "right")
TL_COLORS = ("green", "amber", "red")
TL_ARM_LITS = [f"{p}tl_arm_{a}:{c}" for a in TL_ARMS for c in TL_COLORS for p in ("", "!")]
LEAD_LITS += TL_ARM_LITS
TRUTH_COL = {"leadgt": 0, "slowgt": 1, "stopgt": 2, "incgt": 3, "distgt": 4, "egotlgt": 5, "egomovgt": 6,
             "oppmovgt": 7, "aheadgt": 8, "jtlgt": 9, "egojungt": 10, "firstgt": 11, **{f"tl_arm_{a}": 5 for a in TL_ARMS}}
# egojungt:before (2026-11-30, the user: after the ego enters the junction, nothing is predicted): the ego is still on
# its incoming edge; "!egojungt:before": the ego inside or past the junction. Used as the scope of car_jun_formal_gt.
# (2026-11-30, the user) aheadgt:car: any vehicle between the car and the stop line on its own incoming lane (no
# distance limit, unlike leadgt's 20 m); "!aheadgt:car": on an incoming lane, nothing ahead. jtlgt:yes / jtlgt:none:
# the junction is signalised or not (the map's control, maps.json; a fact of the map, not of the ego's position).
# tl_arm_<arm>:<colour>: the signal of the junction arm (ego / opp / left / right, as armgt's own / opp / left / right).
# Only the ego's arm is a simulator fact (egotlgt); the others follow from the background knowledge `tl_arm_bk`.
# Unknown (both the literal and its negation False): an unsignalised junction, or the ego's signal unknown (none:
# the ego inside or past the junction).


def tl_arm_bk(ego_val, arm):
    """Background knowledge (2026-11-30, the user): the opposite arm shows the ego's signal; the left and right arms
    the opposite of it (ego green -> red; ego amber -> red; ego red -> green). ego_val (rows,) long: `EGOTL_VAL`
    codes (0 red, 1 amber, 2 green; 3 none / -1 unknown kept as unknown). The arm's code, -1 unknown."""
    if arm in ("ego", "opp"):
        val = ego_val.clone()
    else:
        val = torch.where(ego_val == EGOTL_VAL["green"], torch.tensor(EGOTL_VAL["red"]),
                          torch.where(ego_val == EGOTL_VAL["red"], torch.tensor(EGOTL_VAL["green"]),
                                      torch.where(ego_val == EGOTL_VAL["amber"], torch.tensor(EGOTL_VAL["red"]),
                                                  ego_val)))
    return torch.where((val >= 0) & (val <= 2), val, torch.tensor(-1))
# the ego's own signal (2026-11-29, the user: with the ego's light green, the left / right cars do not go):
# egotlgt:green / egotlgt:amber / egotlgt:red / egotlgt:none (no signal ahead: an unsignalised junction, or the ego
# inside the junction); "!egotlgt:green": not green (none included). Without a signal (2026-11-29, the user):
# egomovgt:yes, the ego moves (>= 0.3 m/s); oppmovgt:yes, a vehicle on the opposite arm's incoming lanes within 50 m of
# the stop line moves; each also negated
EGOTL_VAL = {"red": 0, "amber": 1, "green": 2, "none": 3}
# distance to the stop line (2026-11-29, the user: can the truth distance raise the precision?): distgt:<Xm, the car
# on an incoming lane less than X m before the stop line (any X); "!distgt:<Xm": on an incoming lane, X m or more
DIST_LIT = re.compile(r"!?distgt:<[0-9.]+m")


# leaving the view (2026-11-29, the user: a car that will leave the view is not predicted): leavegt:<Xs, the agent's
# box disappears within X s after the row's frame (future, from the GT boxes; the video's end is not leaving);
# "!leavegt:<Xs": it stays in view at least X s (or to the video's end)
LEAVE_LIT = re.compile(r"!?leavegt:<[0-9.]+s")


# (2026-12-01, the user: the neural Car:Jun baseline on the same rows and numbers) nn_jun:>=<p>: the probability of the
# arm_former jun model (`arm_former.HEADS_JUN`, trained with --af_task jun) at least p; "!nn_jun:>=<p>": known and
# below p
NN_LIT = re.compile(r"!?nn_jun:>=[0-9.]+")


def nn_literals(spec):
    """The neural baseline literals written in a rules spec."""
    return sorted(set(NN_LIT.findall(spec)))


def leave_literals(spec):
    """The leaving-the-view literals written in a rules spec."""
    return sorted(set(LEAVE_LIT.findall(spec)))


def dist_literals(spec):
    """The truth distance literals written in a rules spec."""
    return sorted(set(DIST_LIT.findall(spec)))            # columns of `ArmPredictor.truth_rows`


# predicted by the arm_former heads (2026-11-29): inc:lane (on an incoming lane), stop:approach (inc:lane and stopped)
PRED_LITS = ["inc:lane", "!inc:lane", "stop:approach", "!stop:approach"]
# (2026-11-30, the user: replace the simulator facts by predictions, steps 1 - 2) slow:approach: predicted on an
# incoming lane and (predicted stopped or the agent's Brake label); from the video labels (`VIDEO_LITS`): vtl:<c> the
# ego's signal, the colour label of the "TL" box (the ego's own light, `synth/sumo/labels.py`) at the row's frame,
# else the last one seen before (unknown if none yet); vtl_arm_<arm>:<c> from it by `tl_arm_bk`; vjtl:yes a TL box
# seen at any frame up to the row's, vjtl:none none seen yet (causal: the later frames are not used).
PRED_LITS += ["slow:approach", "!slow:approach", "between:car", "!between:car"]
VIDEO_LITS = [f"{p}vjtl:{k}" for k in ("yes", "none") for p in ("", "!")] + \
    [f"{p}vtl:{c}" for c in TL_COLORS for p in ("", "!")] + \
    [f"{p}vtl_arm_{a}:{c}" for a in TL_ARMS for c in TL_COLORS for p in ("", "!")]
PRED_LITS += VIDEO_LITS
# (2026-11-30, the user: distance_to_stop_line predicted, two bins) near:yes: predicted on an incoming lane and the
# arm_former head "near" (front within NEAR_M m of the stop line); "!near:yes": known and not
PRED_LITS += ["near:yes", "!near:yes"]


def label_atoms(cfg, cls=None, label=None):
    """Indices of the label atoms (`unique_atoms_file`) of agent class cls (any: None) and label."""
    names = utils_data.load_json(cfg["unique_atoms_file"])
    return [i for i, a in enumerate(names) if (cls is None or a[-1] == cls) and a[5] == label]


def arm_literals(spec):
    """The arm literals written in a rules spec."""
    return [x for x in ARM_LITS + LEAD_LITS + PRED_LITS + AF_LITS + GEO_LITS + LAB_LITS + DIR_LITS if re.search(r"(?<![!\w])" + re.escape(x) + r"(?![\w])", spec)]


def ext_literals(spec):
    """The junction, arm and distance literals of a spec, in the column order of `box_columns`' last output."""
    return jun_literals(spec) + arm_literals(spec) + dist_literals(spec) + leave_literals(spec) + nn_literals(spec)


def model_source(args, cfg):
    """(rule_lab, atom_idx): the folder of the arm_former / jun_visible models and the alignment of this experiment's
    label atoms to theirs (`arm_former.atom_alignment`; None: this experiment's own models). --hr_model_exp (2026-12-01,
    the user: sim2real) the models of <output_dir>/../<exp>, e.g. sumo_maps_v8 for roadpp."""
    if not getattr(args, "hr_model_exp", ""):
        return args.output_dir / "rule_lab", None
    src = args.output_dir.parent / args.hr_model_exp
    model_atoms = utils_data.load_json(src / "step_dataset_output" / "atoms" / "unique_atoms.json")
    idx = arm_former.atom_alignment(model_atoms, utils_data.load_json(cfg["unique_atoms_file"]))
    miss = [arm_former.atom_key(a) for a, i in zip(model_atoms, idx.tolist()) if i < 0]
    print(f"[hand_rules] models of {args.hr_model_exp}: {len(model_atoms) - len(miss)} / {len(model_atoms)} label "
          f"atoms aligned; missing here (always False): {miss}")
    return src / "rule_lab", idx


def ext_sources(spec, dataset, rule_lab, device="cpu", atom_idx=None):
    """(JunVisibility or None, ArmPredictor or None) the spec's junction / arm literals need (atom_idx:
    `model_source`)."""
    jl, al = jun_literals(spec), arm_literals(spec) + dist_literals(spec) + nn_literals(spec)
    jun = (jun_visible.JunVisibility(dataset, rule_lab / jun_visible.MODEL_FILE if any("pred" in x for x in jl)
                                     else None, atom_idx) if jl else None)
    need_model = any(x.lstrip("!").split(":")[0] in ("arm", "inc", "stop", "slow", "between", "near")
                     or (af_head(x) or ("",))[0] == "af" for x in al)
    jun_file = rule_lab / arm_former.JUN_MODEL.format("scene") if nn_literals(spec) else None
    arm = (arm_former.ArmPredictor(dataset, rule_lab / ARM_MODEL if need_model else None, device, atom_idx, jun_file)
           if al else None)          # also the leadgt literals
    return jun, arm


TL_LIT = re.compile(r"^tl:h(>=|<)([0-9.]+)$")


def tl_literals(spec):
    """The traffic light literals written in a rules spec."""
    return sorted({m.group(0) for m in re.finditer(r"tl:h(?:>=|<)[0-9.]+|tl:none|tl:any", spec)})


def tl_column(tl_h, lit):
    """(rows,) bool of one traffic light literal from the per-row height (NaN: none in view)."""
    if lit in ("tl:none", "tl:any"):
        return torch.isnan(tl_h) if lit == "tl:none" else ~torch.isnan(tl_h)
    op, v = TL_LIT.match(lit).groups()
    return (tl_h >= float(v)) if op == ">=" else (tl_h < float(v))          # NaN compares False


def box_columns(d, cfg, split, num_atoms, edge, k, jun=None, arm=None, ext_lits=()):
    """(rows, len(BOX_LITS)) bool of the rows of `pair_table.collect` d (meta: video index, agent, frame t), from
    the split's GT boxes (`step05._agent_boxes`, normalised x1, y1, x2, y2), and (rows,) float the height of the
    largest traffic light ("TL") box at the row's frame (NaN: none), and (rows,) long the frames from t to the first
    later frame where the agent has no box (it left the view; LEAVE_NEVER if it stays in view to the video's end), and
(rows, len(ext_lits)) bool the junction / arm literals ext_lits of the row's frame / agent (jun:
`jun_visible.JunVisibility`, arm: `arm_former.ArmPredictor`; an arm literal and its negation are both False where
the arm is unknown)."""
    atoms = utils_data.load_json(cfg[f"{split}_atom_file"])
    boxes = torch.load(cfg[f"{split}_box_file"], map_location="cpu")
    meta = d["meta"]
    out = torch.zeros((len(meta), len(BOX_LITS)), dtype=torch.bool)
    tl_h = torch.full((len(meta),), float("nan"))
    leave = torch.full((len(meta),), LEAVE_NEVER, dtype=torch.long)
    to_end = torch.zeros((len(meta),), dtype=torch.long)    # frames from t to the video's last frame (d["to_end"])
    jc = torch.zeros((len(meta), len(ext_lits)), dtype=torch.bool)
    # the junction / arm models see the label atoms only (the vocabulary's first atoms, `step05.load_vocabulary`)
    num_label = len(utils_data.load_json(cfg["unique_atoms_file"])) if ext_lits else num_atoms
    lab_lits = [x for x in ext_lits if x.lstrip("!") in JUN_LAB]
    jun_atoms = label_atoms(cfg, label="Jun") if lab_lits else []
    jun_lits = [x for x in ext_lits if x.lstrip("!").startswith("jun:") and x not in lab_lits]
    need_seen = any("seen" in x for x in jun_lits)
    need_pred = any("pred" in x for x in jun_lits)
    arm_lits = [x for x in ext_lits if x.lstrip("!").startswith("arm")]
    lead_lits = [x for x in ext_lits if x.lstrip("!").split(":")[0] in TRUTH_COL]
    pred_lits = [x for x in ext_lits if x.lstrip("!").split(":")[0] in ("inc", "stop", "slow", "between", "near")]
    vid_lits = [x for x in ext_lits if x.lstrip("!").split(":")[0].startswith(("vtl", "vjtl"))]
    af_lits = [x for x in ext_lits if af_head(x)]
    geo_lits = [x for x in ext_lits if x.lstrip("!").startswith("geo_")]
    nn_lits = [x for x in ext_lits if x.lstrip("!").startswith("nn_jun:")]
    lab_rows = [x for x in ext_lits if x.lstrip("!").startswith("lab:")]
    dir_lits = [x for x in ext_lits if x.lstrip("!").startswith("dir:")]
    dir_model = None
    if dir_lits:
        import pickle
        from src.exp_roadpp import dir_model as dmod
        with open(Path(cfg["unique_atoms_file"]).parents[2] / "rule_lab" / dmod.DIR_MODEL, "rb") as fh:
            dir_model = pickle.load(fh)
        dir_lab = geo3d.label_index(utils_data.load_json(cfg["unique_atoms_file"]))
    lab_idx = geo3d.label_index(utils_data.load_json(cfg["unique_atoms_file"])) if lab_rows else {}
    geo_lab = geo3d.label_index(utils_data.load_json(cfg["unique_atoms_file"])) if geo_lits else None
    af_pred = sorted({af_head(x)[1] for x in af_lits if af_head(x)[0] == "af"})
    af_gt = sorted({af_head(x)[1] for x in af_lits if af_head(x)[0] == "afgt"})
    brake_atoms = label_atoms(cfg, label="Brake") if pred_lits else []
    tl_colour = {EGOTL_VAL[c.lower()]: label_atoms(cfg, "TL", c) for c in ("Red", "Amber", "Green")} if vid_lits else {}
    need_arm = any(x.lstrip("!").startswith("arm:") for x in arm_lits) or bool(pred_lits)
    need_armgt = any(x.lstrip("!").startswith("armgt:") for x in arm_lits)
    for v, vid in enumerate(tqdm(d["vids"], desc=f"{split}: boxes")):
        rows = torch.nonzero(meta[:, 0] == v).flatten()
        if not len(rows):
            continue
        X = step05.build_video_tensor(atoms[vid], num_atoms)
        vb, classes, has = step05._agent_boxes(boxes, vid, atoms[vid], X)
        n, t = meta[rows, 1], meta[rows, 2].clamp(max=vb.shape[0] - 1)
        T = has.shape[0]
        # first frame > t without a box (LEAVE_NEVER: in view to the video's end). The video's end is its last frame
        # with any box: the tensor's last frame(s) may have none for every agent, which made every agent "leave the
        # view" at the end (2026-11-28: no known negatives at all, base P 1.0)
        any_box = torch.nonzero(has.any(dim=1)).flatten()
        last = int(any_box[-1]) if len(any_box) else T - 1
        gone = torch.full(has.shape, LEAVE_NEVER, dtype=torch.long)
        for f in range(last - 1, -1, -1):
            gone[f] = torch.where(~has[f + 1], torch.tensor(f + 1), gone[f + 1])
        g = gone[t, n]
        leave[rows] = torch.where(g < LEAVE_NEVER, g - t, torch.tensor(LEAVE_NEVER))
        to_end[rows] = last - t
        for x in ext_lits:
            if x.lstrip("!").startswith("leavegt:"):
                soon = leave[rows] < float(x.split("<")[1][:-1]) * 10
                jc[rows, ext_lits.index(x)] = ~soon if x.startswith("!") else soon
        if lab_lits:                                            # agents in the junction (Jun label), per frame
            J = X[:, :, jun_atoms].any(dim=2).long() if jun_atoms else torch.zeros(X.shape[:2], dtype=torch.long)
            C = torch.cat([torch.zeros((1, J.shape[1]), dtype=torch.long), J.cumsum(0)])      # (T + 1, N)
            Ct = C.sum(1)                                                                       # (T + 1,)
            for x in lab_lits:
                t0 = (t + 1 - JUN_LAB[x.lstrip("!")]).clamp(min=0)
                others = (Ct[t + 1] - Ct[t0]) - (C[t + 1, n] - C[t0, n])  # Jun frames of the other agents
                val = others > 0
                jc[rows, ext_lits.index(x)] = ~val if x.startswith("!") else val
        if jun_lits:
            fc = jun.frame_columns(vid, X[:, :, :num_label], vb, classes, need_seen, need_pred)[t]           # (rows, [seen, pred])
            for x in jun_lits:
                val = fc[:, 0 if "seen" in x else 1]
                jc[rows, ext_lits.index(x)] = ~val if x.startswith("!") else val
        if arm_lits or pred_lits:
            ac = arm.rows(vid, atoms[vid], boxes, X[:, :, :num_label], n, t, need_arm, need_armgt)        # (rows, [pred, sim])
            for x in arm_lits:
                kind, c = x.lstrip("!").split(":")
                val = ac[:, 0 if kind == "arm" else 1]
                ci = arm_former.CLASSES.index(c)
                jc[rows, ext_lits.index(x)] = ((val >= 0) & (val != ci)) if x.startswith("!") else (val == ci)
            inc, stp = ac[:, 2], ac[:, 3]                       # predicted (arm_former heads): 1 / 0, -1 unknown
            if pred_lits and (inc < 0).all() and len(inc):
                raise ValueError("inc: / stop: literals need an arm_former model with the inc / stop heads (retrain)")
            for x in pred_lits:
                if x.lstrip("!") == "inc:lane":
                    val, kn = inc == 1, inc >= 0
                elif x.lstrip("!") == "near:yes":               # incoming lane and the near head
                    if (ac[:, 5] < 0).all() and len(inc):
                        raise ValueError("predicted_distance_to_stop_line needs an arm_former model with the near "
                                         "head (retrain --arm_former)")
                    val, kn = (inc == 1) & (ac[:, 5] == 1), (inc >= 0) & (ac[:, 5] >= 0)
                elif x.lstrip("!") == "between:car":            # the symbolic rule (`arm_former.between_symbolic`)
                    val, kn = ac[:, 4] == 1, ac[:, 4] >= 0
                elif x.lstrip("!") == "slow:approach":          # on an incoming lane, stopped or the Brake label
                    brk = X[t, n][:, brake_atoms].any(dim=1) if brake_atoms else torch.zeros_like(inc, dtype=torch.bool)
                    val, kn = (inc == 1) & ((stp == 1) | brk), (inc >= 0) & (stp >= 0)
                else:                                           # stop:approach: on an incoming lane and stopped
                    val, kn = (inc == 1) & (stp == 1), (inc >= 0) & (stp >= 0)
                jc[rows, ext_lits.index(x)] = (kn & ~val) if x.startswith("!") else val
        if dir_lits:                                            # the direction model's class, -1 unknown
            Fd, kd = dmod.predicate_inputs(vb, has, X, dir_lab, n, t)
            cls = torch.full((len(n),), -1, dtype=torch.long)
            if kd.any():
                cls[torch.from_numpy(kd)] = torch.from_numpy(dir_model["clf"].predict(Fd[kd])).long()
            for x in dir_lits:
                ci = list(dir_model["dirs"]).index(x.split(":", 1)[1])
                jc[rows, ext_lits.index(x)] = ((cls >= 0) & (cls != ci)) if x.startswith("!") else (cls == ci)
        for x in lab_rows:                                      # the agent's own label at the row's frame
            idx = lab_idx.get(x.lstrip("!")[len("lab:"):], [])
            val = X[t, n][:, idx].any(dim=1) if idx else torch.zeros(len(n), dtype=torch.bool)
            jc[rows, ext_lits.index(x)] = ~val if x.startswith("!") else val
        if nn_lits:                                             # the neural baseline's probability, NaN unknown
            p = arm.jun_prob_rows(vid, atoms[vid], boxes, X[:, :, :num_label], n, t)
            for x in nn_lits:
                th = float(x.split(">=")[1])
                jc[rows, ext_lits.index(x)] = (~torch.isnan(p) & (p < th)) if x.startswith("!") else (p >= th)
        if geo_lits:                                            # `geo3d`: ground-plane geometry of the boxes
            gv = geo3d.GeoVideo(X, vb, has, classes, geo_lab).rows(n, t)
            for x in geo_lits:
                jc[rows, ext_lits.index(x)] = geo3d.literal_column(gv, x)
        if af_lits:                                             # the general heads: class index, -1 unknown
            vals = {**({("af", h): v for h, v in arm.head_rows(vid, atoms[vid], boxes, X[:, :, :num_label], n, t,
                                                                af_pred).items()} if af_pred else {}),
                    **({("afgt", h): v for h, v in arm.head_truth_rows(vid, atoms[vid], n, t, af_gt).items()}
                       if af_gt else {})}
            for x in af_lits:
                val, ci = vals[af_head(x)], arm_former.HEADS[af_head(x)[1]].index(x.split(":", 1)[1])
                jc[rows, ext_lits.index(x)] = ((val >= 0) & (val != ci)) if x.startswith("!") else (val == ci)
        if vid_lits:
            tl = [i for i, c in enumerate(classes) if c == "TL"]
            seen = torch.zeros(T, dtype=torch.bool)             # a TL box at a frame <= t
            code = torch.full((T,), -1, dtype=torch.long)       # the ego's signal, the last colour seen <= t
            if tl:
                seen = has[:, tl].any(dim=1).cummax(dim=0).values
                for val, idx in tl_colour.items():
                    if idx:
                        code = torch.where(X[:, tl][:, :, idx].any(dim=(1, 2)), torch.tensor(val), code)
                for f in range(1, T):
                    if code[f] < 0:
                        code[f] = code[f - 1]
            s, ego_c = seen[t], code[t]
            for x in vid_lits:
                name = x.lstrip("!")
                if name.startswith("vjtl:"):
                    val = s if name == "vjtl:yes" else ~s
                    jc[rows, ext_lits.index(x)] = ~val if x.startswith("!") else val
                    continue
                sig = tl_arm_bk(ego_c, name[len("vtl_arm_"):].split(":")[0]) if name.startswith("vtl_arm_") else ego_c
                hit = sig == EGOTL_VAL[name.split(":")[1]]
                jc[rows, ext_lits.index(x)] = ((sig >= 0) & ~hit) if x.startswith("!") else hit
        if lead_lits:
            lc = arm.truth_rows(vid, atoms[vid], n, t)              # (rows, [lead, slow, stop]): 1 / 0 / -1 unknown
            for x in lead_lits:
                val = lc[:, TRUTH_COL[x.lstrip("!").split(":")[0]]]
                if x.lstrip("!").startswith("tl_arm_"):              # the arm's signal: ego's + background knowledge
                    a, c = x.lstrip("!")[len("tl_arm_"):].split(":")
                    sig = torch.where(lc[:, 9] == 1, tl_arm_bk(val, a), torch.tensor(-1))   # signalised only
                    hit = sig == EGOTL_VAL[c]
                    jc[rows, ext_lits.index(x)] = ((sig >= 0) & ~hit) if x.startswith("!") else hit
                elif x.lstrip("!").startswith("jtlgt:"):             # 1 signalised, 0 not; -1 unknown
                    want = 1 if x.lstrip("!") == "jtlgt:yes" else 0
                    jc[rows, ext_lits.index(x)] = ((val >= 0) & (val != want)) if x.startswith("!") else (val == want)
                elif x.lstrip("!").startswith("egotlgt:"):             # 0 red, 1 amber, 2 green, 3 none; -1 unknown
                    hit = val == EGOTL_VAL[x.split(":")[1]]
                    jc[rows, ext_lits.index(x)] = ((val >= 0) & ~hit) if x.startswith("!") else hit
                elif x.lstrip("!").startswith("distgt:"):            # decimetres; -1 unknown
                    near = (val >= 0) & (val < float(x.split("<")[1][:-1]) * 10)
                    jc[rows, ext_lits.index(x)] = ((val >= 0) & ~near) if x.startswith("!") else near
                else:
                    jc[rows, ext_lits.index(x)] = (val == 0) if x.startswith("!") else (val == 1)
        tl = [i for i, c in enumerate(classes) if c == "TL"]
        if tl:
            hts = (vb[:, tl, 3] - vb[:, tl, 1]).nan_to_num(nan=-1.0).max(dim=1).values      # (T,)
            tl_h[rows] = torch.where(hts[t] >= 0, hts[t], torch.tensor(float("nan")))
        t0 = (t - k).clamp(min=0)
        b, b0 = vb[t, n], vb[t0, n]
        now = has[t, n]
        ok = now & has[t0, n] & (t >= k)
        x1, y1, x2, y2 = b.unbind(1)
        cx, cx0 = (x1 + x2) / 2, (b0[:, 0] + b0[:, 2]) / 2
        f = {"edge_left": x1 <= edge, "edge_right": x2 >= 1 - edge, "edge_bottom": y2 >= 1 - edge,
             "to_left": cx < cx0 - MOVE_EPS, "to_right": cx > cx0 + MOVE_EPS, "to_bottom": y2 > b0[:, 3] + MOVE_EPS,
             "h_grow": (y2 - y1) > (b0[:, 3] - b0[:, 1]) + MOVE_EPS, "new": ~(has[t0, n] & (t >= k)),
             "lower_left": (cx < 0.5) & ((y1 + y2) / 2 > 0.5)}
        f["leaving"] = (f["edge_left"] & f["to_left"]) | (f["edge_right"] & f["to_right"]) | \
            (f["edge_bottom"] & f["to_bottom"])
        for j, name in enumerate(BOX_NAMES):
            known = now if name in NOW_ONLY else ok
            out[rows, j] = f[name] & known
            out[rows, len(BOX_NAMES) + j] = ~f[name] & known
    d["to_end"] = to_end
    return out, tl_h, leave, jc


def columns_cache_file(args, d, split, rule_lab, atom_idx):
    """The cache file of `cached_box_columns` (2026-12-01, the user: a quick roadpp test; box_columns took ~9 min on 200
    videos): <output_dir>/data_cache/hr_cols/<split>_<hash>.pt, the hash of the rows (d's meta and videos), --hr_edge /
    --hr_move and the arm_former / jun_visible model files (size, mtime) and their atom alignment. None: --hr_cache
    False."""
    if getattr(args, "hr_cache", "True") != "True":
        return None
    h = hashlib.md5()
    h.update(d["meta"].cpu().numpy().tobytes())
    h.update("|".join(d["vids"]).encode())
    h.update(f"{args.dataset_path}|{args.hr_edge}|{args.hr_move}".encode())
    for f in (ARM_MODEL, jun_visible.MODEL_FILE):
        fp = rule_lab / f
        h.update(f"{f}:{fp.stat().st_size}:{fp.stat().st_mtime}".encode() if fp.exists() else f"{f}:-".encode())
    if atom_idx is not None:
        h.update(atom_idx.numpy().tobytes())
    return args.output_dir / "data_cache" / "hr_cols" / f"{split}_{h.hexdigest()[:12]}.pt"


STAMPED = ("nn_jun:", "dir:")           # literal columns kept only while their model file is the same (`nn_stamp`)


def nn_stamp(rule_lab, exp_rule_lab=None):
    """The model files (size, mtime) of the STAMPED literals: the jun baseline of rule_lab and the direction model of
    the experiment's own rule_lab (exp_rule_lab); their cached columns are kept only while they are the same (not in
    the cache file's hash: a new model would drop every cached column)."""
    out = []
    for fp in (rule_lab / arm_former.JUN_MODEL.format("scene"), (exp_rule_lab or rule_lab) / "dir_model.pkl"):
        out.append(f"{fp.stat().st_size}:{fp.stat().st_mtime}" if fp.exists() else "-")
    return "|".join(out)


def cached_box_columns(d, cfg, split, num_atoms, edge, k, jun, arm, ext_lits, cache_file, stamp="-"):
    """`box_columns` with its columns kept in cache_file (`columns_cache_file`; None: no cache): only the literals of
    ext_lits not cached yet are computed (and added to it); with all of them cached, nothing is loaded (the atom files
    neither). The rows do not depend on the rules or the scope, only on the head and the videos. stamp (`nn_stamp`):
    the cached nn_jun columns of another jun model are dropped."""
    cache = torch.load(cache_file) if cache_file is not None and cache_file.exists() else None
    if cache is not None and cache.get("nn_stamp", "-") != stamp:
        cache["ext"] = {x: v for x, v in cache["ext"].items() if not x.lstrip("!").startswith(STAMPED)}
    missing = [x for x in ext_lits if cache is None or x not in cache["ext"]]
    if cache is None or missing:
        out, tl_h, leave, jc = box_columns(d, cfg, split, num_atoms, edge, k, jun, arm, missing)
        ext = {**(cache["ext"] if cache else {}), **{x: jc[:, i].clone() for i, x in enumerate(missing)}}
        cache = {"box": out, "tl_h": tl_h, "leave": leave, "to_end": d["to_end"], "ext": ext, "nn_stamp": stamp}
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, cache_file)
        print(f"[hand_rules] {split}: computed {len(missing)} literal columns ({len(ext)} cached in {cache_file})")
    else:
        print(f"[hand_rules] {split}: all {len(ext_lits)} literal columns from the cache {cache_file}")
    d["to_end"] = cache["to_end"]
    jc = (torch.stack([cache["ext"][x] for x in ext_lits], dim=1) if ext_lits
          else torch.zeros((len(d["meta"]), 0), dtype=torch.bool))
    return cache["box"], cache["tl_h"], cache["leave"], jc


def _plain(o):
    """o with every tensor (also inside dicts / lists) as plain numbers, for the JSON file."""
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    return o


def eventual_targets(t, H, S):
    """(rows,) bool: the agent does the head at some later time in the video, whatever the timing (2026-11-30, the
    user: also beyond the horizon H, e.g. a car waiting long at a red light; before: only onsets within H frames).
    With t["sim_enter"]: the simulator's truth, it enters the junction later (visible or not)."""
    if "sim_enter" in t:
        return t["sim_enter"].to(t["y"].device) >= 0
    meta = t["meta"].cpu()
    last = {}
    for v, n, tt, f in meta[t["y"].cpu()].tolist():
        last[(v, n)] = max(last.get((v, n), -1), tt + f)
    out = torch.tensor([last.get((v, n), -1) >= tt for v, n, tt, _f in meta.tolist()], dtype=torch.bool)
    return out.to(t["y"].device)


def eventual_onsets(t, m, within, lead=1):
    """Onsets (video, agent, onset frame) among `within` (an onset set) predicted by the rows m: some row of m of the
    same agent after its previous onset and at least lead frames before this one (`--hr_eventual`; 2026-11-28, the
    user: an onset with no frame before it cannot be predicted)."""
    meta = t["meta"].cpu()
    y = t["y"].cpu()
    by_agent = {}
    for v, n, tt, f in meta[y].tolist():
        by_agent.setdefault((v, n), set()).add(tt + f)
    by_agent = {k: sorted(x) for k, x in by_agent.items()}
    rows = {}
    for v, n, tt, _f in meta[m.cpu()].tolist():
        rows.setdefault((v, n), []).append(tt)
    for k in rows:
        rows[k].sort()
    caught = set()
    for v, n, f in within:
        ts = rows.get((v, n))
        if not ts:
            continue
        ons = by_agent[(v, n)]
        i = bisect.bisect_left(ons, f)
        prev = ons[i - 1] if i > 0 else -1
        j = bisect.bisect_right(ts, prev)
        if j < len(ts) and ts[j] <= f - lead:
            caught.add((v, n, f))
    return caught


def unseen_onsets(t, visible, onsets, lead=1):
    """The onsets (video, agent, frame) whose agent is not in view (a row with a box, visible) in each of the lead
    frames right before it (2026-11-28, the user: e.g. it appears already in the junction; the model sees the junction
    at once, nothing to predict)."""
    vis = {tuple(r[:3]) for r in t["meta"][visible.to(t["meta"].device)].cpu().tolist()}
    return {(v, n, f) for v, n, f in onsets if any((v, n, f - k) not in vis for k in range(1, lead + 1))}


def rows_toward(t, rows, onsets):
    """(rows,) bool: rows (a mask) whose agent's next onset (at or after the row's frame) is one of onsets."""
    meta = t["meta"].cpu()
    by_agent = {}
    for v, n, tt, f in meta[t["y"].cpu()].tolist():
        by_agent.setdefault((v, n), set()).add(tt + f)
    by_agent = {k: sorted(x) for k, x in by_agent.items()}
    out = torch.zeros(len(meta), dtype=torch.bool)
    idx = torch.nonzero(rows.cpu()).flatten().tolist()
    for i, (v, n, tt, _f) in zip(idx, meta[idx].tolist()):
        ons = by_agent.get((v, n))
        if not ons:
            continue
        j = bisect.bisect_left(ons, tt)
        if j < len(ons) and (v, n, ons[j]) in onsets:
            out[i] = True
    return out.to(rows.device)


def sim_enter_rows(d, cfg, split, sim):
    """(rows,) long of the rows of `pair_table.collect` d: the simulator's frame where the row's agent enters the
    junction at or after the row's frame, or `arm_former.ENTER_NEVER` / `ENTER_UNKNOWN` (`ArmPredictor.enter_rows`)."""
    atoms = utils_data.load_json(cfg[f"{split}_atom_file"])
    meta = d["meta"]
    out = torch.full((len(meta),), arm_former.ENTER_UNKNOWN, dtype=torch.long)
    for v, vid in enumerate(tqdm(d["vids"], desc=f"{split}: simulator entries")):
        rows = torch.nonzero(meta[:, 0] == v).flatten()
        if len(rows):
            out[rows] = sim.enter_rows(vid, atoms[vid], meta[rows, 1], meta[rows, 2])
    return out


def predictions(t, m):
    """(predictions, right ones) of the rows m (eventual; 2026-11-30, the user): the rows of one agent toward the same
    entry into the junction are one prediction, right iff the agent enters in the end (however long it waits first:
    counted once, no wrong), wrong otherwise. The entry: the simulator's (t["sim_enter"], visible or not; rows not
    recorded must be out of m), else the video's next onset. The timing is not evaluated here (a separate module)."""
    meta = t["meta"].cpu()
    idx = torch.nonzero(m.cpu()).flatten()
    if "sim_enter" in t:
        ent = t["sim_enter"].cpu()[idx].tolist()
        units = {(v, n, e) for (v, n, _tt, _f), e in zip(meta[idx].tolist(), ent)}
        return len(units), sum(u[2] >= 0 for u in units)
    by_agent = {}
    for v, n, tt, f in meta[t["y"].cpu()].tolist():
        by_agent.setdefault((v, n), set()).add(tt + f)
    by_agent = {k: sorted(x) for k, x in by_agent.items()}
    units = set()
    for v, n, tt, _f in meta[idx].tolist():
        ons = by_agent.get((v, n), [])
        j = bisect.bisect_left(ons, tt)
        units.add((v, n, ons[j] if j < len(ons) else None))
    return len(units), sum(u[2] is not None for u in units)


def box_visible(t, offset):
    """(rows,) bool: the agent has a GT box at the row's frame (the box literals' columns start at offset; an edge
    literal or its negation holds iff there is a box)."""
    i = BOX_NAMES.index("edge_left")
    return t["F"][:, offset + i] | t["F"][:, offset + len(BOX_NAMES) + i]


def onset_set(t, m):
    """The onsets (video, agent, onset frame) of the hit rows among m."""
    meta = t["meta"][(m & t["y"]).to(t["meta"].device)].cpu()
    return {(v, n, tt + f) for v, n, tt, f in meta.tolist()}


def add_args(parser):
    """The --hr_* arguments (`main`, also `jun_search`)."""
    parser.add_argument("--hr_head", type=str, default="Car:Jun")
    parser.add_argument("--hr_rules", type=str, default=CAR_JUN, help="rules ';' separated, literals ' & '")
    parser.add_argument("--hr_train_videos", type=int, default=1000, help="train videos (the first; 0: all)")
    parser.add_argument("--hr_val_videos", type=int, default=500, help="val videos (the first; 0: all)")
    parser.add_argument("--hr_scope", type=str, default="",
                        help="evaluate only on the rows where this condition holds (a rule body, e.g. "
                             "'(armgt:left | armgt:right)'): base P, P, recall (of the onsets in scope), failures")
    parser.add_argument("--hr_eventual", type=str, default="False",
                        help="True: no timing (2026-11-28, the user): a row is right if the agent does the head at any "
                             "later time; rows where it does not and leaves the view within the horizon are dropped; "
                             "recall: onsets predicted by some row of the agent before them")
    parser.add_argument("--hr_tail", type=int, default=50,
                        help="eventual: no predictions in the video's last this many frames (they only show the "
                             "outcomes of the earlier rows); 0: predict to the end")
    parser.add_argument("--hr_cache", type=str, default="True",
                        help="keep the computed literal columns (data_cache/hr_cols): a rerun computes only new literals")
    parser.add_argument("--hr_model_exp", type=str, default="",
                        help="use the arm_former / jun_visible models of this experiment (e.g. sumo_maps_v8; sim2real: "
                             "their label atoms aligned to this one's by name); default: this experiment's")
    parser.add_argument("--hr_sim", type=str, default="False",
                        help="eventual Jun heads: True: right / wrong by the simulator (visible or not); False: by "
                             "the video (the onset must be seen; leaving the view or the video's end first: wrong)")
    parser.add_argument("--hr_vis", type=int, default=10,
                        help="keyframes of this many val failures and misses of the rules' union (0: none)")
    parser.add_argument("--hr_lead", type=int, default=10,
                        help="eventual: an onset counts (recall) only if the agent is in view at least this many frames "
                             "before it; a rule row predicts it only this early")
    parser.add_argument("--hr_edge", type=float, default=0.02, help="box literals: a side this close to the border")
    parser.add_argument("--hr_move", type=int, default=5, help="box literals: frames of the move")
    return parser


def prepare(args, cfg):
    """The rows of --hr_head on --hr_train_videos / --hr_val_videos with the literal columns of --hr_rules and
    --hr_scope (both resolved, internal names), and the evaluation (`main`; also `jun_search`): a namespace with data
    (per split: F, y, y_eval, meta, ...), col (literal text -> column of F), known (the rows that count), scope_onsets
    (the onsets of recall), stats(sp, t, m) and mask(t, rule), rules / labels / scope, ... (every local below)."""
    device = cfg["device"]
    training_data = step05.load_training_data(cfg)
    model = step05.build_rule_net(training_data, cfg, 1).to(device)
    vocab = step05.load_vocabulary(cfg)
    names = [step05._atom_name(sig) for sig in vocab]
    h = names.index(args.hr_head)

    # rule text -> literal indices
    lit_of = {step05_mine.literal_text(model, names, m): m for m in range(model.num_literals)}
    spec = args.hr_rules + (f"; {args.hr_scope}" if args.hr_scope else "")      # every literal of rules and scope
    tl_lits = tl_literals(spec)
    ext_lits = ext_literals(spec)
    rule_lab, atom_idx = model_source(args, cfg)
    jun, arm = ext_sources(spec, args.dataset_path, rule_lab, device, atom_idx)

    known_lits = {**lit_of, **{b: None for b in BOX_LITS + tl_lits + JUN_LITS + ARM_LITS + LEAD_LITS + PRED_LITS + AF_LITS + GEO_LITS
                                   + LAB_LITS + DIR_LITS + dist_literals(spec) + nn_literals(spec) + leave_literals(spec)}}
    rules, labels = parse_rules(args.hr_rules, known_lits)
    scope = parse_rules(args.hr_scope, known_lits)[0][0] if args.hr_scope else None
    lits = {t for r in rules + ([scope] if scope else []) for t in rule_literals(r)}
    used = sorted({lit_of[t] for t in lits if t in lit_of})
    extra = BOX_LITS + tl_lits + ext_lits                                   # computed columns after the literals
    col = {t: used.index(lit_of[t]) if t in lit_of else len(used) + extra.index(t) for t in lits}
    cols = torch.tensor(used or [0], dtype=torch.long, device=device)

    head_mask = training_data["target_heads"].to(device)
    possible = step05.class_possible(training_data, vocab, device)
    S, w = model.slot_size, int(cfg.get("clause_slots", 1))
    H = int(max(model.windows))
    tr_ids = sorted(training_data["train_videos"])[:args.hr_train_videos or None]
    va_ids = sorted(training_data["val_videos"])[:args.hr_val_videos or None]
    # the agent's next actions: its own class's label atoms (not the head), frames to their next onset
    cls = args.hr_head.split(":")[0] + ":"
    sel = torch.tensor([a for a, nm in enumerate(names) if nm.startswith(cls) and a != h], device=device)
    sel_names = [names[a].split(":", 1)[1] for a in sel.tolist()]

    gen = lambda ids, desc, store: rows_next(model, training_data, ids, h, possible, head_mask, S, w, device, desc,
                                             sel, store)

    data = {}
    # --hr_sim True, eventual Jun heads (2026-11-30): every prediction checked against the simulator (does the vehicle
    # enter the junction later, visible or not). Default (2026-11-30, the user: back to the video): a prediction is
    # right only if the onset is seen in the video; the agent leaving the view or the video ending first: wrong
    sim = (arm or arm_former.ArmPredictor(args.dataset_path)) \
        if args.hr_sim == "True" and args.hr_eventual == "True" and args.hr_head.endswith(":Jun") else None
    for sp, ids in (("train", tr_ids), ("val", va_ids)):
        store = []
        d = collect(gen(ids, sp, store), model, cols)
        d["F"] = d["F"][:, :len(used)]
        bc, tl_h, leave, jc = cached_box_columns(d, cfg, sp, training_data["num_atoms"], args.hr_edge, args.hr_move,
                                                 jun, arm, ext_lits,
                                                 columns_cache_file(args, d, sp, rule_lab, atom_idx),
                                                 nn_stamp(rule_lab, args.output_dir / "rule_lab"))
        d["F"] = torch.cat([d["F"], bc] + [tl_column(tl_h, x)[:, None] for x in tl_lits] + [jc], dim=1)
        data[sp] = split_tables(d, torch.arange(d["F"].shape[1]), device)
        if sim is not None:
            data[sp]["sim_enter"] = sim_enter_rows(d, cfg, sp, sim).to(device)
        data[sp]["tl_h"] = tl_h.to(device)
        data[sp]["leave"] = leave.to(device)
        data[sp]["to_end"] = d["to_end"].to(device)
        data[sp]["vids"] = d["vids"]
        data[sp]["next"] = torch.cat(store).to(device) if store else torch.zeros((0, len(sel)), device=device)

    def next_actions(t, m, top=5):
        """Shares of the rows m with each next action within the hit window and within the horizon."""
        n = max(int(m.sum()), 1)
        out = {}
        for key, lim in (("hit_window", w * S), ("horizon", H)):
            on = t["next"][m] < lim                                         # (rows, sel)
            share = on.float().sum(0) / n
            order = torch.argsort(share, descending=True)[:top].tolist()
            out[key] = {"nothing_new": float((~on.any(dim=1)).float().sum()) / n,
                        "top": [[sel_names[i], float(share[i])] for i in order if share[i] > 0]}
        return out

    # Only rows with a known outcome count (2026-11-28, the user): a hit, or the agent stays in view over the hit
    # window; rows where it leaves the view before (no hit seen) are dropped from every number below.
    eventual = args.hr_eventual == "True"
    for t in data.values():
        t["y_eval"] = eventual_targets(t, H, S) if eventual else t["y"]
    # known outcome: a hit, or no hit seen while the agent stays in view over the hit window; eventual (2026-11-29,
    # the user): right if it does the head later in the video, wrong otherwise (also when it leaves the view or the
    # video ends first: the prediction is counted)
    known = {sp: torch.ones_like(t["y_eval"]) if eventual else t["y_eval"] | (t["leave"] > w * S)
             for sp, t in data.items()}
    if eventual:                                # only the frames where the agent is in view (has a box)
        known = {sp: k & box_visible(data[sp], len(used)) for sp, k in known.items()}
    # the video's last --hr_tail frames (2026-11-30, the user): no predictions there (no rows), only the outcomes of
    # the earlier rows are seen there (a car predicted near the end would be wrong for the video ending first)
    if eventual and args.hr_tail > 0:
        known = {sp: k & (data[sp]["to_end"] >= args.hr_tail) for sp, k in known.items()}
    mask = lambda t, r: rule_holds(t, r, col)
    if scope is not None:                       # --hr_scope: only its rows count, as if the data were only those
        known = {sp: k & mask(data[sp], scope) for sp, k in known.items()}
    # rows whose outcome cannot be checked: out of every number, counted per rule ("unverifiable"). --hr_sim: the
    # simulator did not record it (still before the junction at the last state). Video (2026-11-30, the user): no
    # onset seen later and the agent leaves the view before the video's end (whether it enters is not seen); a row
    # without an onset later is wrong only if the agent stays in view to the end
    sim_unknown = {}
    for sp, t in data.items():
        if sim is not None:
            unk = t["sim_enter"] == arm_former.ENTER_UNKNOWN
        elif eventual:
            unk = ~t["y_eval"] & (t["leave"] < LEAVE_NEVER)
        else:
            continue
        sim_unknown[sp] = unk & known[sp]
        known[sp] = known[sp] & ~unk
    # the onsets in scope: of the hit rows (timed) / of any known row of the agent before them (eventual)
    all_onsets = {sp: onset_set(t, torch.ones_like(t["y"])) for sp, t in data.items()}
    onset_counts = {sp: {"all": len(o), "unseen_before": 0} for sp, o in all_onsets.items()}
    if eventual:
        # onsets whose agent is not in view right before them (e.g. it appears already in the junction): nothing to
        # predict; out of recall, and the rows toward them out of precision (2026-11-28, the user)
        for sp, t in data.items():
            unseen = unseen_onsets(t, box_visible(t, len(used)), all_onsets[sp], args.hr_lead)
            known[sp] = known[sp] & ~rows_toward(t, t["y_eval"], unseen)
            all_onsets[sp] = all_onsets[sp] - unseen
            onset_counts[sp]["unseen_before"] = len(unseen)
            print(f"[Hand rules] {sp}: {len(unseen)} onsets without the agent in view right before them, not counted")
    scope_onsets = {sp: (eventual_onsets(t, known[sp], all_onsets[sp], args.hr_lead) if eventual
                         else onset_set(t, known[sp]))
                    for sp, t in data.items()}
    for sp in data:                         # the onsets counted (recall) and why the others are not
        c = onset_counts[sp]
        c["counted"] = len(scope_onsets[sp])
        c["other_excluded"] = c["all"] - c["unseen_before"] - c["counted"]

    def stats(sp, t, m):
        """Rows, hit rows, onsets (in scope, predicted), precision and onset recall of the rows m."""
        hit = m & t["y_eval"]
        ons = (eventual_onsets(t, m & known[sp], scope_onsets[sp], args.hr_lead) if eventual
               else onset_set(t, m) & scope_onsets[sp])
        rows, hits = int(m.sum()), int(hit.sum())
        s = {"rows": rows, "hit_rows": hits, "negatives": rows - hits, "onsets": len(ons),
             "precision": hits / max(rows, 1), "onset_recall": len(ons) / max(len(scope_onsets[sp]), 1)}
        if eventual:        # per prediction (`predictions`): the main precision; the row one kept as row_precision
            npred, right = predictions(t, m)
            s.update(row_precision=s["precision"], predictions=npred, right_predictions=right,
                     precision=right / max(npred, 1))
        return s

    base = {sp: stats(sp, t, known[sp]) for sp, t in data.items()}

    return types.SimpleNamespace(**{k: v for k, v in locals().items() if k != "args"})


def main():
    parser = add_args(utils_pipe.get_parser())
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    args.run_dir = args.output_dir / "runs" / args.run_id
    cfg = step05.get_cfg(config.get_step_05_input(args))
    device = cfg["device"]
    # every run in its own folder (statistics and keyframes; 2026-11-29, the user: download one folder):
    # <output_dir>/sync/<date-time>_hand_<head>_<rule set name or rule hash>[_eventual]/ (`config.sync_dir`)
    set_name = args.hr_rules[1:] if args.hr_rules.startswith("@") else None
    args.hr_rules, args.hr_scope = resolve(args.hr_rules, "rules"), resolve(args.hr_scope, "scope")
    run_tag = set_name or hashlib.md5((args.hr_rules + args.hr_scope).encode()).hexdigest()[:6]
    run_out = config.sync_dir(args, f"hand_{args.hr_head.replace(':', '_')}_{run_tag}"
                                    + ("_eventual" if args.hr_eventual == "True" else ""))
    c = prepare(args, cfg)
    (data, known, sim, sim_unknown, base, eventual, onset_counts, rules, labels, scope, col, used, mask, stats,
     next_actions, H, S, w, sel_names, tr_ids, va_ids) = (
        c.data, c.known, c.sim, c.sim_unknown, c.base, c.eventual, c.onset_counts, c.rules, c.labels, c.scope, c.col,
        c.used, c.mask, c.stats, c.next_actions, c.H, c.S, c.w, c.sel_names, c.tr_ids, c.va_ids)
    out = []
    union = {sp: torch.zeros(len(t["F"]), dtype=torch.bool, device=device) for sp, t in data.items()}
    union_all = {sp: torch.zeros(len(t["F"]), dtype=torch.bool, device=device) for sp, t in data.items()}

    text = rule_text
    for r, lab in list(zip(rules, labels)) + [(None, None)]:
        res = {"rule": (f"[{lab}] " if lab else "") + text(r) if r else "UNION of the rules above"}
        for sp, t in data.items():
            m_all = mask(t, r) if r else union_all[sp]
            m = m_all & known[sp] if r else union[sp]
            if r:
                union[sp] |= m
                union_all[sp] |= m_all
            s = stats(sp, t, m)
            fp = fp_classes(t, m & ~t["y_eval"], H, S, masks=True)      # eventual: only after / never are wrong
            fm = fp.pop("_masks")
            neg = max(int((m & ~t["y_eval"]).sum()), 1)
            fp["timing"] = sum(fp[k]["share"] for k in ("early", "later", "after"))
            # never: the agent stays in view over the horizon without doing it (seen) or leaves the view before the
            # horizon (whether it does it later is not seen)
            seen = fm["never"] & (t["leave"] >= H)
            fp["never_seen"] = float(seen.sum()) / neg
            fp["never_left"] = float((fm["never"] & (t["leave"] < H)).sum()) / neg
            fp["never_next"] = next_actions(t, seen)
            dropped = int((m_all & ~known[sp]).sum())
            # predictions whose outcome the simulator did not record (excluded from P)
            unrec = predictions(t, m_all & sim_unknown[sp])[0] if sp in sim_unknown else 0
            # recall of the hit rows in scope (all of them without --hr_scope)
            row_r = s["hit_rows"] / max(base[sp]["hit_rows"], 1)
            res[sp] = {**s, "row_recall": row_r, "fp": fp,
                       "f1_rows": 2 * s["precision"] * row_r / max(s["precision"] + row_r, 1e-9),
                       # eventual: F1 of the per-prediction precision and the onset recall
                       "f1": (2 * s["precision"] * s["onset_recall"] / max(s["precision"] + s["onset_recall"], 1e-9)
                              if eventual else None),
                       "dropped": dropped, "dropped_share": dropped / max(int(m_all.sum()), 1),
                       "not_recorded": unrec}
        out.append(res)
        tr, va = res["train"], res["val"]
        print(f"[Hand rules] train P {tr['precision']:.3f} onsets {tr['onsets']} | val P {va['precision']:.3f} "
              f"(dropped {va['dropped_share']:.2f}) "
              f"onset R {va['onset_recall']:.3f} never {va['fp']['never']['share']:.2f}  {res['rule']}")

    oc = lambda c: (f"{c['counted']} of {c['all']} onsets counted ({c['unseen_before']} without the agent in view "
                    f"the {args.hr_lead} frames before, {c['other_excluded']} out of scope or without a counted row "
                    f"before)")
    md = [f"# Hand rules of {args.hr_head}", "",
          f"Onsets: train {oc(onset_counts['train'])}; val {oc(onset_counts['val'])}.", "",
          f"Train {len(tr_ids)} videos, base P {base['train']['precision']:.4f}, {base['train']['onsets']} onsets; "
          f"val {len(va_ids)} videos, base P {base['val']['precision']:.4f}, {base['val']['onsets']} onsets. "
          f"Negatives by what the agent does (share of the rule's negative rows): early = its onset comes later "
          f"within {H} frames, never = it has no onset. Only rows with a known outcome count (base P too): rows without a "
          f"hit where the agent leaves the view within the hit window ({w * S / 10:g} s) are dropped (val dropped: "
          f"their share of the rule's rows)." + (f" Scope: only the rows where {rule_text(scope)} holds; recall of the "
          f"onsets in scope; F1 of row P and row recall." if scope else "") +
          (f" Eventual (no timing): a row is right if the agent does {args.hr_head} at any later time in the video, "
           f"wrong otherwise (also if it leaves the view or the video ends first); onset recall: onsets with a rule row of the "
           f"agent in view >= {args.hr_lead} frame(s) before them (after its previous onset; onsets without such a "
           f"frame, e.g. the agent appears in the junction, are not counted, nor the rows toward "
           f"them in precision); only rows with the agent in view. P per prediction: the rows of one agent toward the "
           f"same next onset are one prediction, right iff the agent does {args.hr_head} in the end (a car predicted "
           f"while it waits counts once), wrong iff it never does in the video after them; row P: per row as before; "
           f"F1 of P and onset recall; the timing is evaluated separately." +
           (f" No predictions in the video's last {args.hr_tail} frames ({args.hr_tail / 10:g} s): they only show "
            f"the outcomes of the earlier rows." if args.hr_tail > 0 else "") +
           (" Unverifiable: predictions whose outcome the video does not show (no onset seen later and the agent "
            "leaves the view before the video's end), out of P and R; a prediction is wrong only if the agent stays "
            "in view to the video's end without the onset." if sim is None else "") +
           (f" Right / wrong by the simulator (2026-11-30): the vehicle enters the junction (an internal junction edge) "
            f"at or after the prediction, visible or not; not recorded: still before the junction at the last "
            f"recorded state (the clip's end + 1 s), excluded from P (their rows counted in dropped)." if sim is not None else "")
           if eventual else ""), "",
          *(["| train P | train onsets | val P | val predictions (right / all) | val unverifiable | val row P | "
             "val dropped | val onset R | val F1 | rule |", "|---|---|---|---|---|---|---|---|---|---|"] if eventual else
            ["| train P | train onsets | val P | val dropped | val onset R | val row R | val F1 | val early | "
             "val never | rule |", "|---|---|---|---|---|---|---|---|---|---|"])]
    for x in out:
        tr, va = x["train"], x["val"]
        if eventual:
            md.append(f"| {tr['precision']:.3f} | {tr['onsets']} | {va['precision']:.3f} | "
                      f"{va['right_predictions']} / {va['predictions']} | {va['not_recorded']} | "
                      f"{va['row_precision']:.3f} | "
                      f"{va['dropped_share']:.2f} | {va['onset_recall']:.3f} | {va['f1']:.3f} | {x['rule']} |")
            continue
        md.append(f"| {tr['precision']:.3f} | {tr['onsets']} | {va['precision']:.3f} | "
                  f"{va['dropped_share']:.2f} | {va['onset_recall']:.3f} | "
                  f"{va['row_recall']:.3f} | {va['f1_rows']:.3f} | {va['fp']['early']['share']:.2f} | {va['fp']['never']['share']:.2f} | "
                  f"{x['rule']} |")
    acts = lambda x: ", ".join(f"{a} {v:.2f}" for a, v in x["top"]) + f"; nothing new {x['nothing_new']:.2f}"
    md += ["", "## Failures on val: timing or another action", "",
           f"Shares of the rule's negative rows (known outcome). timing: the agent does {args.hr_head} but outside the "
           f"hit window (early / later / after); never, seen: it stays in view {H / 10:g} s and does not; never, left "
           f"later: it leaves the view within {H / 10:g} s (after the hit window) without doing it, later unknown. Next "
           f"actions of the 'never, seen' rows: its labels switching on within {w * S / 10:g} s and {H / 10:g} s.", "",
           f"| rule | timing | never, seen | never, left later | next within {w * S / 10:g} s "
           f"| next within {H / 10:g} s |", "|---|---|---|---|---|---|"]
    for x in out:
        f = x["val"]["fp"]
        md.append(f"| {x['rule']} | {f['timing']:.2f} | {f['never_seen']:.2f} | {f['never_left']:.2f} | "
                  f"{acts(f['never_next']['hit_window'])} | {acts(f['never_next']['horizon'])} |")
    # Traffic light size: precision per decile of the TL height (train deciles), all rows and the first rule's rows
    trh = data["train"]["tl_h"]
    q = torch.quantile(trh[~torch.isnan(trh)].float().cpu(), torch.linspace(0.1, 0.9, 9)).tolist() if \
        (~torch.isnan(trh)).any() else []
    edges = [0.0] + q + [float("inf")]
    first_rule = rules[0] if rules else None
    later_rows = {}                                                         # the agent does it later (any time)
    for sp, t in data.items():
        fa = fp_classes(t, torch.ones_like(t["y"]), H, S, masks=True)["_masks"]
        later_rows[sp] = t["y"] | fa["early"] | fa["later"]
    tl_rows = []
    for i in range(len(edges)):
        row = {"bin": "none" if i == len(edges) - 1 else [edges[i], edges[i + 1]]}
        for sp, t in data.items():
            hh = t["tl_h"]
            b = torch.isnan(hh) if i == len(edges) - 1 else (hh >= edges[i]) & (hh < edges[i + 1])
            b = b & known[sp]
            ev = later_rows[sp]
            rm = b & mask(t, first_rule) if first_rule else b
            row[sp] = {"rows": int(b.sum()), "precision": float(t["y_eval"][b].float().mean()) if b.any() else 0.0,
                       "eventual": float(ev[b].float().mean()) if b.any() else 0.0,
                       "rule_rows": int(rm.sum()), "rule_precision": float(t["y_eval"][rm].float().mean()) if rm.any() else 0.0}
        tl_rows.append(row)
    lab0 = (f"[{labels[0]}]" if labels and labels[0] else "the first rule") if first_rule else "-"
    md += ["", "## Traffic light size (height of the largest TL box, share of the image height)", "",
           f"Per train decile of the height and without a traffic light: P = hit within the window; eventual = the "
           f"car does {args.hr_head} later at any time; rule: the rows of {lab0}. Base val P "
           f"{base['val']['precision']:.3f}.", "",
           "| TL height | train rows | train P | val rows | val P | val eventual | rule val rows | rule val P |",
           "|---|---|---|---|---|---|---|---|"]
    for r in tl_rows:
        bt = "no TL" if r["bin"] == "none" else f"[{r['bin'][0]:.3f}, {r['bin'][1]:.3f})"
        tr, va = r["train"], r["val"]
        md.append(f"| {bt} | {tr['rows']} | {tr['precision']:.3f} | {va['rows']} | {va['precision']:.3f} | "
                  f"{va['eventual']:.3f} | {va['rule_rows']} | {va['rule_precision']:.3f} |")
    stem = run_out / f"hand_{args.hr_head.replace(':', '_')}"
    open(f"{stem}.md", "w").write("\n".join(md) + "\n")
    utils_data.save_json(_plain({"head": args.hr_head, "scope": to_readable(args.hr_scope), "eventual": eventual, "onset_counts": onset_counts, "base": base, "rules": out, "tl_size": tl_rows}), f"{stem}.json")
    print("\n".join(md))
    print(f"\n[Hand rules] {stem}.md / .json")

    # keyframes of the val errors of the rules' union, in the same run (2026-11-28, the user: one command)
    if args.hr_vis > 0:
        from src.exp_roadpp import jun_keyframes                        # (it imports this module)
        t = data["val"]
        in_scope = mask(t, scope) if scope is not None else torch.ones_like(t["y"])
        if eventual:
            in_scope = in_scope & box_visible(t, len(used))
        if eventual and args.hr_tail > 0:    # no predictions in the video's last frames (as in the table)
            in_scope = in_scope & (t["to_end"] >= args.hr_tail)
        if sim is not None:     # the simulator's outcome not recorded: neither right nor wrong (as in the table)
            in_scope = in_scope & (t["sim_enter"] != arm_former.ENTER_UNKNOWN)
        elif eventual:          # the video does not show the outcome: neither right nor wrong (as in the table)
            in_scope = in_scope & (t["y_eval"] | (t["leave"] >= LEAVE_NEVER))
        m = torch.zeros_like(t["y"])
        for r in rules:
            m |= mask(t, r)
        cases, why_at = jun_keyframes.error_cases(
            t, m & in_scope, in_scope, rules, labels, col, t["leave"], t["next"], sel_names, t["vids"], args.hr_vis,
            H, S, eventual, args.hr_head, random.Random(0), lead=args.hr_lead, visible=box_visible(t, len(used)))
        out_dir = run_out / "keyframes"
        done = jun_keyframes.render_cases(cases, t["vids"], cfg, args.dataset_path, out_dir, args.hr_head, why_at)
        utils_data.save_json({"rules": to_readable(args.hr_rules), "scope": to_readable(args.hr_scope), "eventual": eventual, "cases": done},
                             out_dir / "cases.json")
    print(f"[Hand rules] run folder (download it): {run_out}")


if __name__ == "__main__":
    main()
