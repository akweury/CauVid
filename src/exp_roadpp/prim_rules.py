"""Rules over predicates invented from a fixed set of primitives (2026-12-05, the user: the predicates so far are hand
crafted; give a set of primitive principles as background knowledge, invent every predicate from them automatically,
make sure the search space contains the right answers (R1, R3, the red light, car following, yielding), describe many
physical quantities; and on simple levels like L0 / L1 a run must take minutes, not hours).

Replaces the hand-made `bp:` / `av:` predicates; the label atoms stay. Ego rows only (the head is an ego label), CPU.

Primitives (the background knowledge, fixed for every head and dataset):
  objects     the ego (the camera; its own labels only) and the agents per class group (GROUPS): per frame the box
              (h, w, centre x, bottom y, image fractions) and the labels (actions, locations)
  quantities  per agent: h, off = |cx - 0.5| (the ego heads along the image centre line), bottom y; their rates over
              RATE_K frames (looming d ln h / dt, lateral d off / dt); times to reach: tau = 1 / looming (contact, from
              the size alone: no distance or speed needed), tau_lat = off / (-d off / dt) (reaching the centre line);
              per class: the count; the ego: the scene's median looming (its speed; no change of it: that is the brake)
  comparisons q < c / q > c on doubling ladders (H_CUTS, ...: scale-free, not fitted to a dataset); rates: grows /
              shrinks above a ladder value or steady; tau < c seconds (TAU_CUTS)
  labels      every action / location label of the group, and a label family (all labels that start with a label:
              Xing* = Xing | XingFmLft | XingFmRht)
  events      any of the above became true a..b frames ago (RANGES over duration.BINS; gaps <= MIN_OFF joined),
              tracked per agent
  selection   per class group: any agent (exists); since p7 (2026-12-13) no centre / largest / lead selectors -
              several states of one agent are bound on demand (--pr_bind: veh.v:{Brake & in_lane & z<43}). An
              agent's events are its own (its age, not the scene's)
  negation    of the ego's labels, the counts and the "any" label states
  rules       conjunctions of up to --pr_max_len primitive atoms; head: an onset of the ego label --pr_head
Rows: ego frames t; positive: the head's onset lies in [t + 1 + LEAD0, t + W + LEAD0] (W = WINDOW: since 2026-12-07 the
whole detection window, --pr_event_lead - min lead; before 5 frames),
the ego not yet in the head label at t; negative: no onset in [t - NEG_BEFORE, t + NEG_AFTER], every NEG_STRIDE-th
frame, kept with probability --pr_neg_keep (weight NEG_STRIDE / keep: the precision is per frame).
Search (packed bit sets): every atom; a beam (--pr_beam rules, chosen by the Wilson lower bound of the train precision
and spread over the onsets: a rule enters if it covers an onset fewer than BEAM_PER_ONSET beam rules cover) extended
by every atom, --pr_children best children per parent, up to --pr_max_len atoms; candidates need >= --pr_min_onsets
train onsets. Kept (no cap on their number): val precision >= --pr_min_prec, >= --pr_min_val_onsets val onsets, then
near copies (Jaccard of the flagged val rows >= --pr_jaccard) and rules a kept subset rule matches in precision dropped.
Test: precision, onset recall, the explained share per brake cause (`brake_causes`, the latest run of the exp), AP of
the rule score (the best val precision of the holding rules) vs a gradient-boosted model on all atoms, the atoms the
kept rules use; self-check: the injected rules written in the primitives (CANONICAL) and whether the kept rules cover
their onsets.

Predicate invention (p2, 2026-12-05, the user: few rules with the precision of many; hundreds of kept rules are
variants of one rule, core & one of many context literals that approximate one latent concept): the kept rules are
clustered by their train onsets (`cluster_rules`); per cluster the core = the atom of its rules that covers most of
its onsets; the evidence = the other atoms of its rules plus, for a core on "any" agent of a group, the bound atoms
"exists an agent with the core and a GEO state" (the same agent; a second extraction pass, `process_bound`); the
invented predicate over <= --pr_evidence evidence atoms, the most onsets at train precision >= --pr_target_prec:
  A  at least m of k (m = 1: OR), greedy forward (`invent_mofn`)
  B  a sparse weighted threshold sum w_j e_j >= theta (L1 logistic path, `invent_linear`)
up to --pr_rules_per_cluster rules per cluster on the onsets left; small clusters keep their best rule; an invented
rule is kept if val precision >= --pr_min_prec. Report: rules, literals, precision, onset recall, AP of p1 / A / B
vs the gradient-boosted model; explained share per cause; the invented rules.

Residual invention (p5, 2026-12-05, the user: the junction approach / pedestrian-ahead brakes have no precise short
rule; build predicates from the weak cues that co-occur before them): from the train onsets rule set A misses, the
atoms enriched before them (p log(p / n), no near copies: Jaccard of the flagged rows < 0.8) form the pool; per core
(pool atoms covering the most residual onsets, no concept-model atom) at least m of <= --pr_res_evidence pool atoms
(greedy, exploring past steps below the target) or a sparse weighted sum, train precision >= --pr_res_prec,
val-reliable; repeated on the onsets left. R = A + these rules; the GBM also at R's FA/min.

    ./run_roadpp_docker.sh --gpu none --prim_rules -- --exp sumo_ped_l1 --machine dgx-jing
Writes <output_dir>/sync/<time>_prim_rules/prim_rules.md / .json.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # before numpy / sklearn load:
    os.environ.setdefault(_v, "8")      # several runs at once on all cores oversubscribe (2026-12-05)
import json
import math
import random
import re
import time
import warnings
import zlib
from collections import Counter, defaultdict
import builtins

_T0 = time.time()


def print(*a, **k):     # (2026-12-17, the user: faster conclusions) every "[Prim]" line with the minutes since start
    if a and isinstance(a[0], str) and a[0].startswith("[Prim]"):
        a = (f"[Prim +{(time.time() - _T0) / 60:.1f}m]" + a[0][6:],) + a[1:]
    builtins.print(*a, **k)
from pathlib import Path

import numpy as np

VERSION = "p7"      # p7 (2026-12-13, the user): no ranking selectors (centre / largest / lead) - "any" only, plus
#                     same-agent bound atoms (--pr_bind); p6 (2026-12-06): depth-based closing speed / TTC / own lane
FPS = 10
GROUPS = {"veh": ("Car", "Bus", "MedVeh", "LarVeh", "EmVeh"), "ped": ("Ped",), "cyc": ("Cyc", "Mobike"),
          "tl": ("TL",)}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
# (2026-12-13, the user) no designed "the largest / the nearest / the centre one" concepts: every group has only
# "any" (exists an agent); several states of the same agent are bound by --pr_bind (veh.v:{Brake & in_lane & z<43}).
# select_index stays for the diagnostics (fail_viz).
SELECTORS = {"veh": ("any",), "ped": ("any",), "cyc": ("any",), "tl": ("any",)}
H_CUTS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
OFF_CUTS = (0.025, 0.05, 0.1, 0.2, 0.4)
Y_CUTS = (0.55, 0.6, 0.7, 0.8, 0.9)
RATE_K = 10
LOOM_CUTS = (0.05, 0.2)             # |d ln h / dt| per s: the first is the steady band
LAT_CUTS = (0.02, 0.08)             # |d off / dt| image widths per s
TAU_CUTS = (1, 2, 3, 4, 6, 8)
TAU_LAT_CUTS = (1, 2, 4)
HW_CUTS = (1, 2, 3, 4)              # s to reach the agent's position at the ego's speed (headway; depth from the box bottom)
TTC_CUTS = (2, 3, 4, 6)             # s: depth / closing speed (time to contact along the line of sight)
CLOSE_CUTS = (1, 3, 6)              # m/s closing speed (the depth shrinks)
OPEN_CUTS = (1, 3, 6)               # m/s opening speed (the depth grows; --pr_two_sided; quantile: closing < 0)
VOBJ_CUTS = (1, 3)                  # m/s: the object's own speed along the line of sight (ego speed - closing): ~0 stopped
LATM_CUTS = (0.5, 1.0, 1.6, 2.5, 4.0)   # m: |lateral offset| from the ego's line (ground plane; 1.6 ~ half a lane)
LATV_CUTS = (0.3, 0.8, 1.5)         # m/s: the lateral offset grows (out: leaves the ego's line) / shrinks (in)
SIDE_M = 1.6                        # m: left / right of the ego's lane
COUNT_CUTS = (1, 2, 4, 8)
EGO_LOOM_CUTS = (0.05, 0.1, 0.2, 0.4)
# (2026-12-15) --pr_wod3d: Waymo v2 sensor quantities for ROAD++ (scripts/wod3d.py; tier A: vehicle pose + lidar
# boxes): they replace the box estimates of depth / lateral offset / own lane / closing / TTC / object speed / the
# ego's speed where a lidar box is matched, and add the deceleration states of an agent and of the ego
W3D = os.environ.get("PR_WOD3D", "")
# (2026-12-16) --pr_heading (with --pr_wod3d): the agent's orientation from its lidar box - yaw rate in the world frame
# (turning left / right; the box heading relative to the ego, differenced over YAW_K frames, + the ego's own turn) and
# its heading relative to the ego (same direction / oncoming / pointing left / right); generic states of every agent
HEADING = os.environ.get("PR_HEADING", "False") == "True"
YAW_CUTS = (0.05, 0.1, 0.2, 0.4)    # rad/s (~3, 6, 11, 23 deg/s): turning left (yaw_l>) / right (yaw_r>) faster than
YAW_K = 5                           # frames: the yaw rate over the last 0.5 s (backward: causal)
YAW_JUMP = 1.0                      # rad within YAW_K frames: a flipped box heading (front / back), not a turn -> n/a
HD_SAME, HD_OPP = 30.0, 150.0       # deg: |heading relative to the ego| below: same direction, above: oncoming
# (2026-12-16) --pr_two_sided: the other side of the one-sided metric ladders - the quantities exist already (closing
# is signed, v_obj / acc3 too), only the atoms were missing: opening>c (the distance to the ego grows faster than c
# m/s), dist_steady (|closing| < STEADY_V), v_obj>=c (the agent itself moves), acc>c (it speeds up; --pr_wod3d)
TWO_SIDED = os.environ.get("PR_TWO_SIDED", "False") == "True"
STEADY_V = 0.5                      # m/s
# (2026-12-16) --pr_track_age: how long the agent has been visible - age<c (it appeared less than c s ago: entered the
# view, came out of an occlusion or grew above --pr_min_box_h) and age>=c; the age counts the frames since its current
# visible run began (gaps <= MIN_OFF joined, as run_ages); a generic state of every agent (a tracker's track age)
TRACK_AGE = os.environ.get("PR_TRACK_AGE", "False") == "True"
AGE_CUTS = (1, 2, 4, 8)             # s
# (2026-12-15, the user: far small objects are not considered) --pr_min_box_h: a road user's frame with a box lower
# than this share of the image height is dropped (box and labels; the agent is not visible there); traffic lights
# are kept. 0.03 ~ a car beyond ~80 m in the Waymo FRONT camera, outside the lidar labels (~75 m)
MIN_BOX_H = float(os.environ.get("PR_MIN_BOX_H", 0) or 0)
# (2026-12-15) agent heads: the scene atoms (veh.any:, veh.lead:, counts, ...) over the OTHER agents only; with the
# target among them, veh.any:dec>1 / veh.any:Brake held whenever the target itself slowed (a leak of self: atoms)
SCENE_OTHERS = os.environ.get("PR_SCENE_OTHERS", "True") == "True"
# (2026-12-15) --pr_temporal: motion over several frames, per group (any), self: and the ego, without event windows:
# speed change over the last w frames ("slow0.5s>1": the speed fell by > 1 m/s within 0.5 s - sudden; "slow2s>1"
# gradual; "fast2s>1" it sped up), and "held at some frame w frames ago" of the motion states, the labels and the
# speed changes ("was[20-40):fast2s>1 & slow0.5s>1": sped up 2-4 s ago, slows down now; an ended state is visible)
TEMPORAL = os.environ.get("PR_TEMPORAL", "False") == "True"
DV_WINS = (5, 20)                   # frames: the speed change over the last 0.5 s / 2 s
DV_CUTS = (1, 3)                    # m/s
PAST_WINS = ((5, 20), (20, 40))     # frames ago: [0.5-2) s, [2-4) s
PAST_FAMS = ("closing>", "grows>", "shrinks>", "v_obj<", "ttc<", "lat_in>", "lat_out>", "dec>", "slow", "fast",
             "yaw_", "opening>", "v_obj>=", "acc>")
# (2026-12-16, the user: a car first waits in the left / right arm, then turns, then moves away - the rules must see
# the order of such states) --pr_past_pose (with --pr_temporal): the past of the pose states too - the heading
# relative to the ego (hd_same / hd_opp / hd_left / hd_right) and the side (left_of_me / right_of_me / in_lane /
# out_lane): "was[20-40):hd_left" = pointed left (crossing from the right) at some frame 2-4 s ago, also if it no
# longer does or was hidden in between; and a third past window [4-8) s
PAST_POSE = os.environ.get("PR_PAST_POSE", "False") == "True"
POSE_FAMS = ("hd_", "left_of_me", "right_of_me", "in_lane", "out_lane")
if PAST_POSE:
    PAST_FAMS = PAST_FAMS + POSE_FAMS
    PAST_WINS = PAST_WINS + ((40, 80),)
# (2026-12-16, the user: turns are fast or slow - no fixed past windows, only the order) --pr_order: per agent
# "ever:X" = X held at some frame of the last ORDER_H frames (now included; a hidden agent holds nothing, so the
# horizon also stops at its appearance) for the pose and turn states, and "seq:A->B" = A held at some frame strictly
# before a frame where B held, both in the last ORDER_H frames, for the pairs of ORDER_STATES (heading, side, turn at
# 0.1 rad/s - the lowest yaw cut is noise). E.g. "self:seq:right_of_me->yaw_r>0.1 & self:opening>0.43".
ORDER = os.environ.get("PR_ORDER", "False") == "True"
# (2026-12-17, the user: rules over semantic states, not noisy signals) --pr_states: detected agent states as labels
# "st_<label>" (state_detect.py); --pr_st_order: "ever:st_X" / "seq:st_A->st_B" over the last ORDER_H frames
ST_ORDER = os.environ.get("PR_ST_ORDER", "False") == "True"
ORDER_H = 80                        # frames: 8 s
ORDER_FAMS = ("hd_", "left_of_me", "right_of_me", "in_lane", "out_lane", "yaw_")
ORDER_STATES = ("hd_same", "hd_opp", "hd_left", "hd_right", "left_of_me", "right_of_me", "yaw_l>0.1", "yaw_r>0.1")
DEC_CUTS = (0.5, 1.0, 2.0, 3.0)      # m/s^2: decelerating harder than
EGO_V_CUTS = (0.5, 2.0, 5.0, 10.0)   # m/s: the ego slower than
# (2026-12-18, AV-Mov diagnosis: the GBM's top split is ego:v<0.5, no rule uses the ego's speed) --pr_ego_kin: the
# ego's measured kinematics as first-class states like an agent's self: ladders - both sides (v<c and v>=c, dec>c and
# acc>c) and how long each has held (@[a-b) windows: "just started moving" = ego:v>=0.5@[0-5))
EGO_KIN = os.environ.get("PR_EGO_KIN", "False") == "True"
# (2026-12-18, AV-Mov: its onsets also follow a turn, the AV labels are exclusive) --pr_ego_yaw: the ego's measured yaw
# rate as states (with --pr_ego_kin: held-for windows): turning left / right faster than c (YAW_CUTS), straight
EGO_YAW = os.environ.get("PR_EGO_YAW", "False") == "True"


def ego_kin_states():
    """The ego's measured (Waymo) kinematic states, in column order."""
    out = [f"v<{c:g}" for c in EGO_V_CUTS] + [f"dec>{c:g}" for c in DEC_CUTS]
    if EGO_KIN:
        out += [f"v>={c:g}" for c in EGO_V_CUTS] + [f"acc>{c:g}" for c in DEC_CUTS]
    if EGO_YAW:
        out += [f"yaw_l>{c:g}" for c in YAW_CUTS] + [f"yaw_r>{c:g}" for c in YAW_CUTS] + [f"yaw<{YAW_CUTS[0]:g}"]
    return out
BINS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, None)]   # = duration.BINS
RANGES = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (3, 3), (4, 4)]    # [0-5) [5-10) [10-20) [5-20) [0-20) [20-40) [40-80)
MIN_OFF = 10                        # = duration.MIN_OFF_FRAMES
WINDOW = int(os.environ.get("PR_WINDOW", 5))          # --pr_window (frames predicted ahead; via the environment so
LEAD0 = int(os.environ.get("PR_MIN_LEAD", 0))        # the target window [o - LEAD0 - WINDOW, o - LEAD0) (--pr_min_lead)
NEG_BEFORE, NEG_AFTER, NEG_STRIDE = 10, max(20, WINDOW + LEAD0), 2      # spawned workers see it too)
LEADS_S = (0.5, 1, 2, 3, 4, 5)                        # tolerances of the prediction-horizon report (s)
# false alarms per minute of the fixed-budget comparison; (2026-12-19, the user: recall-FA curves, not two points)
# a dense grid - every budget is one val-chosen operating point per system (the curve's measured points)
BUDGETS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)
LABEL_DELAY = int(os.environ.get("PR_LABEL_DELAY", 0) or 0)   # --pr_label_delay (2026-12-15; the workers read the env):
                        # the head's label series shifted this many frames later - detection of the current state: an
                        # alarm in [o + D - lead, o + D) detects the onset o (D = lead = 20: the first 2 s of the action)
MIN_HISTORY = int(os.environ.get("PR_MIN_HISTORY", 0))   # --pr_min_history (frames; the workers read the env): an
                        # onset this early in a clip has no history to predict it from - not counted for any model
                        # (the clip before it is masked like an active head); 2026-12-08, default the 2 s window
MIN_LEAD = 0            # --pr_min_lead (frames): an alarm detects an onset only if it comes at least this early (the
                        # last MIN_LEAD frames before an onset are ignored: neither a detection nor a false alarm)
MAX_EARLY = 0           # --pr_max_early (frames; 0: off): an alarm episode counts for an onset only if it began at most
                        # this long before it (agent heads: 50; else one alarm over a whole track is a true episode)
TARGET_CAUSES = ("approach, straight", "pedestrian ahead (no R1)", "approach, turning")
BEAM_PER_ONSET = 3
MIN_LABEL_FRAMES = 20
CANONICAL = {"R1 (injected)": [("ego:AV-Mov", "ped.any:Xing*@[10-20)"), ("ego:AV-Mov", "ped.any:Xing*@[5-20)"),
                               ("ego:AV-Mov", "ped.any:Xing*@[0-20)")],
             "R3 (injected)": [("ego:AV-Mov", "veh.any:Brake@[5-20)"), ("ego:AV-Mov", "veh.any:Brake@[0-20)"),
                               ("ego:AV-Mov", "veh.any:Brake@[5-10)")]}
CAUSE_OF = {"R1 (injected)": "R1 pedestrian (injected)", "R3 (injected)": "R3 lead brakes (injected)"}
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def range_name(i, j):
    a, b = BINS[i][0], BINS[j][1]
    return f"[{a}-{b})" if b is not None else f"[{a}+)"


RANGE_NAMES = [range_name(i, j) for i, j in RANGES]
CORE_RE = re.compile(r"^(veh|ped|cyc)\.any:(?!was\[|ever:|seq:|(?:slow|fast)[0-9.]+s>)([^@]+)(?:@(\[[0-9+-]+\)))?$")
# (--pr_temporal states excluded: not per-frame states of one agent)


# ---------------------------------------------------------------- the grammar (names; pure)
Z_CUTS = (10, 20, 30, 50)           # m: ground-plane depth (the defaults; --pr_geo_cuts quantile replaces them)
# --pr_geo_cuts quantile (default since 2026-12-07; the user: the cut points must cover the data - with one lead the
# brakes come at TTC ~12 s, the fixed ladder stopped at 6 s): the cuts of these metric quantities are the quantiles
# GEO_LEVELS of the train agents' values (`geo_cuts`); the other states keep their fixed ladders
GEO_LEVELS = (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95)
GEO_Q = {"TTC_CUTS": "ttc", "CLOSE_CUTS": "closing", "VOBJ_CUTS": "v_obj", "HW_CUTS": "hw", "Z_CUTS": "Z",
         "LATM_CUTS": "latm", "LATV_CUTS": "latv", "OPEN_CUTS": "opening"}


def heading_names():
    """--pr_heading: the orientation states (geo_states / heading_states order)."""
    return ([f"yaw_l>{c:g}" for c in YAW_CUTS] + [f"yaw_r>{c:g}" for c in YAW_CUTS]
            + ["hd_same", "hd_opp", "hd_left", "hd_right"])


def two_sided_names():
    """--pr_two_sided: the other sides of the one-sided ladders (geo_states / two_sided_states order)."""
    return ([f"opening>{c:g}" for c in OPEN_CUTS] + ["dist_steady"] + [f"v_obj>={c:g}" for c in VOBJ_CUTS]
            + ([f"acc>{c:g}" for c in DEC_CUTS] if W3D else []))


def track_age_names():
    """--pr_track_age: (geo_states / track_age_states order)."""
    return [f"age<{c:g}" for c in AGE_CUTS] + [f"age>={c:g}" for c in AGE_CUTS]


def build_geo():
    return ([f"h>{c}" for c in H_CUTS] + [f"h<{c}" for c in H_CUTS] + [f"off<{c}" for c in OFF_CUTS]
            + [f"off>{c}" for c in OFF_CUTS] + [f"bottom>{c}" for c in Y_CUTS] + [f"bottom<{c}" for c in Y_CUTS]
            + [f"grows>{c}" for c in LOOM_CUTS] + [f"shrinks>{c}" for c in LOOM_CUTS] + ["size_steady"]
            + [f"to_centre>{c}" for c in LAT_CUTS] + [f"from_centre>{c}" for c in LAT_CUTS] + ["lateral_steady"]
            + [f"tau<{c}" for c in TAU_CUTS] + [f"tau_lat<{c}" for c in TAU_LAT_CUTS]
            + [f"hw<{c:g}" for c in HW_CUTS] + [f"hw>={c:g}" for c in HW_CUTS]
            + [f"ttc<{c:g}" for c in TTC_CUTS] + [f"closing>{c:g}" for c in CLOSE_CUTS]
            + [f"v_obj<{c:g}" for c in VOBJ_CUTS]
            + ["in_lane"]
            + [f"latm<{c:g}" for c in LATM_CUTS] + [f"latm>={c:g}" for c in LATM_CUTS]
            + [f"lat_out>{c:g}" for c in LATV_CUTS] + [f"lat_in>{c:g}" for c in LATV_CUTS]
            + ["out_lane", "left_of_me", "right_of_me"]
            + [f"z<{c:g}" for c in Z_CUTS] + [f"z>={c:g}" for c in Z_CUTS]
            + ([f"dec>{c:g}" for c in DEC_CUTS] if W3D else [])
            + (heading_names() if W3D and HEADING else [])
            + (two_sided_names() if TWO_SIDED else [])
            + (track_age_names() if TRACK_AGE else []))


def set_geo_cuts(cuts):
    """Replaces the metric GEO ladders ({ladder name: cuts}) and rebuilds GEO (this process; the workers read
    PR_GEO_CUTS at import)."""
    global GEO
    g = globals()
    for k, v in (cuts or {}).items():
        if k in GEO_Q and v:
            g[k] = tuple(float(x) for x in v)
    GEO = build_geo()


GEO = build_geo()
FIXED_GEO = {k: globals()[k] for k in GEO_Q}         # the hand ladders (cascade specs without their own cuts)
# (2026-12-16, the user: tune a found rule's thresholds to the data instead of choosing among fixed cuts) --pr_refine:
# every ladder gets a fine version (the coarse cuts + geometric steps of <= sqrt 2 between them + one step beyond each
# end; the quantile ladders: FINE_LEVELS); the search uses the coarse atoms only (the fine-only atoms are forbidden),
# then `refine_rules` moves each literal of a candidate to the cut of its fine ladder with the best train bound.
# The steady bands (size_steady, lateral_steady) keep the coarse first cut.
REFINE = os.environ.get("PR_REFINE", "False") == "True"


def label_atom_rx(vocab, ego_labels, keep=()):
    """(2026-12-16, the user) --pr_no_labels: predict from perception outputs only - the boxes / tracks / classes, the
    lidar quantities and the ego's odometry; no annotated label (actions, locations - also the small-letter ones xing,
    parking, rightParking -, traffic-light colours, the ego's own labels). The regex of the label atoms: a label of the
    vocabulary (or its family "Xing*") right after the subject or inside a bound atom, as a whole token."""
    labs = sorted({str(x) for v in (vocab or {}).values() for x in v if not str(x).startswith("st_")}
                  | {str(x) for x in (ego_labels or ())}, key=len, reverse=True)   # (st_*: detected, kept)
    # (2026-12-22, --pr_keep_labels) label families given back on top of perception (the SUMO information ablation)
    labs = [x for x in labs if x not in set(keep)]
    if not labs:
        return ""
    return r"(?:[:{]|& )(?:" + "|".join(re.escape(x) for x in labs) + r")\*?(?=$|@| |\})"
FINE_LEVELS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)    # (contains GEO_LEVELS)
REFINE_LADDERS = {"H_CUTS": (0.0, 1.0), "OFF_CUTS": (0.0, 0.5), "Y_CUTS": (0.0, 1.0), "LOOM_CUTS": (0.0, None),
                  "LAT_CUTS": (0.0, None), "TAU_CUTS": (0.0, None), "TAU_LAT_CUTS": (0.0, None),
                  "YAW_CUTS": (0.0, None), "DEC_CUTS": (0.0, None), "EGO_V_CUTS": (0.0, None),
                  "EGO_LOOM_CUTS": (0.0, None), **{k: (None, None) for k in GEO_Q}}     # (bounds of the values)
LOOM_STEADY, LAT_STEADY = LOOM_CUTS[0], LAT_CUTS[0]
_LADDERS_REFINED = False


def fine_ladder(cuts, lo=None, hi=None, r=2 ** 0.5):
    """The coarse cuts (kept as they are: the coarse atom names stay) + geometric steps of <= r between neighbours
    (arithmetic where a cut is <= 0) + one step beyond each end, within (lo, hi); new cuts at 2 significant digits."""
    c = sorted(cuts)
    new = []
    for a, b in zip(c, c[1:]):
        k = int(math.ceil(math.log(b / a) / math.log(r) - 1e-9)) if a > 0 else 2
        new += [a * (b / a) ** (i / k) if a > 0 else a + (b - a) * i / k for i in range(1, max(k, 1))]
    if c:
        new += [c[0] / r if c[0] > 0 else c[0] - (c[1] - c[0] if len(c) > 1 else 1.0),
                c[-1] * r if c[-1] > 0 else c[-1] + 1.0]
    out = list(c)
    for v in new:
        v = float(f"{v:.2g}")
        if (lo is None or v > lo) and (hi is None or v < hi) and all(abs(v - o) > 1e-12 * max(1.0, abs(o)) for o in out):
            out.append(v)
    return tuple(sorted(out))


def refine_ladders():
    """--pr_refine: every ladder of REFINE_LADDERS -> its fine version (once); GEO rebuilt."""
    global GEO, _LADDERS_REFINED
    if _LADDERS_REFINED:
        return
    g = globals()
    for k, (lo, hi) in REFINE_LADDERS.items():
        g[k] = fine_ladder(g[k], lo, hi)
    _LADDERS_REFINED = True
    GEO = build_geo()


def ladder_states():
    """The state names of every ladder (GEO + the ego's speed / deceleration ladders), for the fine-only set."""
    return (list(GEO) + [f"speed>{c}" for c in EGO_LOOM_CUTS] + [f"speed<{c}" for c in EGO_LOOM_CUTS]
            + ego_kin_states())


def atom_state(name):
    """'!veh.any:hw<4@[5-10)' -> 'hw<4' (the state between the subject and the event window)."""
    s = name.lstrip("!")
    return s.split(":", 1)[1].split("@", 1)[0] if ":" in s else s


if REFINE:
    refine_ladders()
if os.environ.get("PR_GEO_CUTS"):
    set_geo_cuts(json.loads(os.environ["PR_GEO_CUTS"]))


def geo_cuts(samples, levels=GEO_LEVELS):
    """{ladder: cuts} at the quantiles of the sampled values ({quantity: values}): closing / lateral speed of their
    positive part (the side the states test), the others of their finite values; 2 significant digits."""
    out = {}
    for lad, qn in GEO_Q.items():
        x = np.asarray(samples.get("closing" if qn == "opening" else qn, []), float)
        x = x[np.isfinite(x)]
        if qn == "opening":         # (--pr_two_sided) the negative part of the closing speed
            x = -x
        if qn in ("closing", "latv", "opening"):
            x = x[x > 0.05]
        if qn == "ttc":
            x = x[x < 60]
        if len(np.unique(x)) < 5:
            continue
        out[lad] = sorted({float(f"{v:.2g}") for v in np.quantile(x, levels)})
    return out


def load_geo_cuts(path):
    """(2026-12-22, real to sim) {ladder: cuts} of another run: a prim_rules.json ("geo_cuts"), a json dict, or a run
    log (its last "GEO cuts (train quantiles): HW_CUTS [..]; ..." line)."""
    txt = Path(path).read_text()
    if path.endswith(".json"):
        J = json.loads(txt)
        cuts = J.get("geo_cuts", J)
    else:
        ln = [x for x in txt.splitlines() if "GEO cuts (train quantiles): " in x]
        if not ln:
            raise SystemExit(f"--pr_geo_cuts_from {path}: no 'GEO cuts (train quantiles)' line")
        cuts = {}
        for part in ln[-1].split("GEO cuts (train quantiles): ", 1)[1].split("; "):
            k, _s, v = part.strip().partition(" ")
            cuts[k] = json.loads(v)
    bad = [k for k in cuts if k not in GEO_Q]
    if bad or not cuts:
        raise SystemExit(f"--pr_geo_cuts_from {path}: unknown ladders {bad} or none")
    return {k: [float(x) for x in v] for k, v in cuts.items()}


def _split_top(s, sep):
    """s split at sep outside {...} (bound atoms hold " & " inside their braces)."""
    out, d, cur, i = [], 0, [], 0
    while i < len(s):
        c = s[i]
        d += (c == "{") - (c == "}")
        if d == 0 and s.startswith(sep, i):
            out.append("".join(cur))
            cur, i = [], i + len(sep)
            continue
        cur.append(c)
        i += 1
    out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def _parse_rule_text(t):
    """A rule as main's rule_text prints it -> {form, theta, lits: [[atom names of an OR]]}; None: a weighted rule
    (its weights are not in the text)."""
    if " & [" in t:
        return None
    m = re.search(r" & at least (\d+) of \{(.*)\}$", t)
    if m:
        lits = [t[:m.start()].strip()] + _split_top(m.group(2), ", ")
        th = int(m.group(1))
    else:
        lits = _split_top(t, " & ")
        th = len(lits) - 1
    return {"form": "A", "theta": th, "lits": [_split_top(l_, " | ") for l_ in lits]}


def load_apply_rules(path):
    """(2026-12-22, real to sim G5, --pr_apply_from) the rules of another run's prim_rules.json: R and the ranked list
    as atom names. "rules_export" (runs since 2026-12-22: literals as atom lists, list clusters) or else parsed from
    the texts (invented_texts R, rule_list): no clusters there, the list score then is the best firing rule."""
    J = json.loads(Path(path).read_text())
    ex = J.get("rules_export")
    if ex:
        R = [r for r in ex.get("R") or []]
        L = [dict(r) for r in ex.get("list") or []]
        clusters = all(r.get("cluster") is not None for r in L)
        how = "rules_export"
    else:
        R = [x for x in (_parse_rule_text(t) for t in (J.get("invented_texts") or {}).get("R") or [])]
        L = []
        for e in (J.get("rule_list") or {}).get("rules") or []:
            r = _parse_rule_text(e["rule"])
            L.append(dict(r, p=float(e["pooled_precision"])) if r is not None else None)
        clusters = False
        how = "texts"
    tm = J.get("timing") or {}
    gx = J.get("gbm_export")
    return {"path": str(path), "tag": J.get("tag"), "head": (J.get("args") or {}).get("pr_head"), "how": how,
            "R": R, "list": L, "clusters": clusters, "list_score": (J.get("rule_list") or {}).get("score"),
            "gbm": gx, "src_budgets": tm.get("budgets"),
            "atoms": sorted({a for r in R + L if r for l in r["lits"] if l for a in l}
                            | set((gx or {}).get("features") or [])),
            "src_budgets_list": tm.get("budgets_list"), "src_frame_ap": tm.get("frame_ap"),
            "src_R_events": J.get("R_events")}


def apply_main(args, src, names, neg_src, paths, initargs):
    """(2026-12-22, real to sim G5) --pr_apply_from: the source run's rules (R, the ranked list with the source's
    pooled precisions) on this dataset's val / test, nothing learned here: R's events; R + list at fixed FA/min budgets
    with (theta, tau) chosen on this val (list_budgets; theta only none / R: the timing corrector is not transferred);
    the source's own (theta, tau) zero-shot; frame AP. A rule with an atom this run lacks is left out (reported)."""
    from concurrent.futures import ProcessPoolExecutor
    from src.exp_roadpp import config
    t0 = time.time()
    pos_of = {n: i for i, n in enumerate(names)}
    K0 = len(names) - len(neg_src)
    rx_b = re.compile(r"^(veh|ped|cyc|tl)\.v:\{(.*)\}$")

    def col_of(atom):           # -> (column in the K0 positive atoms, negated) or None
        neg = atom.startswith("!")
        a = atom[1:] if neg else atom
        m = rx_b.match(a)
        if m:
            a = bind_name(m.group(1), [x.strip() for x in m.group(2).split("&")])
        j = pos_of.get(a)
        return (j, neg) if j is not None and j < K0 else None
    miss = Counter()

    def compile_(r):
        if r is None:
            miss["<weighted rule>"] += 1
            return None
        cs, bad = [], []
        for l_ in r["lits"]:
            c_ = [col_of(a) for a in l_]
            bad += [a for a, c in zip(l_, c_) if c is None]
            cs.append(c_)
        if bad:
            miss.update(bad)
            return None
        return dict(r, cols=cs)
    Rc = [c for c in (compile_(r) for r in src["R"]) if c]
    Lc_all = [compile_(r) for r in src["list"]]
    Lc = [c for c in Lc_all if c]
    gsrc, gF, g_miss, gm = src.get("gbm"), None, [], None
    if gsrc:                    # (2026-12-23) the source's GBM: its feature atoms here; an atom this run lacks = 0
        import pickle
        with open(gsrc["pkl"], "rb") as fh:
            gm = pickle.load(fh)
        gF = [col_of(a) for a in gsrc["features"]]
        g_miss = [a for a, c in zip(gsrc["features"], gF) if c is None]
        print(f"[Prim] --pr_apply_from: the source GBM {gsrc['pkl']}: {len(gF) - len(g_miss)} of {len(gF)} feature "
              f"atoms here (missing as 0: {g_miss[:6]})", flush=True)
    need = sorted({j for r in Rc + Lc for l_ in r["cols"] for j, _n in l_}
                  | {c[0] for c in (gF or []) if c is not None})
    loc = {j: k for k, j in enumerate(need)}
    print(f"[Prim] --pr_apply_from {src['path']} ({src['how']}; source head {src['head']}, tag {src['tag']}): R "
          f"{len(Rc)} of {len(src['R'])} rules, list {len(Lc)} of {len(src['list'])} rules transferable; "
          f"{len(need)} atoms; missing atoms (rules left out): {dict(miss.most_common(8))}", flush=True)
    if src["head"] and src["head"] != args.pr_head:
        print(f"[Prim] --pr_apply_from: WARNING the source head {src['head']} is not {args.pr_head}", flush=True)

    def fire(Xn, r):
        L_ = []
        for l_ in r["cols"]:
            v = np.zeros(len(Xn), bool)
            for j, ng in l_:
                v |= ~Xn[:, loc[j]] if ng else Xn[:, loc[j]]
            L_.append(v)
        if len(L_) == 1:
            return L_[0]
        E = np.stack(L_[1:], 1)
        sc = E.astype(float) @ np.asarray(r["w"]) if r.get("form") != "A" and r.get("w") is not None else E.sum(1)
        return L_[0] & (sc >= r["theta"])
    pL = np.array([r["p"] for r in Lc], float)
    clL = np.array([r.get("cluster", k) for k, r in enumerate(Lc)], np.int64)
    noisy = src["clusters"] and src.get("list_score") == "noisyor"
    S, Sg = {}, {}
    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
        for s in ("val", "test"):
            units = []
            for _k, Xf, _Bf, onsets, active in fmap(ex, process_full, paths[s]):
                if Xf.shape[1] != K0:
                    raise SystemExit(f"[Prim] --pr_apply_from: {s} rows have {Xf.shape[1]} columns, {K0} atoms")
                units.append((Xf[:, need], list(onsets), np.asarray(active, bool)))
            Xs = np.concatenate([u[0] for u in units]) if units else np.zeros((0, len(need)), bool)
            uR = np.zeros(len(Xs), bool)
            for r in Rc:
                uR |= fire(Xs, r)
            sl = np.full(len(Xs), -1.0)
            if Lc:
                F = np.stack([fire(Xs, r) for r in Lc], 1)
                if noisy:           # as main: 1 - prod over clusters (1 - the best firing precision of the cluster)
                    P_ = np.where(F, pL[None, :], 0.0)
                    Pc = np.stack([P_[:, clL == c].max(1) for c in np.unique(clL)], 1)
                    sl = np.where(F.any(1), 1.0 - np.prod(1.0 - Pc, axis=1), -1.0)
                else:
                    sl = np.where(F.any(1), np.where(F, pL[None, :], -1.0).max(1), -1.0)
            off = np.cumsum([0] + [len(u[0]) for u in units])
            S[s] = [(uR[a:b], sl[a:b], u[1], u[2]) for (a, b), u in zip(zip(off[:-1], off[1:]), units)]
            if gm is not None:      # the GBM's probability per frame, in chunks (features as the source's uint8)
                gp = np.zeros(len(Xs))
                for a in range(0, len(Xs), 50000):
                    Xc = Xs[a:a + 50000]
                    G = np.zeros((len(Xc), len(gF)), np.uint8)
                    for k, c in enumerate(gF):
                        if c is not None:
                            G[:, k] = Xc[:, loc[c[0]]] ^ c[1]
                    gp[a:a + len(Xc)] = gm.predict_proba(G)[:, 1]
                Sg[s] = [(gp[a:b], u[1], u[2]) for (a, b), u in zip(zip(off[:-1], off[1:]), units)]

    def ev(f_of):
        a = [0, 0, 0, 0, 0]
        for k_, (u, sl_, o_, ac_) in enumerate(S_cur):
            a = [x + y for x, y in zip(a, event_counts(f_of(u, sl_), o_, ac_, args.pr_episode_gap,
                                                          args.pr_event_lead))]
        return {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9), "onsets": a[3], "detected": a[2], "false": a[1]}
    out = {"tag": args.pr_tag, "head": args.pr_head,
           "source": dict({k: v for k, v in src.items() if k not in ("R", "list", "atoms", "gbm", "src_budgets")},
                          gbm_pkl=(gsrc or {}).get("pkl")),
           "coverage": {"R": [len(Rc), len(src["R"])], "list": [len(Lc), len(src["list"])],
                        "missing": dict(miss.most_common(40)), "list_score": "noisyor" if noisy else "max"},
           "R_texts": [" & ".join(" | ".join(l_) for l_ in r["lits"]) for r in Rc]}
    for s in ("val", "test"):
        S_cur = S[s]
        out.setdefault("R", {})[s] = ev(lambda u, sl_: u)
    out["budgets_list"] = list_budgets(
        [(np.full(len(u), -1.0), u, sl_, o_, ac_) for u, sl_, o_, ac_ in S["val"]],
        [(np.full(len(u), -1.0), u, sl_, o_, ac_) for u, sl_, o_, ac_ in S["test"]], args)
    zs = []                     # the source's (theta, tau) as they are (zero-shot; an R + timing theta -> R alone)
    S_cur = S["test"]
    for r_ in src.get("src_budgets_list") or []:
        if "theta" not in r_:
            continue
        th, tau = r_["theta"], r_.get("tau")
        th_ = th if th in ("none", "R") else "R"
        tau_ = np.inf if tau is None else float(tau)
        zs.append(dict(budget=r_["budget"], theta=th, theta_used=th_, tau=tau, test=ev(
            lambda u, sl_: (np.zeros(len(u), bool) if th_ == "none" else u) | (sl_ >= tau_))))
    out["zero_shot"] = zs
    out["frame_ap"] = {"rules_list": frame_ap([(np.where(u, 2.0, sl_), o_, ac_) for u, sl_, o_, ac_ in S["test"]],
                                              args.pr_event_lead),
                       "list": frame_ap([(sl_, o_, ac_) for u, sl_, o_, ac_ in S["test"]], args.pr_event_lead)}
    # (2026-12-22, real to sim) chance level: the same alarm series circularly shifted by a random offset within each
    # unit (episode count / lengths kept, alignment with the onsets destroyed); SUMO's onsets are 2-9x denser than
    # ROAD++'s, so a random alarm hits more often there. Frame AP of a random score = the positive frame share.
    rng_c = np.random.default_rng(0)

    def chance(f_of, units, K):
        res = []
        for _ in range(K):
            a = [0, 0, 0, 0, 0]
            for u, sl_, o_, ac_ in units:
                f = f_of(u, sl_)
                if len(f):
                    f = np.roll(f, int(rng_c.integers(len(f))))
                a = [x + y for x, y in zip(a, event_counts(f, o_, ac_, args.pr_episode_gap, args.pr_event_lead))]
            res.append((a[0] / max(a[0] + a[1], 1), a[2] / max(a[3], 1), a[1] / max(a[4] / FPS / 60, 1e-9)))
        r_ = np.array(res)
        return {"event_precision": float(r_[:, 0].mean()), "event_recall": float(r_[:, 1].mean()),
                "fa_per_min": float(r_[:, 2].mean()), "q95_precision": float(np.quantile(r_[:, 0], 0.95)),
                "q95_recall": float(np.quantile(r_[:, 1], 0.95)), "K": K}
    pos_, tot_ = 0, 0
    for u, sl_, o_, ac_ in S["test"]:
        y_ = np.zeros(len(u), bool)
        for o in o_:
            y_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)] = True
        pos_ += int(y_[~ac_].sum()); tot_ += int((~ac_).sum())
    ch_b = []
    for r_ in out["budgets_list"]:
        if not r_.get("timed"):
            continue
        th_, tau_ = r_["theta"], np.inf if r_.get("tau") is None else float(r_["tau"])
        ch_b.append(dict(budget=r_["budget"], **chance(
            lambda u, sl_: (np.zeros(len(u), bool) if th_ == "none" else u) | (sl_ >= tau_), S["test"], 10)))
    out["chance"] = {"R_test": chance(lambda u, sl_: u, S["test"], 20), "budgets": ch_b,
                     "frame_ap_prevalence": pos_ / max(tot_, 1)}
    if gm is not None:          # (2026-12-23) the GBM transferred the same way: thresholds on this val (timed_budgets,
        def ev_g(th):           # the native protocol), the source's own val thresholds zero-shot, frame AP
            a = [0, 0, 0, 0, 0]
            for sc, o_, ac_ in Sg["test"]:
                a = [x + y for x, y in zip(a, event_counts(sc >= th, o_, ac_, args.pr_episode_gap, args.pr_event_lead))]
            return {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                    "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9)}
        gb = timed_budgets([], [], Sg["val"], Sg["test"], args)
        gz = [dict(budget=r_["budget"], theta=r_["gbm_val"]["theta"], test=ev_g(r_["gbm_val"]["theta"]))
              for r_ in src.get("src_budgets") or [] if r_.get("gbm_val")]
        out["gbm"] = {"pkl": gsrc["pkl"], "features": [len(gF) - len(g_miss), len(gF)], "missing": g_miss[:40],
                      "budgets": [{k: v for k, v in r_.items() if k in ("budget", "gbm_val", "gbm_test")} for r_ in gb],
                      "zero_shot": gz, "frame_ap": frame_ap(Sg["test"], args.pr_event_lead)}
        print(f"[Prim] transferred GBM: frame AP {out['gbm']['frame_ap']}; budgets " + "; ".join(
            f"{r_['budget']:g}: {r_['gbm_val']['event_recall']:.2f} / {r_['gbm_val']['fa_per_min']:.2f}"
            for r_ in gb if r_.get("gbm_val")), flush=True)
    out["time_s"] = round(time.time() - t0, 1)
    d_ = config.sync_dir(args, "r2s_apply_" + (args.pr_tag or args.pr_head.replace(":", "_")))
    with open(d_ / "r2s_apply.json", "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    Rt = out["R"]["test"]
    md = [f"# real to sim: {src['tag']} ({src['head']}) applied to {args.pr_tag} ({args.pr_head})", "",
          f"- transferable: R {len(Rc)}/{len(src['R'])}, list {len(Lc)}/{len(src['list'])} ({out['coverage']['list_score']})",
          f"- R test: P {Rt['event_precision']:.2f} R {Rt['event_recall']:.2f} FA/min {Rt['fa_per_min']:.2f} "
          f"({Rt['onsets']} onsets)",
          f"- frame AP R + list {out['frame_ap']['rules_list']}, list {out['frame_ap']['list']}", "",
          f"- chance (shifted alarms): R P {out['chance']['R_test']['event_precision']:.2f} (q95 "
          f"{out['chance']['R_test']['q95_precision']:.2f}) R {out['chance']['R_test']['event_recall']:.2f}; frame AP "
          f"{out['chance']['frame_ap_prevalence']:.3f}", "",
          "| budget | theta | tau | test recall | test FA/min | zero-shot recall | zero-shot FA/min |", "|---|---|---|---|---|---|---|"]
    zsb = {z["budget"]: z for z in zs}
    for r_ in out["budgets_list"]:
        z = zsb.get(r_["budget"])
        tt = r_.get("timed") or {}
        md.append(f"| {r_['budget']} | {r_.get('theta')} | {r_.get('tau')} | {tt.get('event_recall', float('nan')):.2f}"
                  f" | {tt.get('fa_per_min', float('nan')):.2f} | "
                  + (f"{z['test']['event_recall']:.2f} | {z['test']['fa_per_min']:.2f} |" if z else "- | - |"))
    (d_ / "r2s_apply.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[Prim] {d_}/r2s_apply.json / .md ({out['time_s']:.0f} s)", flush=True)


def families(labels):
    """{family name: member labels} of the labels that prefix other labels ("Xing*": Xing, XingFmLft, XingFmRht)."""
    out = {}
    for a in labels:
        mem = [b for b in labels if b.startswith(a) and b != a]
        if mem:
            out[a + "*"] = [a] + mem
    return out


def group_states(vocab_g):
    """State predicate names of one group: GEO, then its labels, then its label families."""
    return GEO + list(vocab_g) + list(families(vocab_g))


def dv_names():
    """The speed-change states (--pr_temporal): slow<w>s>c, fast<w>s>c."""
    return ([f"slow{w / FPS:g}s>{c:g}" for w in DV_WINS for c in DV_CUTS]
            + [f"fast{w / FPS:g}s>{c:g}" for w in DV_WINS for c in DV_CUTS])


def past_sources(base, labels):
    """The states of `base` whose past is kept: the motion families and the labels."""
    return [n for n in base if n.startswith(PAST_FAMS) or n in labels]


def temporal_names(vocab_g):
    """The temporal states of one group or self: (--pr_temporal; [] when off): the speed changes, then per past
    window the past of the motion states, the labels and the speed changes ("was[20-40):closing>3"); then the
    order states (--pr_order)."""
    out = []
    if TEMPORAL:
        src = past_sources(group_states(vocab_g) + dv_names(), set(vocab_g))
        out = dv_names() + [f"was[{a}-{b}):{n}" for a, b in PAST_WINS for n in src]
    return out + order_names(vocab_g)


def order_sources(vocab_g=()):
    """[(ever sources, seq states)]: --pr_order the GEO pose / turn states; --pr_st_order the detected states st_*."""
    out = []
    if ORDER:
        out.append(([n for n in GEO if n.startswith(ORDER_FAMS)], [n for n in ORDER_STATES if n in GEO]))
    if ST_ORDER:
        st = [n for n in vocab_g if str(n).startswith("st_")]
        out.append((st, st))
    return out


def order_names(vocab_g=()):
    """--pr_order / --pr_st_order: "ever:X" per source state, then "seq:A->B" per ordered pair ([] when off)."""
    return [x for ever, seq in order_sources(vocab_g)
            for x in [f"ever:{n}" for n in ever] + [f"seq:{a}->{b}" for a in seq for b in seq if a != b]]


def order_states(S, vocab_g=()):
    """(T, len(order_names(vocab_g))) of one agent from its states S (columns in group_states(vocab_g) order)."""
    st_ = group_states(vocab_g)
    parts = [_order_part(S, [st_.index(n) for n in ever], [st_.index(n) for n in seq])
             for ever, seq in order_sources(vocab_g)]
    return np.concatenate(parts, axis=1) if parts else np.zeros((S.shape[0], 0), bool)


def _order_part(S, ever_ix, seq_ix):
    T = S.shape[0]
    ever, seq = ever_ix, seq_ix
    t = np.arange(T)
    lo = np.clip(t - ORDER_H + 1, 0, T)
    if ever:
        E = S[:, ever].astype(bool)
        cs = np.vstack([np.zeros((1, E.shape[1]), np.int64), np.cumsum(E, axis=0, dtype=np.int64)])
        out = [(cs[t + 1] - cs[lo]) > 0]
    else:
        out = [np.zeros((T, 0), bool)]
    Q = S[:, seq].astype(bool)
    nxt, prv = [], []
    for k in range(Q.shape[1]):     # first frame >= s where A holds; last frame <= t where B holds
        nxt.append(np.minimum.accumulate(np.where(Q[:, k], t, T)[::-1])[::-1])
        prv.append(np.maximum.accumulate(np.where(Q[:, k], t, -1)))
    cols = []
    for i in range(len(seq)):
        first_a = nxt[i][lo]
        for j in range(len(seq)):
            if i == j:
                continue
            last_b = prv[j]
            cols.append((first_a <= t) & (last_b >= lo) & (first_a < last_b))
    out.append(np.stack(cols, axis=1) if cols else np.zeros((T, 0), bool))
    return np.concatenate(out, axis=1)


def ego_temporal_names(ego_labels):
    if not TEMPORAL:
        return []
    src = list(ego_labels) + dv_names()
    return [f"ego:{n}" for n in dv_names()] + [f"ego:was[{a}-{b}):{n}" for a, b in PAST_WINS for n in src]


def speed_change(v):
    """(T,) speed -> (T, len(dv_names())) bool: v(t) - v(t - w) < -c / > c (nan: false)."""
    T = len(v)
    cols_s, cols_f = [], []
    for w in DV_WINS:
        d = np.full(T, np.nan)
        if T > w:
            d[w:] = v[w:] - v[:-w]
        with np.errstate(invalid="ignore"):
            cols_s += [d < -c for c in DV_CUTS]
            cols_f += [d > c for c in DV_CUTS]
    return np.stack(cols_s + cols_f, axis=1)


def past_held(B):
    """(T, K) bool -> (T, K * len(PAST_WINS)): held at some frame s with a <= t - s < b (window by window)."""
    T, K = B.shape
    cs = np.vstack([np.zeros((1, K), np.int64), np.cumsum(B, axis=0, dtype=np.int64)])    # cs[i] = sum B[:i]
    out = []
    for a, b in PAST_WINS:
        t = np.arange(T)
        hi = np.clip(t - a + 1, 0, T)            # frames s <= t - a
        lo = np.clip(t - b + 1, 0, T)            # frames s >= t - b + 1
        out.append((cs[hi] - cs[lo]) > 0)
    return np.concatenate(out, axis=1)


def temporal_states(S, q, vocab_g):
    """(T, len(temporal_names)) of one agent: S = its agent_state (group_states order), q its quantities."""
    T = S.shape[0]
    out = [np.zeros((T, 0), bool)]
    if TEMPORAL:
        v = np.asarray(q.get("v_obj", np.full(T, np.nan)), float)
        D = speed_change(v)
        base = group_states(vocab_g) + dv_names()
        src = past_sources(base, set(vocab_g))
        ix = [base.index(n) for n in src]
        B = np.concatenate([S, D], axis=1)[:, ix]
        out = [D, past_held(B)]
    if ORDER or ST_ORDER:
        out.append(order_states(S, vocab_g))
    return np.concatenate(out, axis=1)


def atom_names(vocab, ego_labels, neg_states=False):
    """The atom vocabulary (fixed order): per group and selector the states, then their events; the counts; the ego's
    labels and their events, the ego's speed level; the negations. neg_states (--pr_neg_states, 2026-12-07): also the
    negation of every current state of every road-user selector ("!veh.lead:hw<1.3": no vehicle ahead within 1.3 s,
    also true when there is none) - the exceptions of default rules."""
    names, neg_of = [], []
    for g, sels in SELECTORS.items():
        st = group_states(vocab.get(g, []))
        nlab = len(vocab.get(g, [])) + len(families(vocab.get(g, [])))
        for s in sels:
            names += [f"{g}.{s}:{n}" for n in st]
            names += [f"{g}.{s}:{n}@{range_name(i, j)}" for n in st for i, j in RANGES]
            names += [f"{g}.{s}:{n}" for n in temporal_names(vocab.get(g, []))]
            if s == "any":
                neg_of += [f"{g}.{s}:{n}" for n in st[len(GEO):len(GEO) + nlab]]
            if neg_states and g in ("veh", "ped", "cyc"):
                neg_of += [f"{g}.{s}:{n}" for n in (st if s != "any" else st[:len(GEO)] + st[len(GEO) + nlab:])]
    for g in ("veh", "ped", "cyc"):
        names += [f"{g}.count>={c}" for c in COUNT_CUTS]
        neg_of += [f"{g}.count>={c}" for c in COUNT_CUTS]
    names += [f"ego:{a}" for a in ego_labels] + [f"ego:{a}@{range_name(i, j)}" for a in ego_labels for i, j in RANGES]
    names += [f"ego:speed>{c}" for c in EGO_LOOM_CUTS] + [f"ego:speed<{c}" for c in EGO_LOOM_CUTS]
    if W3D:
        names += [f"ego:{n}" for n in ego_kin_states()]
        if EGO_KIN:
            names += [f"ego:{n}@{range_name(i, j)}" for n in ego_kin_states() for i, j in RANGES]
    names += ego_temporal_names(ego_labels)
    neg_of += [f"ego:{a}" for a in ego_labels]
    return names + ["!" + n for n in neg_of], neg_of


# ---------------------------------------------------------------- per agent (numpy, pure)
def run_ages(S):
    """(T, K) bool -> (T, K) int: frames since the current run began (gaps <= MIN_OFF joined), -1 where false."""
    T, K = S.shape
    age = np.full((T, K), -1, dtype=np.int32)
    start = np.zeros(K, dtype=np.int64)
    last = np.full(K, -10 ** 6, dtype=np.int64)
    for t in range(T):
        x = S[t]
        new = x & (t - last > MIN_OFF)
        start[new] = t
        last[x] = t
        age[t, x] = (t - start[x]).astype(np.int32)
    return age


def in_ranges(age):
    """(T, K) ages -> (T, K, len(RANGES)) bool."""
    lo = np.array([BINS[i][0] for i, _j in RANGES])
    hi = np.array([BINS[j][1] if BINS[j][1] is not None else 10 ** 9 for _i, j in RANGES])
    a = age[:, :, None]
    return (a >= lo) & (a < hi)


def agent_quantities(box):
    """(T, 4) boxes (nan: absent) -> dict of (T,) quantities (nan where undefined)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.clip(box[:, 3] - box[:, 1], 1e-4, None)
        h[np.isnan(box[:, 3])] = np.nan
        cx = (box[:, 0] + box[:, 2]) / 2
        off = np.abs(cx - 0.5)
        T = len(box)
        loom, lat = np.full(T, np.nan), np.full(T, np.nan)
        if T > RATE_K:
            loom[RATE_K:] = (np.log(h[RATE_K:]) - np.log(h[:-RATE_K])) / (RATE_K / FPS)
            lat[RATE_K:] = (off[RATE_K:] - off[:-RATE_K]) / (RATE_K / FPS)
        tau = np.where(loom > 0.02, 1.0 / loom, np.inf)
        tau[np.isnan(loom)] = np.nan
        tau_lat = np.where(lat < -0.005, off / -lat, np.inf)
        tau_lat[np.isnan(lat)] = np.nan
    return {"h": h, "off": off, "bottom": box[:, 3], "loom": loom, "lat": lat, "tau": tau, "tau_lat": tau_lat,
            "x1": box[:, 0], "x2": box[:, 2]}


def geo_states(q):
    """(T, len(GEO)) bool of one agent's quantities (nan: false)."""
    h, off, y, lo, la, tau, tl = (q[k] for k in ("h", "off", "bottom", "loom", "lat", "tau", "tau_lat"))
    nan = np.full(len(h), np.nan)
    hw, ttc, vc, vo, ln = (q.get(k, nan) for k in ("hw", "ttc", "closing", "v_obj", "in_lane"))
    X, lv, Zd = q.get("X", nan), q.get("lat_v", nan), q.get("Z", nan)
    ax = np.abs(X)
    with np.errstate(invalid="ignore"):
        cols = ([h > c for c in H_CUTS] + [h < c for c in H_CUTS] + [off < c for c in OFF_CUTS]
                + [off > c for c in OFF_CUTS] + [y > c for c in Y_CUTS] + [y < c for c in Y_CUTS]
                + [lo > c for c in LOOM_CUTS] + [lo < -c for c in LOOM_CUTS] + [np.abs(lo) < LOOM_STEADY]
                + [la < -c for c in LAT_CUTS] + [la > c for c in LAT_CUTS] + [np.abs(la) < LAT_STEADY]
                + [tau < c for c in TAU_CUTS] + [tl < c for c in TAU_LAT_CUTS]
                + [hw < c for c in HW_CUTS] + [np.isfinite(hw) & (hw >= c) for c in HW_CUTS]
                + [ttc < c for c in TTC_CUTS] + [vc > c for c in CLOSE_CUTS] + [vo < c for c in VOBJ_CUTS]
                + [ln > 0.5]
                + [ax < c for c in LATM_CUTS] + [np.isfinite(ax) & (ax >= c) for c in LATM_CUTS]
                + [lv > c for c in LATV_CUTS] + [lv < -c for c in LATV_CUTS]
                + [ln < 0.5, X > SIDE_M, X < -SIDE_M]
                + [Zd < c for c in Z_CUTS] + [np.isfinite(Zd) & (Zd >= c) for c in Z_CUTS]
                + ([q.get("acc3", nan) < -c for c in DEC_CUTS] if W3D else [])
                + (heading_states(q, len(h)) if W3D and HEADING else [])
                + (two_sided_states(q, len(h)) if TWO_SIDED else [])
                + (track_age_states(h) if TRACK_AGE else []))
    return np.stack(cols, axis=1)


def track_age_states(h):
    """--pr_track_age: (the track_age_names order) bool columns from the box height series (nan: not visible)."""
    age = run_ages(~np.isnan(h)[:, None])[:, 0]          # frames since the visible run began; -1: not visible
    return ([(age >= 0) & (age < c * FPS) for c in AGE_CUTS] + [age >= c * FPS for c in AGE_CUTS])


def two_sided_states(q, T):
    """--pr_two_sided: (the two_sided_names order) bool columns; nan: false."""
    nan = np.full(T, np.nan)
    vc, vo = q.get("closing", nan), q.get("v_obj", nan)
    with np.errstate(invalid="ignore"):
        return ([vc < -c for c in OPEN_CUTS] + [np.abs(vc) < STEADY_V] + [vo >= c for c in VOBJ_CUTS]
                + ([q.get("acc3", nan) > c for c in DEC_CUTS] if W3D else []))


def heading_states(q, T):
    """--pr_heading: (the heading_names order) bool columns from q["yaw"] (rad/s, world frame, left +) and q["rel_hd"]
    (rad, the agent's heading relative to the ego's, left +); nan: false."""
    nan = np.full(T, np.nan)
    yw, rh = q.get("yaw", nan), q.get("rel_hd", nan)
    with np.errstate(invalid="ignore"):
        a = np.degrees(np.abs(rh))
        side = (a >= HD_SAME) & (a <= HD_OPP)
        return ([yw > c for c in YAW_CUTS] + [yw < -c for c in YAW_CUTS]
                + [a < HD_SAME, a > HD_OPP, side & (rh > 0), side & (rh < 0)])


def agent_yaw(hd, ego_yaw, k=None, fps=None):
    """(rel_hd, yaw) of one agent: hd (T,) its box heading relative to the ego (rad, nan: no lidar box), ego_yaw (T,)
    the ego's yaw rate (rad/s). rel_hd wrapped to (-pi, pi]; yaw = (change of the relative heading over the last k
    frames + the ego's own turn over them) / (k / fps): the agent's turn in the world frame (left +); n/a where a
    frame is missing or the heading jumps by more than YAW_JUMP (a front / back flip of the box)."""
    k, fps = k or YAW_K, fps or FPS
    hd = np.asarray(hd, float)
    T = len(hd)
    rel = np.angle(np.exp(1j * hd))
    yaw = np.full(T, np.nan)
    if T > k:
        d = np.angle(np.exp(1j * (hd[k:] - hd[:-k])))
        d = np.where(np.abs(d) > YAW_JUMP, np.nan, d)
        eh = np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(ego_yaw, float)))]) / fps
        yaw[k:] = (d + (eh[k + 1:] - eh[1:-k])) / (k / fps)
    return rel, yaw


def select_index(qs, present, which):
    """(T,) index of the selected agent per frame (-1: none): "centre" = box spans x = 0.5, the tallest such;
    "largest" = the tallest."""
    T = present.shape[1] if present.ndim == 2 else 0
    if not len(qs):
        return np.full(T, -1)
    if which == "lead":             # the nearest agent in the ego's lane (ground-plane depth / lateral offset)
        Zs = np.stack([np.where(np.nan_to_num(q.get("in_lane", np.zeros(T)), nan=0.0) > 0.5, q["Z"], np.inf)
                       if "Z" in q else np.full(T, np.inf) for q in qs])
        Zs = np.where(present & np.isfinite(Zs), Zs, np.inf)
        idx = Zs.argmin(axis=0)
        idx[~np.isfinite(Zs.min(axis=0))] = -1
        return idx
    H = np.stack([np.nan_to_num(q["h"], nan=-1.0) for q in qs])           # (A, T)
    ok = present.copy()
    if which == "centre":
        x1 = np.stack([np.nan_to_num(q["x1"], nan=9.0) for q in qs])
        x2 = np.stack([np.nan_to_num(q["x2"], nan=-9.0) for q in qs])
        ok &= (x1 < 0.5) & (x2 > 0.5)
    H = np.where(ok, H, -1.0)
    idx = H.argmax(axis=0)
    idx[~ok.any(axis=0)] = -1
    return idx


# ---------------------------------------------------------------- one video (worker)
_G = {}


def _init(labels_json, vocab, ego_labels, head, neg_keep, names, bound=(), extra=None, inv=None, names_prim=None,
          truth=None, bk=False, ac=None):
    _G.update(labels=labels_json, vocab=vocab, ego_labels=ego_labels, head=head, neg_keep=neg_keep, names=names,
              bound=list(bound), extra=extra, inv=inv, names_prim=names_prim, truth=truth, bk=bk, ac=ac,
              ahead=agent_head(head))
    _G["bind"] = json.loads(os.environ.get("PR_BIND") or "null")    # (2026-12-13) --pr_bind: the bound atoms
    _G.pop("bind_parsed", None)


# ---------------------------------------------------------------- same-agent bound atoms (p7, 2026-12-13)
# The user: no "largest / nearest / centre" selectors; bind several states to one agent instead. A bound atom
# "veh.v:{Brake@[0-5) & in_lane & z<43}" holds when one vehicle has all its literals at once (an agent's events are
# its own). The literals are "any" atoms of one group without the "<group>.any:" prefix, sorted.
BIND_GROUPS = ("veh", "ped", "cyc", "tl")


def bind_literal(name):
    """"veh.any:z<43@[0-5)" -> ("veh", "z<43@[0-5)"); None for negations and the other atoms."""
    if name.startswith("!"):
        return None
    for g in BIND_GROUPS:
        if name.startswith(f"{g}.any:"):
            lit = name[len(g) + 5:]
            if lit.startswith(("was[", "ever:", "seq:")) or re.match(r"(slow|fast)[0-9.]+s>", lit):
                return None     # (--pr_temporal states: per agent over time, not bound to one agent per frame)
            return g, lit
    return None


def bind_name(g, lits):
    return f"{g}.v:{{" + " & ".join(sorted(lits)) + "}"


def bind_parse(lit, voc):
    """A literal -> (state index in group_states(voc), window index in RANGE_NAMES or None)."""
    st, _sep, win = lit.partition("@")
    return group_states(voc).index(st), (RANGE_NAMES.index(win) if win else None)


def bind_cols(T, agents):
    """(T, len(_G["bind"])) bool: per bound atom, exists one agent of its group with all its literals."""
    spec = _G.get("bind")
    if not spec:
        return np.zeros((T, 0), bool)
    if "bind_parsed" not in _G:
        _G["bind_parsed"] = [(b["g"], [bind_parse(l, _G["vocab"].get(b["g"], [])) for l in b["lits"]]) for b in spec]
    out = np.zeros((T, len(spec)), bool)
    per = {}
    for g in {g for g, _l in _G["bind_parsed"]}:
        voc = _G["vocab"].get(g, [])
        fam = families(voc)
        per[g] = [agent_state(r, agent_quantities(r["box"]), voc, fam, T) for r in agents.values() if r["group"] == g]
    ages = {}
    for j, (g, lits) in enumerate(_G["bind_parsed"]):
        for a, st in enumerate(per[g]):
            m = np.ones(T, bool)
            for k, r in lits:
                if r is None:
                    m &= st[:, k]
                else:
                    if (g, a, k) not in ages:
                        ages[(g, a, k)] = in_ranges(run_ages(st[:, [k]]))[:, 0, :]
                    m &= ages[(g, a, k)][:, r]
                if not m.any():
                    break
            out[:, j] |= m
    return out


def process_bind_units(path):
    """The bound atoms of one video's rows, per unit (the rows of `process_units`, the same order)."""
    _vid, T, agents, _ego, units = _video_rows(path)
    B = bind_cols(T, agents)
    return [B[u["t"]] if len(u["t"]) else np.zeros((0, B.shape[1]), bool) for u in units]


def bind_requests(rules, names, lb, max_n, ext_n, ext_lits, max_size):
    """The bound atoms to add: per candidate rule (best train bound first), its literals of one group (>= 2) bound
    to one agent; then the ext_n best of them (size < max_size) each with one more state of the same agent (every
    current state of the group: the descriptors, e.g. in_lane / left_of_me / IncomLane). -> [{"g", "lits"}]"""
    seen, base = set(), []
    for i in np.argsort(-np.asarray(lb), kind="stable"):
        by_g = defaultdict(list)
        for a in rules[i]:
            bl = bind_literal(names[a])
            if bl:
                by_g[bl[0]].append(bl[1])
        for g, ls in by_g.items():
            key = (g, tuple(sorted(set(ls))))
            if 2 <= len(key[1]) <= max_size and key not in seen:
                seen.add(key)
                base.append(key)
        if len(base) >= max_n:
            break
    out = list(base)
    for g, ls in [b for b in base if len(b[1]) < max_size][:ext_n]:
        for d in ext_lits.get(g, []):
            key = (g, tuple(sorted(set(ls) | {d})))
            if len(key[1]) == len(ls) + 1 and key not in seen:
                seen.add(key)
                out.append(key)
    return [{"g": g, "lits": list(ls)} for g, ls in out]


def calib_excluded(uid):
    """(2026-12-15, --pr_calib_exclude) True for a tube of the intervened entity: it does not enter the video-level
    estimates (horizon, box-based ego speed), so deleting it changes only its own atoms (ROAD++ do-pairs: deleting a
    parked car otherwise moved the horizon / the ego speed and with them every agent's depth atoms)."""
    suf = os.environ.get("PR_CALIB_EXCLUDE", "")
    return bool(suf) and str(uid).endswith(f"-{suf}")


def calibrate_horizon(agents):
    """The image row of the horizon of one video (geo3d.calibrate in numpy): Car boxes on the ground, bottom y2 =
    horizon + r * height, least squares refit without outliers; 0.5 with fewer than 20 boxes."""
    from src.exp_roadpp.geo3d import EDGE
    hs, ys = [], []
    for u, r in agents.items():
        if r.get("cls") != "Car" or calib_excluded(u):
            continue
        b = r["box"][~np.isnan(r["box"][:, 3])]
        ok = (b[:, 0] > EDGE) & (b[:, 2] < 1 - EDGE) & (b[:, 1] > EDGE) & (b[:, 3] < 1 - EDGE) & (b[:, 3] - b[:, 1] > 0.01)
        hs.append(b[ok, 3] - b[ok, 1]); ys.append(b[ok, 3])
    h = np.concatenate(hs) if hs else np.zeros(0)
    y2 = np.concatenate(ys) if ys else np.zeros(0)
    if len(h) < 20:
        return 0.5
    A = np.stack([np.ones_like(h), h], 1)
    keep = np.ones(len(h), bool)
    for _ in range(2):
        sol = np.linalg.lstsq(A[keep], y2[keep], rcond=None)[0]
        res = np.abs(y2 - A @ sol)
        mad = max(float(np.median(res[keep])), 1e-4)
        keep = res <= 3 * 1.4826 * mad
    return float(np.clip(sol[0], 0.3, 0.7))


EGO_SPEED_WIN = 10      # frames of the causal median of the box-based ego speed estimate


def ego_speed_boxes(agents, T):
    """(T,) the ego's speed from the boxes alone (tier A, ROAD++ has no odometry): the closing speed of the vehicles
    labelled Stop (standing: their closing speed is the ego's speed), the median per frame, then the causal median of
    the last EGO_SPEED_WIN frames; nan without a standing vehicle in that window."""
    cols = [np.where(r["lab"]["Stop"], r["dq"]["closing"], np.nan) for u, r in agents.items()
            if r["group"] == "veh" and "dq" in r and "Stop" in r["lab"] and not calib_excluded(u)]
    if not cols:
        return np.full(T, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(np.stack(cols), axis=0)
        out = np.array([np.nanmedian(m[max(0, t - EGO_SPEED_WIN + 1):t + 1]) for t in range(T)])
    return np.clip(out, 0.0, None)


def add_headway(vid, T, agents):
    """Depth quantities of every agent (p6; stored as r["dq"], read by the GEO states): the ground-plane depth Z from
    the box bottom (geo3d: Z = F_Y * CAM_H / (y2 - horizon), the horizon fitted per video) and the lateral offset X;
    in_lane = |X| < half a lane (+ a depth tolerance); the closing speed = the mean of -dZ/dt and Z * d ln h / dt
    (over RATE_K frames); ttc = Z / closing (closing > 0.5 m/s). With the ego's speed: the headway Z / speed and the
    object's own speed along the line of sight v_obj = speed - closing (~0: it stands). The ego's speed: odometry
    (background knowledge, SUMO: --pr_bk on) or, without it (ROAD++), estimated from the boxes (`ego_speed_boxes`)."""
    from src.exp_roadpp.geo3d import CAM_H, DEPTH_TOL, F_X, F_Y, LANE_W, MAX_Z
    sp = None
    # (2026-12-22) odom: the simulator's speed without the bk: atoms (SUMO counterpart of ROAD++'s Waymo odometry)
    if (_G.get("bk") or os.environ.get("PR_EGO_SPEED") == "odom") and _G.get("truth") \
            and os.environ.get("PR_EGO_SPEED", "auto") != "boxes":
        from src.exp_roadpp import concept_loop
        sp = world_q(vid, T)[:, concept_loop.QUANT.index("speed")]
    hz = calibrate_horizon(agents)
    dt = RATE_K / FPS
    for r in agents.values():
        if r["group"] == "tl":
            continue
        b = r["box"]
        d = b[:, 3] - hz
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.where((d > 1e-3), F_Y * CAM_H / d, np.nan)
            Z = np.where(Z <= MAX_Z, Z, np.nan)
            X = (0.5 - (b[:, 0] + b[:, 2]) / 2) * Z / F_X
            lane = np.where(np.isfinite(X), (np.abs(X) < LANE_W / 2 + DEPTH_TOL * Z).astype(float), np.nan)
            vd = np.full(T, np.nan)
            if T > RATE_K:
                vd[RATE_K:] = -(Z[RATE_K:] - Z[:-RATE_K]) / dt
            vs = Z * np.expm1(agent_quantities(b)["loom"] * dt) / dt     # Z ~ 1 / h: = Z(t - dt) - Z(t) per dt
            vc = np.where(np.isfinite(vd) & np.isfinite(vs), (vd + vs) / 2, np.where(np.isfinite(vd), vd, vs))
            ttc = np.where(vc > 0.5, Z / vc, np.inf)
            ttc[~np.isfinite(vc)] = np.nan
            lat_v = np.full(T, np.nan)                  # d|X| / dt: > 0 it leaves the ego's line
            if T > RATE_K:
                lat_v[RATE_K:] = (np.abs(X[RATE_K:]) - np.abs(X[:-RATE_K])) / dt
        r["dq"] = {"Z": Z, "in_lane": lane, "closing": vc, "ttc": ttc, "X": X, "lat_v": lat_v}
    if sp is None and os.environ.get("PR_EGO_SPEED", "auto") != "none":
        sp = ego_speed_boxes(agents, T)
    if W3D:
        sp = add_wod3d(vid, T, agents, sp)
    _G["ego_sp"] = sp                           # (--pr_temporal: the ego's speed changes)
    if sp is None:
        return
    for r in agents.values():
        if "dq" in r:
            with np.errstate(invalid="ignore", divide="ignore"):
                r["dq"]["hw"] = r["dq"]["Z"] / np.maximum(sp, 0.5)
                vm = r["dq"].get("v_obj_m")
                r["dq"]["v_obj"] = sp - r["dq"]["closing"] if vm is None else \
                    np.where(np.isfinite(vm), vm, sp - r["dq"]["closing"])


def add_wod3d(vid, T, agents, sp):
    """(2026-12-15, --pr_wod3d) The Waymo sensor quantities of this video (<W3D>/<vid>.npz of scripts/wod3d.py) over
    the box estimates where measured: Z = forward distance, X = lateral offset (left +), in_lane, closing, ttc, lat_v,
    v_obj = the agent's own speed, acc3 = its own acceleration; the ego's speed (returned) and its kinematics
    (_G["w3_ego"]: speed, acceleration, yaw rate; read by video_atoms). A video without the file keeps the estimates."""
    from src.exp_roadpp.geo3d import LANE_W
    _G["w3_ego"] = None
    f = Path(W3D) / f"{vid}.npz"
    if not f.exists():
        return sp
    z = np.load(f, allow_pickle=False)
    ego = z["ego"].astype(float)
    if len(ego) != T:
        return sp
    _G["w3_ego"] = ego
    sp_m = ego[:, 0]
    sp = sp_m if sp is None else np.where(np.isfinite(sp_m), sp_m, sp)
    ix = {str(u): i for i, u in enumerate(z["tube_uids"])}
    obj = z["obj"].astype(float)
    dt = RATE_K / FPS
    for u, r in agents.items():
        i = ix.get(str(u))
        if i is None or "dq" not in r:
            continue
        o = obj[i]
        x, y, close, own, acc = o[:, 0], o[:, 1], o[:, 4], o[:, 5], o[:, 6]
        m = np.isfinite(x)
        dq = r["dq"]
        with np.errstate(invalid="ignore", divide="ignore"):
            lane = ((np.abs(y) < LANE_W / 2) & (x > 0)).astype(float)
            ttc = np.where(close > 0.5, x / close, np.inf)
            lat_v = np.full(T, np.nan)
            if T > RATE_K:
                lat_v[RATE_K:] = (np.abs(y[RATE_K:]) - np.abs(y[:-RATE_K])) / dt
        for k_, v_ in (("Z", x), ("X", y), ("in_lane", lane), ("closing", close), ("ttc", ttc), ("lat_v", lat_v),
                       ("v_obj", own)):
            dq[k_] = np.where(m & np.isfinite(v_), v_, dq.get(k_, np.full(T, np.nan)))
        dq["acc3"] = acc
        dq["v_obj_m"] = own                  # measured: kept over the sp - closing estimate below
        if HEADING and o.shape[1] > 7:       # (2026-12-16) --pr_heading: orientation and yaw rate
            dq["rel_hd"], dq["yaw"] = agent_yaw(o[:, 7], ego[:, 2])
    return sp


def add_agent_concepts(T, agents):
    """The learned agent concepts (--pr_agent_concepts, agent_concepts spec) as labels "c:..." of every agent of their
    group: the classifier on the agent's box track (tier B), present frames only."""
    sp = _G.get("ac")
    if not sp:
        return
    from src.exp_roadpp import concept_lag
    if "ac_models" not in _G:
        import pickle
        with open(sp["models"], "rb") as fh:
            _G["ac_models"] = pickle.load(fh)["models"]
        from threadpoolctl import threadpool_limits
        _G["ac_limit"] = threadpool_limits(1)
    feats, _qs, _sc = concept_lag.video_features(agents, T)
    for g in {m["group"] for m in _G["ac_models"].values()}:
        us = [u for u, (gg, _F) in feats.items() if gg == g]
        if not us:
            continue
        F = np.concatenate([feats[u][1] for u in us])
        ok = ~np.isnan(F[:, 3])
        for label, m in _G["ac_models"].items():
            if m["group"] != g:
                continue
            pz = np.zeros(len(F), bool)
            if ok.any():
                pz[ok] = m["model"].predict_proba(F[ok])[:, 1] >= m["thr"]
            for i, u in enumerate(us):
                agents[u]["lab"][label] = pz[i * T:(i + 1) * T]


def add_state_labels(vid, T, agents):
    """(2026-12-17, --pr_states) the detected semantic states (state_detect.py) as agent labels "st_<label>": the
    detector's probability on the agent's box-track features, smoothed (hysteresis, short runs dropped); a train video
    of the detectors gets its out-of-fold model. The head's own label is excluded (PR_STATES_EXCL)."""
    path = os.environ.get("PR_STATES", "")
    if not path:
        return
    from src.exp_roadpp import concept_lag
    from src.exp_roadpp.state_detect import smooth, proba
    if "st_models" not in _G:
        import pickle
        sp = json.loads(Path(path).read_text())
        with open(sp["models"], "rb") as fh:
            d_ = pickle.load(fh)
        excl = set(x for x in os.environ.get("PR_STATES_EXCL", "").split(",") if x)
        _G["st_models"] = {k: m for k, m in d_["models"].items() if m["name"] not in excl}
        _G["st_fold"] = d_["fold_of"]
        _G["st_feat"] = sp.get("features", "s1")
        _G["st_M"] = d_
        _G["st_excl"] = excl
        from threadpoolctl import threadpool_limits
        _G["st_limit"] = threadpool_limits(1)
    feats, _qs, _sc = concept_lag.video_features(agents, T)
    k_ = _G["st_fold"].get(vid)
    if _G.get("st_feat") != "s1":       # s2: + 3D, ego, neighbours, context (after add_headway); spiral rounds
        from src.exp_roadpp.state_detect import predict_states
        res = predict_states(T, agents, _G.get("w3_ego"), feats, _G["st_M"], k_, set(_G.get("st_excl") or ()))
        for u, d_ in res.items():
            agents[u]["lab"].update(d_)
        return
    for g in {m["group"] for m in _G["st_models"].values()}:
        us = [u for u, (gg, _F) in feats.items() if gg == g]
        if not us:
            continue
        F = np.concatenate([feats[u][1] for u in us])          # one prediction per model and group (batched)
        for m in _G["st_models"].values():
            if m["group"] != g:
                continue
            P = proba(m["full"] if k_ is None else m["folds"][k_], F)
            for i, u in enumerate(us):
                agents[u]["lab"][m["name"]] = smooth(P[i * T:(i + 1) * T], m["on"], m["off"], m["min_len"])


def inv_cols(X, names_pos, preds):
    """(T, len(preds)) bool invented predicates (concept_loop: each an OR of rules, a rule a conjunction of atom names;
    "!a" = not a; a rule may use an earlier predicate) from the positive atoms X (T, len(names_pos))."""
    ix = {n: i for i, n in enumerate(names_pos)}
    cols, out = {}, []

    def col(a):
        neg = a.startswith("!")
        b = a[1:] if neg else a
        v = cols[b] if b in cols else X[:, ix[b]]
        return ~v if neg else v
    for pd in preds:
        f = np.zeros(len(X), bool)
        for r in pd["rules"]:
            m = np.ones(len(X), bool)
            for a in r:
                m &= col(a)
            f |= m
        cols[pd["name"]] = f
        out.append(f)
    return np.stack(out, axis=1) if out else np.zeros((len(X), 0), bool)


def _cache_put(path, obj):
    """Writes a cache file atomically (2026-12-08: parallel runs on one dataset read half-written .npy files): a
    temporary file next to it, then os.replace; errors (a read-only cache) are ignored."""
    import pickle
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            if path.suffix == ".npy":
                np.save(fh, obj)
            else:
                pickle.dump(obj, fh)
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def _group_stems(idx, names, atom_parts):
    """(stem, [atom indices]) for the given atoms (the name without its cut and window)."""
    g = {}
    for j in idx:
        g.setdefault(atom_parts(names[j].lstrip("!"))[0], []).append(int(j))
    return list(g.items())


def random_ban(names, true_ban, desc, seed, scope="stem", live=None):
    """(2026-12-15, R1 control --pr_int_random_ban) A random ban of about the size of the true one: units (whole stems
    for scope stem; an atom with its negation for scope atom) of the agent groups the true ban touches, drawn from the
    stems that are not banned and do not describe the distractor (no atom of the stem changes when its boxes are
    deleted: desc == 0); added in a seeded random order until the banned atoms reach the true count. Returns
    (ban (K,) bool, info {seed, scope, stems, banned_atoms, true_stems, true_banned_atoms, candidate_stems, short}).
    (2026-12-15) live (K,) bool (atoms a model can use, e.g. >= 5 positive train frames): only units with a live atom
    are candidates and the sizes count live atoms (a never-holding stem has desc == 0 too; a ban of dead atoms is no
    smaller language); info adds banned_live_atoms / true_live_atoms."""
    base = [n.lstrip("!") for n in names]
    grp = [b.split(".", 1)[0] for b in base]
    agent = np.array([g in GROUPS or b.startswith("tl.") for g, b in zip(grp, base)], bool)
    stem = [atom_parts(b)[0] for b in base]
    true_ban = np.asarray(true_ban, bool)
    tix = np.nonzero(true_ban)[0]
    t_stems = sorted({stem[j] for j in tix})
    t_groups = {grp[j] for j in tix}
    excl = set(t_stems) | {stem[j] for j in np.nonzero(np.asarray(desc) > 0)[0]}
    unit = stem if scope == "stem" else base
    lv = np.ones(len(names), bool) if live is None else np.asarray(live, bool)
    members = {}
    for j in range(len(names)):
        if agent[j] and not true_ban[j] and grp[j] in t_groups and stem[j] not in excl:
            members.setdefault(unit[j], []).append(j)
    members = {u: js for u, js in members.items() if lv[js].any()}
    cands = sorted(members)
    n_true = int((true_ban & lv).sum())
    ban = np.zeros(len(names), bool)
    n_ban = 0
    for i in np.random.default_rng(seed).permutation(len(cands)):
        if n_ban >= n_true:
            break
        ban[members[cands[i]]] = True
        n_ban += int(lv[members[cands[i]]].sum())
    return ban, {"seed": int(seed), "scope": scope, "stems": sorted({stem[j] for j in np.nonzero(ban)[0]}),
                 "banned_atoms": int(ban.sum()), "true_stems": t_stems, "true_banned_atoms": int(true_ban.sum()),
                 "banned_live_atoms": int((ban & lv).sum()), "true_live_atoms": n_true,
                 "candidate_stems": len({stem[members[c][0]] for c in cands}), "short": bool(n_ban < n_true)}


def args_json(args):
    """(2026-12-15) Every argparse value as a JSON-safe value (str() for the rest: paths, ...), for prim_rules.json."""
    def safe(v):
        if isinstance(v, np.generic):
            v = v.item()
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float):
            return v if math.isfinite(v) else str(v)
        if isinstance(v, (list, tuple)):
            return [safe(x) for x in v]
        if isinstance(v, dict):
            return {str(k): safe(x) for k, x in v.items()}
        return str(v)
    return {k: safe(v) for k, v in sorted(vars(args).items())}


def _atomic_write(path, text):
    """(2026-12-13) Write via a temporary file + os.replace: parallel runs (frozen / noint / gban / fban) share the
    deletion folders (int_drop_*, cs_drop_*); a reader saw a half-written file (JSONDecodeError)."""
    path = Path(path)
    import uuid             # (not the pid: every container's process is pid 1 - two runs used the same tmp name)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _cache_get(path):
    """A cache file's content, or None if it is missing or unreadable (half written by an older run: recompute)."""
    import pickle
    path = Path(path)
    if not path.exists():
        return None
    try:
        if path.suffix == ".npy":
            return np.load(path)
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        return None


def world_q(vid, T):
    """(T, len(concept_loop.QUANT)) SUMO world quantities of the ego (cached per video; nan without a world file)."""
    from src.exp_roadpp import concept_loop
    tr = _G["truth"]
    cpath = Path(tr["cache_dir"]) / f"{vid}.npy"
    Q = _cache_get(cpath)
    if Q is None:
        wpath = Path(tr["world_dir"]) / f"{vid}.json.gz"
        if not wpath.exists():
            return np.full((T, len(concept_loop.QUANT)), np.nan, dtype=np.float32)
        import gzip
        with gzip.open(wpath, "rt") as fh:
            Q = concept_loop.world_quantities(json.load(fh), concept_loop.map_spec(tr["dataset"], vid),
                                              concept_loop.ego_route(tr["dataset"], vid))
        _cache_put(cpath, Q)
    out = np.full((T, Q.shape[1]), np.nan, dtype=np.float32)
    out[:min(T, len(Q))] = Q[:T]
    return out


def truth_cols(vid, T):
    """(T, len(cands)) bool SUMO-truth concepts "wq:<quantity><op><cut>" (--pr_truth: an upper-bound analysis only,
    tier C; never a predicate of the learned language)."""
    tr = _G.get("truth")
    if not tr or not tr["cands"]:
        return np.zeros((T, 0), bool)
    Q = world_q(vid, T)
    with np.errstate(invalid="ignore"):
        return np.stack([(Q[:, j] < c) if op == "<" else (Q[:, j] > c) for _n, j, op, c in tr["cands"]], axis=1)


BK_NOISE = float(os.environ.get("PR_BK_NOISE", 0) or 0)   # --pr_bk_noise (the workers read the environment)


def tl_missed(vid):
    """--pr_tl_noise (2026-12-11, V2): the ego's red light is missed by perception for the whole video with prob. eps
    (env PR_TL_NOISE; drawn per source video, do-pair arms as their source): the signal head's Red / Amber labels read
    Green (_video_rows) and bk: red -> green (bk_cols). Deterministic per video, the same for every model and split."""
    eps = float(os.environ.get("PR_TL_NOISE", 0) or 0)
    if eps <= 0:
        return False
    src_ = re.sub(r"__ped[01]$", "", vid)
    return np.random.default_rng(zlib.crc32(f"tlnoise:{src_}".encode())).random() < eps
BK_STATE = ["bk:must_yield", "bk:has_priority", "bk:ped_priority", "bk:turn_next", "bk:turn_left", "bk:turn_right",
            "bk:in_junction"]
# the continuous navigation / odometry quantities (concept_loop.QUANT names -> atom stems); their cut points are the
# quantiles of the train distribution (bk_cuts: no head, no hand-picked ladder; 2026-12-06)
BK_QUANT = [("to_junction", "dist_junction"), ("t_junction", "t_junction"), ("t_since_stopline", "t_since_stopline"),
            ("d_since_stopline", "d_in_junction"), ("t_exit", "t_exit"), ("a_req_stop", "a_req_stop"),
            ("a_req_turn", "a_req_turn")]
BK_LEVELS = (0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4, 0.6, 0.75, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99)
# quantile levels of the cut points: dense in both tails (near the stop line / large decelerations are rare frames)
BK_EVENTS = ("[0-5)", "[5-10)", "[0-20)")      # "became true a..b frames ago" of every ladder atom (onset timing)


def bk_cuts(Qs, quant_names, levels=BK_LEVELS):
    """{quantity: [cuts]} at the quantile levels of the finite values of each BK_QUANT quantity (train frames)."""
    out = {}
    for q, _stem in BK_QUANT:
        x = Qs[:, quant_names.index(q)]
        x = x[np.isfinite(x)]
        if len(np.unique(x)) < 2:
            out[q] = []
            continue
        out[q] = sorted({float(f"{v:.2g}") for v in np.quantile(x, levels)})
    return out


def bk_names(cuts):
    """The bk: atom names: the states, every quantity's cuts as < and >=, and the < atoms' onset events."""
    lad = [f"bk:{stem}<{c:g}" for q, stem in BK_QUANT for c in cuts.get(q, [])]
    return BK_STATE + lad + [n.replace("<", ">=") for n in lad] + [f"{n}@{w}" for n in lad for w in BK_EVENTS]


def bk_cols(vid, T):
    """(T, len(BK)) bool background knowledge (--pr_bk; traffic law, defined by hand like the primitives, no head in
    it): must yield = all-way stop, or a priority junction from its side road, or red / amber; has priority = a
    priority junction from its main road, or green; pedestrian priority = a pedestrian on a crossing within 30 m;
    the route (navigation, 2026-12-06): the ego turns at the coming junction (> 30 deg), left (> 45), right (< -45),
    before and in the junction; the ego in the junction; the distance to the stop line on the route (navigation) on
    the ladder BK_DIST and the time to it at the current speed (odometry) on BK_TIME; inside the junction the time
    (BK_SINCE) and distance (BK_IN_D) since crossing the stop line and the time to the junction's exit (BK_EXIT_T). Grounded here by SUMO's map, route and world truth (tier C: the knowledge's inputs,
    assumed observed)."""
    if not _G.get("bk"):
        return np.zeros((T, 0), bool)
    from src.exp_roadpp import concept_loop
    Q = world_q(vid, T)
    q = lambda n: Q[:, concept_loop.QUANT.index(n)]
    with np.errstate(invalid="ignore"):
        allway, prio, main = q("jc_allway") > 0.5, q("jc_priority") > 0.5, q("ego_main_road") > 0.5
        side = q("ego_main_road") < 0.5
        red, green = q("tl_red") > 0.5, q("tl_green") > 0.5
        if tl_missed(vid):                          # --pr_tl_noise: the red light perceived as green
            red, green = np.zeros_like(red), green | red
        stop_c = allway | (prio & side)             # the junction control says: stop (no light)
        go_c = prio & main
        eps = BK_NOISE
        if eps > 0:     # --pr_bk_noise (2026-12-09): the perceived junction control, wrong for a whole video with
            src_ = re.sub(r"__ped[01]$", "", vid)       # do(distractor) arms: the source's draw (the same scene,
            r_ = np.random.default_rng(zlib.crc32(f"bknoise:{src_}".encode())).random()     # the same detector error)
            if r_ < eps:                                    # prob. eps (the same video always the same way)
                if stop_c.any():                    # a missed stop sign: the stop junction perceived as main road
                    stop_c, go_c = np.zeros_like(stop_c), go_c | stop_c
                elif go_c.any():                    # a false stop sign: the main road perceived as a stop junction
                    stop_c, go_c = stop_c | go_c, np.zeros_like(go_c)
        must = stop_c | red
        has = go_c | green
        ped = q("pcross_d") < 30
        tn = q("ego_turn_next") > 0.5
        tl_, tr_ = q("ego_turn_deg") > 45, q("ego_turn_deg") < -45
        inj = q("in_junction") > 0.5
        cuts = _G["truth"]["bk_cuts"]
        vals, lad = [], []
        for qn, _stem in BK_QUANT:
            for c in cuts.get(qn, []):
                vals.append(q(qn))
                lad.append(q(qn) < c)
        ge = [np.isfinite(v) & ~l for v, l in zip(vals, lad)]          # defined and not below the cut
    L = np.stack(lad, axis=1) if lad else np.zeros((T, 0), bool)
    ev = in_ranges(run_ages(L)) if lad else np.zeros((T, 0, len(RANGES)), bool)                                        # (T, ladder, RANGES)
    ridx = [RANGE_NAMES.index(w) for w in BK_EVENTS]
    evs = [ev[:, i, r] for i in range(L.shape[1]) for r in ridx]
    return np.stack([must, has, ped, tn, tl_, tr_, inj] + lad + ge + evs, axis=1)


def truth_quantities(path):
    """Worker: the world quantities of one video's frames (the cut pass of --pr_truth)."""
    vid = Path(path).name[:-len("_gt.json")]
    T = int(json.loads(Path(path).read_text())["data"].get("numf") or 0) or 1
    return world_q(vid, T)[::5]


# ---------------------------------------------------------------- other agents' heads (agent mode, 2026-12-06)
# --pr_head "<class or group>:<label>" (e.g. Car:Brake, veh:Stop, Ped:Wait2X): one row per (agent of the class, frame);
# its atoms = the scene atoms of the frame (as for the ego heads) + the agent's own states "self:" (GEO of its box, its
# labels, their events) + its background knowledge "abk:" (--pr_abk; the ego's bk transferred to the agent: right of
# way of its arm, distance / time to its stop line, time since it, required deceleration, headway / TTC to its lead
# vehicle, conflicts near it; grounded by SUMO truth, tier C: map localisation of the agent assumed). Onsets: the label
# starts (runs MIN_OFF apart) after the agent has been visible for AGENT_SEEN frames; events per agent track, false
# alarms per agent-minute of visible time (frames without the agent count as active: no risk, alarms ignored).
AGENT_SEEN = 10                  # frames the agent is visible before an onset (else not predictable: no onset)
MIN_TRACK = 20                   # visible frames of a target agent at least
ABK_STATE = ["abk:must_yield", "abk:has_priority", "abk:ped_priority", "abk:in_junction", "abk:lead_brakes"]
ABK_QUANT = ["to_junction", "t_junction", "t_since_stopline", "d_since_stopline", "t_exit", "a_req_stop", "t_lead",
             "lead_ttc", "d_veh_junction", "d_ped_cross", "d_ego", "t_ego"]
LEAD_BRAKE_ACC = -1.0            # m/s^2: the lead vehicle decelerates (its brake light)


def agent_head(head):
    """"Car:Brake" -> ("Car", "Brake"): a class or a group and a label of the agent; None for an ego head (AV-...)."""
    if not head or ":" not in head:
        return None
    sel, lab = head.split(":", 1)
    if sel not in GROUP_OF and sel not in GROUPS:
        raise ValueError(f"--pr_head {head}: {sel} is no agent class / group ({sorted(GROUP_OF)}, {sorted(GROUPS)})")
    return sel, lab


def head_group(ah):
    return ah[0] if ah[0] in GROUPS else GROUP_OF[ah[0]]


def is_target(r, ah):
    return r.get("cls") == ah[0] or r["group"] == ah[0]


def self_names(vocab, ah):
    """The target agent's own atoms (the order of `unit_atoms`): its states, their events; the negated labels."""
    voc = vocab.get(head_group(ah), [])
    st = group_states(voc)
    names = [f"self:{n}" for n in st] + [f"self:{n}@{rn}" for n in st for rn in RANGE_NAMES]
    names += [f"self:{n}" for n in temporal_names(voc)]
    return names, [f"self:{n}" for n in st[len(GEO):]]


def agent_onsets(lab, present, need=AGENT_SEEN):
    """Onset frames of one agent's label: runs more than MIN_OFF apart, the agent visible in the `need` frames before."""
    out, last = [], None
    for f in np.nonzero(lab)[0]:
        if (last is None or f - last > MIN_OFF) and f >= need and present[f - need:f].all():
            out.append(int(f))
        last = f
    return out


def agent_world(world, spec):
    """{SUMO id: (T, len(ABK_STATE) + len(ABK_QUANT)) float32} of every agent but the ego (nan: n/a): the ego's bk
    quantities (`bk_cols`, concept_loop.world_quantities) computed for the agent. Right of way of its arm: all-way
    stop, or the side road of a priority junction -> must yield; the main road -> priority; the ego's signal holds for
    agents on the ego's arm only (the other signals are not recorded)."""
    T, ns = len(world), len(ABK_STATE)
    qi = {q: ns + i for i, q in enumerate(ABK_QUANT)}
    ctrl = (spec or {}).get("control")
    main = set((spec or {}).get("main") or [])
    out, arm, cross, prev_in = {}, {}, {}, {}
    ego_arm = None
    for t, fr in enumerate(world):
        e = fr["veh"].get("ego")
        if e is not None and e.get("road", "").endswith("2C"):
            ego_arm = e["road"][:-2]
        st = ((fr.get("tl") or {}).get("state") or "")[:1]
        red, green = st in ("r", "R", "y", "Y"), st in ("g", "G")
        cpeds = [(p["x"], p["y"]) for p in fr["ped"].values() if p.get("road", "").startswith(":") and "_c" in p["road"]]
        vin = [(k, v["x"], v["y"]) for k, v in fr["veh"].items() if v.get("road", "").startswith(":C")]
        lanes = defaultdict(list)
        for k, v in fr["veh"].items():
            if v.get("lane") is not None:
                lanes[v["lane"]].append((v["lane_pos"], k, v))
        esp = e["speed"] if e is not None else float("nan")
        for kind in ("veh", "ped"):
            for aid, a in fr[kind].items():
                if aid == "ego":
                    continue
                row = out.get(aid)
                if row is None:
                    row = out[aid] = np.full((T, ns + len(ABK_QUANT)), np.nan, dtype=np.float32)
                x = row[t]
                sp = a["speed"]
                road = a.get("road", "")
                in_j = road.startswith(":C")
                x[3] = float(in_j)
                if e is not None:
                    d_e = math.hypot(a["x"] - e["x"], a["y"] - e["y"])
                    x[qi["d_ego"]], x[qi["t_ego"]] = d_e, d_e / max(esp, 0.5)
                near_p = [math.hypot(px - a["x"], py - a["y"]) for px, py in cpeds]
                if near_p:
                    x[qi["d_ped_cross"]] = min(near_p)
                x[2] = float(bool(near_p) and min(near_p) < 30)
                near_v = [math.hypot(vx - a["x"], vy - a["y"]) for k, vx, vy in vin if k != aid]
                if near_v:
                    x[qi["d_veh_junction"]] = min(near_v)
                if kind != "veh":
                    continue
                if road.endswith("2C"):
                    arm[aid] = road[:-2]
                    d_ = max(a["lane_len"] - a["lane_pos"], 0.0)
                    x[qi["to_junction"]], x[qi["t_junction"]] = d_, d_ / max(sp, 0.5)
                    x[qi["a_req_stop"]] = sp * sp / (2 * max(d_, 0.5))
                if in_j and not prev_in.get(aid):
                    cross[aid] = (t, 0.0)
                if in_j and aid in cross:
                    t0, d0 = cross[aid]
                    cross[aid] = (t0, d0 + sp / FPS)
                    x[qi["t_since_stopline"]], x[qi["d_since_stopline"]] = (t - t0) / FPS, d0 + sp / FPS
                    if a.get("lane_len") is not None:
                        x[qi["t_exit"]] = max(a["lane_len"] - a["lane_pos"], 0.0) / max(sp, 0.5)
                prev_in[aid] = in_j
                my = hp = 0.0
                if (road.endswith("2C") or in_j) and aid in arm:
                    same = arm[aid] == ego_arm
                    my = float(ctrl == "allway_stop" or (ctrl == "priority" and arm[aid] not in main)
                               or (ctrl == "traffic_light" and same and red))
                    hp = float((ctrl == "priority" and arm[aid] in main) or (ctrl == "traffic_light" and same and green))
                x[0], x[1] = my, hp
                ahead = [(lp, k, o) for lp, k, o in lanes.get(a.get("lane"), []) if k != aid and 0 < lp - a["lane_pos"] <= 100]
                x[4] = 0.0
                if ahead:
                    lp, _k, o = min(ahead, key=lambda z: z[0])
                    gap = lp - a["lane_pos"]
                    cl = sp - o["speed"]
                    x[qi["t_lead"]] = gap / max(sp, 0.5)
                    x[qi["lead_ttc"]] = min(gap / cl, 30.0) if cl > 0.1 else 30.0
                    x[4] = float(o.get("acc", 0.0) < LEAD_BRAKE_ACC)
    return out


def agent_bk(vid, T):
    """{SUMO id: (T, ...)} of `agent_world` of one video (cached; {} without a world file)."""
    import pickle
    from src.exp_roadpp import concept_loop
    tr = _G["truth"]
    cpath = Path(tr["cache_dir"]) / f"{vid}.abk.pkl"
    Q = _cache_get(cpath)
    if Q is None:
        wpath = Path(tr["world_dir"]) / f"{vid}.json.gz"
        if not wpath.exists():
            return {}
        import gzip
        with gzip.open(wpath, "rt") as fh:
            Q = agent_world(json.load(fh), concept_loop.map_spec(tr["dataset"], vid))
        _cache_put(cpath, Q)
    out = {}
    for k, v in Q.items():
        o = np.full((T, v.shape[1]), np.nan, dtype=np.float32)
        o[:min(T, len(v))] = v[:T]
        out[k] = o
    return out


INT_STATE = ["int:left", "int:right", "int:straight"]     # (2026-12-22, --pr_intent) the target's route turn


def agent_intent(world, spec):
    """(2026-12-22, --pr_intent; SUMO truth, tier C, an ORACLE: the route the agent will take) {SUMO id: (T, 3)
    float32}: the signed turn (+ left, `concept_loop.turn_angle`) of each vehicle's route through the junction C, from
    its entry arm <a>2C and exit arm C2<b> over the whole clip, as states left (> 30 deg) / right (< -30) / straight
    while it is before or in the junction; all 0 after it, and when the exit lies beyond the clip (unknown)."""
    from src.exp_roadpp import concept_loop
    T = len(world)
    roads = defaultdict(list)
    for t, fr in enumerate(world):
        for aid, a in fr["veh"].items():
            if aid != "ego":
                roads[aid].append((t, a.get("road", "")))
    out = {}
    for aid, rs in roads.items():
        o = np.zeros((T, len(INT_STATE)), dtype=np.float32)
        ent = next((r for _t, r in rs if r.endswith("2C")), None)
        ext = next((r for _t, r in rs if r.startswith("C2")), None)
        turn = concept_loop.turn_angle(spec, [ent, ext]) if ent and ext else float("nan")
        if turn == turn:
            k = 0 if turn > 30.0 else 1 if turn < -30.0 else 2
            for t, r in rs:
                if r.endswith("2C") or r.startswith(":C"):
                    o[t, k] = 1.0
        out[aid] = o
    return out


def agent_int(vid, T):
    """{SUMO id: (T, 3)} of `agent_intent` of one video (cached; {} without a world file)."""
    import pickle
    from src.exp_roadpp import concept_loop
    tr = _G["truth"]
    cpath = Path(tr["cache_dir"]) / f"{vid}.int.pkl"
    Q = _cache_get(cpath)
    if Q is None:
        wpath = Path(tr["world_dir"]) / f"{vid}.json.gz"
        if not wpath.exists():
            return {}
        import gzip
        with gzip.open(wpath, "rt") as fh:
            Q = agent_intent(json.load(fh), concept_loop.map_spec(tr["dataset"], vid))
        _cache_put(cpath, Q)
    out = {}
    for k, v in Q.items():
        o = np.zeros((T, v.shape[1]), dtype=bool)
        o[:min(T, len(v))] = v[:T] > 0.5
        out[k] = o
    return out


def abk_names(cuts):
    lad = [f"abk:{q}<{c:g}" for q in ABK_QUANT for c in cuts.get(q, [])]
    return ABK_STATE + lad + [n.replace("<", ">=") for n in lad] + [f"{n}@{w}" for n in lad for w in BK_EVENTS]


def abk_cuts(Qs, levels=BK_LEVELS):
    """{quantity: cuts} at the quantile levels of the target agents' train frames (as `bk_cuts`)."""
    out = {}
    for j, q in enumerate(ABK_QUANT):
        x = Qs[:, len(ABK_STATE) + j]
        x = x[np.isfinite(x)]
        out[q] = sorted({float(f"{v:.2g}") for v in np.quantile(x, levels)}) if len(np.unique(x)) >= 2 else []
    return out


def abk_cols(Q, T):
    """(T, len(abk_names)) bool of one agent's `agent_world` rows Q (None: the agent has no world record)."""
    cuts = _G["truth"]["abk_cuts"]
    if Q is None:
        Q = np.full((T, len(ABK_STATE) + len(ABK_QUANT)), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        stt = [Q[:, i] > 0.5 for i in range(len(ABK_STATE))]
        lad, ge = [], []
        for j, q in enumerate(ABK_QUANT):
            v = Q[:, len(ABK_STATE) + j]
            for c in cuts.get(q, []):
                lad.append(v < c)
                ge.append(np.isfinite(v) & (v >= c))
    L = np.stack(lad, axis=1) if lad else np.zeros((T, 0), bool)
    ridx = [RANGE_NAMES.index(w) for w in BK_EVENTS]
    ev = in_ranges(run_ages(L)) if lad else np.zeros((T, 0, len(RANGES)), bool)
    evs = [ev[:, i, r] for i in range(L.shape[1]) for r in ridx]
    return np.stack(stt + lad + ge + evs, axis=1)


def abk_quantities(path):
    """Worker: the target agents' `agent_world` rows of one video (visible frames, every 5th; the cut pass)."""
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, _ego = parse_video(data, _G["labels"])
    Q = agent_bk(vid, T)
    parts = []
    for uid, r in agents.items():
        q = Q.get(uid[len(vid) + 1:])
        if q is None or not is_target(r, _G["ahead"]):
            continue
        parts.append(q[~np.isnan(r["box"][:, 3])][::5])
    return np.concatenate(parts) if parts else np.zeros((0, len(ABK_STATE) + len(ABK_QUANT)), np.float32)


def spec_fire(rule, X, ix):
    """(T,) bool: one exported rule (cascade spec: literals by atom name) on the atoms X (T, K with negations)."""
    def col(l):
        kind, ns = l
        idx = [ix[n] for n in ns]
        return X[:, idx[0]] if kind == "x" else X[:, idx].any(axis=1)
    cm = col(rule["core"])
    if not rule["ev"]:
        return cm
    E = np.stack([col(l) for l in rule["ev"]], axis=1)
    sc = E.sum(axis=1) if rule["form"] == "A" else E.astype(float) @ np.asarray(rule["w"])
    return cm & (sc >= rule["theta"])


def add_cascade(vid, T, agents, ego):
    """Multi-step reasoning (--pr_cascade, 2026-12-06): the agent rules of an agent-head run (rule set R of e.g.
    veh:Brake, its cascade_spec.json) predict per agent and frame that it will start the label soon; the alarms become
    the agent label "p:<label>" (e.g. p:Brake), so the ego's language gets veh.lead:p:Brake, veh.any:p:Brake@[0-5), ...
    The agent atoms are rebuilt with the agent run's configuration (vocabulary, ego labels, bk / abk cuts); cached
    per video."""
    cs = (_G.get("truth") or {}).get("cascade")
    if not cs:
        return
    lab = "p:" + cs["head"].split(":", 1)[1]
    cpath = Path(cs["cache_dir"]) / f"{vid}.pkl"
    import pickle
    got = None
    if cpath.exists():
        try:
            with open(cpath, "rb") as fh:
                got = pickle.load(fh)
        except (OSError, EOFError, pickle.UnpicklingError):
            got = None
    if got is None:
        keys = ("vocab", "ego_labels", "names", "inv", "names_prim", "extra", "truth", "bk", "ahead", "head")
        saved = {k: _G.get(k) for k in keys}
        geo_prev = {k: globals()[k] for k in GEO_Q}
        set_geo_cuts(cs.get("geo_cuts") or FIXED_GEO)          # the agent run's atoms
        try:
            tr = dict(_G["truth"])
            tr.update(cands=[], bk_cuts=cs["bk_cuts"], abk_cuts=cs["abk_cuts"])
            _G.update(vocab=cs["vocab"], ego_labels=cs["ego_labels"], names=cs["names"], inv=None, names_prim=None,
                      extra=None, truth=tr, bk=cs["bk"], ahead=agent_head(cs["head"]), head=cs["head"])
            names = cs["names"]
            ix = {n: i for i, n in enumerate(names)}
            neg_src = np.array([ix[n[1:]] for n in names if n.startswith("!")], dtype=np.int64)
            ah = _G["ahead"]
            X = base_atoms(T, agents, ego, vid)
            Qa = _abk_of(vid, T)
            got = {}
            n_pos = sum(not n.startswith("!") for n in names)
            for uid, r in agents.items():
                if not is_target(r, ah):
                    continue
                present = ~np.isnan(r["box"][:, 3])
                if not present.any():
                    continue
                Xu = unit_atoms(vid, T, agents, X, {"uid": uid}, Qa, ego)
                if Xu.shape[1] != n_pos:               # a spec of other atoms (an older primitive set): no p: label
                    if not _G.get("cascade_warned"):
                        print(f"[Prim] cascade spec atoms {n_pos} != recomputed {Xu.shape[1]}: an older spec, "
                              f"no p: label (rerun the agent rules)", flush=True)
                        _G["cascade_warned"] = True
                    got = {}
                    break
                Xu = np.concatenate([Xu, ~Xu[:, neg_src]], axis=1)
                f = np.zeros(T, bool)
                for rule in cs["rules"]:
                    f |= spec_fire(rule, Xu, ix)
                got[uid] = f & present
        finally:
            _G.update(saved)
            set_geo_cuts(geo_prev)
        _cache_put(cpath, got)
    for uid, f in got.items():
        if uid in agents:
            agents[uid]["lab"][lab] = f[:T] if len(f) >= T else np.r_[f, np.zeros(T - len(f), bool)]


def unit_atoms(vid, T, agents, X, u, Qa=None, ego=None):
    """The atoms of one unit's frames: the scene atoms X; in agent mode then the target agent's own states and their
    events, and its abk: atoms (--pr_abk). --pr_scene_others (default): the scene atoms recomputed without the target
    (needs ego)."""
    if u["uid"] is None:
        return X
    r = agents[u["uid"]]
    if SCENE_OTHERS and ego is not None:
        X = base_atoms(T, {k: v for k, v in agents.items() if k != u["uid"]}, ego, vid)
    voc = _G["vocab"].get(r["group"], [])
    q_ = agent_quantities(r["box"])
    s = agent_state(r, q_, voc, families(voc), T)
    cols = [X, s, in_ranges(run_ages(s)).reshape(T, -1)]
    if TEMPORAL or ORDER or ST_ORDER:
        cols.append(temporal_states(s, {**q_, **r.get("dq", {})}, voc))
    if (_G.get("truth") or {}).get("abk_cuts") is not None:
        cols.append(abk_cols((Qa or {}).get(u["uid"][len(vid) + 1:]), T))
    if (_G.get("truth") or {}).get("intent"):       # (2026-12-22, --pr_intent) the route oracle
        qi_ = agent_int(vid, T).get(u["uid"][len(vid) + 1:])
        cols.append(qi_ if qi_ is not None else np.zeros((T, len(INT_STATE)), bool))
    return np.concatenate(cols, axis=1)


def base_atoms(T, agents, ego, vid=None):
    """The positive atoms of one video: the primitives, the invented predicates (--pr_inv), the extra atoms, the
    truth concepts (--pr_truth, analysis)."""
    X = video_atoms(T, agents, ego, _G["vocab"], _G["ego_labels"])
    inv = _G.get("inv")
    if inv:
        X = np.concatenate([X, inv_cols(X, _G["names_prim"], inv)], axis=1)
    return np.concatenate([X, extra_cols(T, agents), truth_cols(vid, T), bk_cols(vid, T), bind_cols(T, agents)], axis=1)


def extra_cols(T, agents):
    """(T, len(spec atoms)) bool atoms of `concept_lag` (--pr_extra spec: windowed scene / concept quantities)."""
    sp = _G.get("extra")
    if not sp:
        return np.zeros((T, 0), bool)
    from src.exp_roadpp import concept_lag
    if "cl_models" not in _G:
        import pickle
        _G["cl_limit"] = concept_lag.single_thread()
        with open(sp["concepts"], "rb") as fh:
            _G["cl_models"] = pickle.load(fh)
    m = _G["cl_models"]
    return concept_lag.extra_atoms(concept_lag.scene_scalars(T, agents, m["models"], m["thr"]), sp["atoms"])


def label_names(labels, kind):
    """id -> name of one label kind ("agent", "action", "loc", "av_action"), None for a label outside the training set:
    ROAD++ ids index all_<kind>_labels and only the names in <kind>_labels are used (the ROAD loader's filter); SUMO's
    label.json has only <kind>_labels."""
    keep = labels[f"{kind}_labels"]
    full = labels.get(f"all_{kind}_labels")
    if not full:
        return list(keep)
    ks = set(keep)
    return [n if n in ks else None for n in full]


def parse_video(data, labels):
    """(T, {uid: {"group", "box" (T, 4), "lab": {label: (T,) bool}}}, ego labels per frame [set])."""
    T = int(data.get("numf") or max(int(f) for f in data["frames"]))
    agents, ego = {}, [set() for _ in range(T)]
    AG, AC, LO, AV = (label_names(labels, k) for k in ("agent", "action", "loc", "av_action"))
    for f, fr in data["frames"].items():
        k = int(f) - 1
        if not 0 <= k < T:
            continue
        for i in fr.get("av_action_ids") or []:
            if i < len(AV) and AV[i] is not None:
                ego[k].add(AV[i])
        for a in (fr.get("annos") or {}).values():         # ROAD++: frames without annotation have none
            ids = a.get("agent_ids") or []
            cls_ = AG[ids[0]] if ids and ids[0] < len(AG) else None
            g = GROUP_OF.get(cls_)
            if g is None or "tube_uid" not in a:
                continue
            rec = agents.get(a["tube_uid"])
            if rec is None:
                rec = agents[a["tube_uid"]] = {"group": g, "cls": cls_, "box": np.full((T, 4), np.nan), "lab": {}}
            rec["box"][k] = a["box"]
            for n in [AC[i] for i in a.get("action_ids") or [] if i < len(AC)] + \
                     [LO[i] for i in a.get("loc_ids") or [] if i < len(LO)]:
                if n is None:
                    continue
                if n not in rec["lab"]:
                    rec["lab"][n] = np.zeros(T, dtype=bool)
                rec["lab"][n][k] = True
    if MIN_BOX_H > 0:
        for u in list(agents):
            r = agents[u]
            if r["group"] == "tl":
                continue
            with np.errstate(invalid="ignore"):
                small = (r["box"][:, 3] - r["box"][:, 1]) < MIN_BOX_H
            if small.any():
                r["box"][small] = np.nan
                for k_ in r["lab"]:
                    r["lab"][k_] = r["lab"][k_] & ~small
            if np.isnan(r["box"][:, 3]).all():
                del agents[u]
    return T, agents, ego


def geo_sample(path):
    """Worker: the metric quantities of every agent of one video (visible frames, every 5th) for `geo_cuts`."""
    vid = Path(path).name[:-len("_gt.json")]
    data = json.loads(Path(path).read_text())["data"]
    T, agents, _ego = parse_video(data, _G["labels"])
    add_headway(vid, T, agents)
    out = {k: [] for k in GEO_Q.values()}
    for r in agents.values():
        dq = r.get("dq")
        if not dq:
            continue
        m = ~np.isnan(r["box"][:, 3])
        m[1::5] = m[2::5] = m[3::5] = m[4::5] = False
        for k, src in (("ttc", "ttc"), ("closing", "closing"), ("v_obj", "v_obj"), ("hw", "hw"), ("Z", "Z")):
            if src in dq:
                out[k].append(np.asarray(dq[src], float)[m])
        out["latm"].append(np.abs(np.asarray(dq["X"], float))[m])
        out["latv"].append(np.abs(np.asarray(dq["lat_v"], float))[m])
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def label_counts(path):
    """Counter((group, label)) of one video's frames (the label vocabulary pass)."""
    data = json.loads(Path(path).read_text())["data"]
    _T, agents, _ego = parse_video(data, _G["labels"])
    out = Counter()
    for rec in agents.values():
        for n, v in rec["lab"].items():
            out[(rec["group"], n)] += int(v.sum())
    return out


def agent_state(r, q, voc, fam, T):
    """(T, len(group_states)) bool states of one agent: GEO, its labels, its label families."""
    if "dq" in r:
        q = {**q, **r["dq"]}
    lab = np.stack([r["lab"].get(n, np.zeros(T, bool)) for n in voc], axis=1) if voc else np.zeros((T, 0), bool)
    fm = (np.stack([lab[:, [voc.index(m) for m in mem]].any(axis=1) for mem in fam.values()], axis=1)
          if fam else np.zeros((T, 0), bool))
    return np.concatenate([geo_states(q), lab, fm], axis=1)


def video_atoms(T, agents, ego, vocab, ego_labels):
    """(T, len(names)) bool atoms of one video (the order of `atom_names`)."""
    cols = []
    ego_loom = []
    for g, sels in SELECTORS.items():
        voc = vocab.get(g, [])
        fam = families(voc)
        st_names = group_states(voc)
        recs = [r for r in agents.values() if r["group"] == g]
        qs = [{**agent_quantities(r["box"]), **r.get("dq", {})} for r in recs]
        if g != "tl":
            ego_loom += [q["loom"] for q in qs]
        S, E, TS = [], [], []
        KT = len(temporal_names(voc))
        for r, q in zip(recs, qs):
            s = agent_state(r, q, voc, fam, T)
            S.append(s)
            E.append(in_ranges(run_ages(s)))
            if KT:
                TS.append(temporal_states(s, q, voc))
        K = len(st_names)
        present = np.stack([~np.isnan(q["h"]) for q in qs]) if qs else np.zeros((0, T), bool)
        for sel in sels:
            if not recs:
                cols += [np.zeros((T, K), bool), np.zeros((T, K * len(RANGES)), bool), np.zeros((T, KT), bool)]
                continue
            if sel == "any":
                s_out = np.logical_or.reduce(S)
                e_out = np.logical_or.reduce(E)
                t_out = np.logical_or.reduce(TS) if KT else np.zeros((T, 0), bool)
            else:
                idx = select_index(qs, present, sel)
                s_out = np.zeros((T, K), bool)
                e_out = np.zeros((T, K, len(RANGES)), bool)
                t_out = np.zeros((T, KT), bool)
                for a in range(len(recs)):
                    m = idx == a
                    s_out[m] = S[a][m]
                    e_out[m] = E[a][m]
                    if KT:
                        t_out[m] = TS[a][m]
            cols += [s_out, e_out.reshape(T, -1), t_out]
    for g in ("veh", "ped", "cyc"):
        n = sum((~np.isnan(r["box"][:, 3])).astype(int) for r in agents.values() if r["group"] == g)
        n = n if isinstance(n, np.ndarray) else np.zeros(T, int)
        cols.append(np.stack([n >= c for c in COUNT_CUTS], axis=1))
    el = np.stack([np.array([a in ego[t] for t in range(T)]) for a in ego_labels], axis=1) if ego_labels \
        else np.zeros((T, 0), bool)
    cols += [el, in_ranges(run_ages(el)).reshape(T, -1)]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sp = np.nanmedian(np.stack(ego_loom), axis=0) if ego_loom else np.full(T, np.nan)
        cols.append(np.stack([sp > c for c in EGO_LOOM_CUTS] + [sp < c for c in EGO_LOOM_CUTS], axis=1))
        if W3D:                      # the ego's measured speed / deceleration (nan: video without Waymo data)
            e3 = _G.get("w3_ego")
            e3 = e3 if e3 is not None and len(e3) == T else np.full((T, 3), np.nan)
            Ek = np.stack([e3[:, 0] < c for c in EGO_V_CUTS] + [e3[:, 1] < -c for c in DEC_CUTS]
                          + ([e3[:, 0] >= c for c in EGO_V_CUTS] + [e3[:, 1] > c for c in DEC_CUTS] if EGO_KIN else [])
                          + ([e3[:, 2] > c for c in YAW_CUTS] + [e3[:, 2] < -c for c in YAW_CUTS]
                             + [np.abs(e3[:, 2]) < YAW_CUTS[0]] if EGO_YAW else []), axis=1)
            cols.append(Ek)
            if EGO_KIN:              # (--pr_ego_kin) how long each state has held
                cols.append(in_ranges(run_ages(Ek)).reshape(T, -1))
    if TEMPORAL:                     # the ego's speed changes and the past of its labels / speed changes
        esp = _G.get("ego_sp")
        esp = np.asarray(esp, float) if esp is not None and len(esp) == T else np.full(T, np.nan)
        D = speed_change(esp)
        cols += [D, past_held(np.concatenate([el, D], axis=1))]
    X = np.concatenate(cols, axis=1)
    return X


def head_onsets(ego, head, T):
    """Onset frames (0-based) of the ego label head: runs more than MIN_OFF frames apart, not on the first frame
    (as check_rules.onsets)."""
    frames = [t for t in range(T) if head in ego[t]]
    out, last = [], None
    for f in frames:
        if (last is None or f - last > MIN_OFF) and f > 0:
            out.append(f)
        last = f
    return out


def delay_label(onsets, active, D, end):
    """--pr_label_delay D (2026-12-15): (onsets, active) of the head's label series shifted D frames later (the
    detection of the current state); end = the unit's last frame + 1 (the clip, or the agent's track). An onset whose
    shifted frame is not before `end` cannot be scored: its frames from the onset on are masked (active: neither a
    detection nor a false alarm). Frames [0, D) take the first frame's state."""
    act = np.asarray(active, bool)
    if D <= 0:
        return list(onsets), act
    out = np.empty_like(act)
    out[D:] = act[:-D] if D < len(act) else act[:0]
    out[:min(D, len(act))] = act[0] if len(act) else False
    keep = []
    for o in onsets:
        if o + D < end:
            keep.append(o + D)
        else:
            out[o:end] = True
    return keep, out


def own_label_rx(args, ah, vocab, labels_json, ego_labels):
    """--pr_own_labels (2026-12-15): the regex of the target's own action-label atoms, "" when kept: ego heads every
    ego:<AV label> (the head itself is no atom), agent heads self:<action label or a family with one>; with their
    ranges (@[..)), past (was[..):) and negations (!); the location labels stay."""
    if not (args.pr_own_labels == "drop" or (args.pr_own_labels == "auto" and args.pr_label_delay > 0)):
        return ""
    if ah is None:
        own, pre = list(ego_labels), "ego:"
    else:
        acts = set(labels_json.get("action_labels") or [])
        voc = vocab.get(head_group(ah), [])
        own = [n for n in voc if n in acts] + [f for f, mem in families(voc).items() if any(m in acts for m in mem)]
        pre = "self:"
    if not own:
        return ""
    return rf"^!?{pre}(was\[[^)]*\):)?({'|'.join(re.escape(n) for n in own)})(@|$)"


def rows_of(T, onsets, active, neg_keep, rng):
    """(row frames, onset frame per row or -1): positives t in [o - WINDOW, o - 1] with the head not active at t;
    negatives: no onset in [t - NEG_BEFORE, t + NEG_AFTER], head not active, every NEG_STRIDE-th, kept with neg_keep."""
    pos_t, pos_o = [], []
    for o in onsets:            # with a minimum lead the target moves earlier: predict the onset LEAD0 frames ahead
        for t in range(max(0, o - LEAD0 - WINDOW), min(T, max(0, o - LEAD0))):
            if not active[t]:
                pos_t.append(t)
                pos_o.append(o)
    near = np.zeros(T, bool)
    for o in onsets:
        near[max(0, o - NEG_AFTER):min(T, o + NEG_BEFORE + 1)] = True
    neg = [t for t in range(0, T, NEG_STRIDE) if not near[t] and not active[t] and rng.random() < neg_keep]
    return np.array(pos_t + neg, dtype=np.int64), np.array(pos_o + [-1] * len(neg), dtype=np.int64)


def gate_label(vid, uid, lab, r, T):
    """(2026-12-18, --pr_label_gate) a simulated annotator: the observed label = the true label AND the annotator
    attends to the agent. det:D - attends from the first frame the agent is closer than D m (box geometry, r["dq"])
    on; soft:D:delay:drop - per track a random attention distance in [D/2, 3D/2), a random start delay in [0, delay) s
    and with probability drop never labelled (ROAD++ pedestrians: moving the whole time, labelled late and only once
    close). The test videos of PR_LABEL_GATE_TRUE keep the true label. Deterministic per (video, track)."""
    spec = os.environ.get("PR_LABEL_GATE", "")
    if not spec:
        return lab
    if "gate_true" not in _G:
        _G["gate_true"] = set(x for x in os.environ.get("PR_LABEL_GATE_TRUE", "").split(",") if x)
    if vid in _G["gate_true"]:
        return lab
    p = spec.split(":")
    D = float(p[1])
    rng = np.random.default_rng(zlib.crc32(f"gate:{vid}:{uid}".encode()))
    u_d, u_t, u_x = rng.random(3)
    if p[0] == "soft":
        D, delay, drop = D * (0.5 + u_d), int(u_t * float(p[2]) * FPS), u_x < float(p[3])
    else:
        delay, drop = 0, False
    if drop:
        return np.zeros(T, bool)
    dq = r.get("dq") or {}
    Z, X = (np.asarray(dq.get(k, np.full(T, np.nan)), float) for k in ("Z", "X"))
    with np.errstate(invalid="ignore"):
        close = np.nonzero(np.isfinite(Z) & (np.sqrt(Z ** 2 + np.nan_to_num(X) ** 2) < D))[0]
    if not len(close):
        return np.zeros(T, bool)
    att = np.zeros(T, bool)
    att[min(T, int(close[0]) + delay):] = True
    return lab & att


def _video_rows(path):
    vid = Path(path).name[:-len("_gt.json")]
    if os.environ.get("PR_TRUTH_ENVS") and _G.get("truth"):     # --pr_envs: the world of this video's dataset
        if "truth_envs" not in _G:
            _G["truth_envs"] = json.loads(os.environ["PR_TRUTH_ENVS"])
        te = _G["truth_envs"].get(str(Path(path).resolve().parent.parent)) or \
            _G["truth_envs"].get(str(Path(path).parent.parent))
        if te:
            _G["truth"].update(te)
    data = json.loads(Path(path).read_text())["data"]
    if _WHY_EDIT[0] is not None:    # (2026-12-23, --pr_why, C2) one candidate object taken out of the input
        why_edit(data, _WHY_EDIT[0])
    drop_ = os.environ.get("PR_OBJ_DROP", "")
    if drop_:                       # --pr_obj_drop (2026-12-10, B1): an agent missed by perception for a whole video
        src_ = re.sub(r"__ped[01]$", "", vid)           # (do-pair arms: the source's draw, the same detector error)
        for spec_ in drop_.split(","):
            suf_, eps_ = spec_.rsplit(":", 1)
            if np.random.default_rng(zlib.crc32(f"objdrop:{suf_}:{src_}".encode())).random() < float(eps_):
                end_ = f"-{suf_}"
                for fr_ in data["frames"].values():
                    fr_["annos"] = {k: a for k, a in (fr_.get("annos") or {}).items()
                                    if not str(a.get("tube_uid", "")).endswith(end_)}
    if tl_missed(vid):              # --pr_tl_noise (2026-12-11, V2): the signal head's Red / Amber read Green
        ac_ = label_names(_G["labels"], "action")
        red_ = {ac_.index(x) for x in ("Red", "Amber") if x in ac_}
        if red_ and "Green" in ac_:
            g_ = ac_.index("Green")
            for fr_ in data["frames"].values():
                for a_ in (fr_.get("annos") or {}).values():
                    if str(a_.get("tube_uid", "")).endswith("-__tl__"):
                        a_["action_ids"] = [g_ if i_ in red_ else i_ for i_ in a_.get("action_ids") or []]
    T, agents, ego = parse_video(data, _G["labels"])
    add_agent_concepts(T, agents)
    add_headway(vid, T, agents)
    add_state_labels(vid, T, agents)     # (after add_headway: the s2 features read r["dq"] and the ego's kinematics)
    add_cascade(vid, T, agents, ego)
    rng = np.random.default_rng(zlib.crc32(vid.encode()))
    ah = _G.get("ahead")
    if ah is None:                  # an ego head: one unit, the video
        onsets = head_onsets(ego, _G["head"], T)
        active = np.array([_G["head"] in ego[t] for t in range(T)])
        if LABEL_DELAY:
            onsets, active = delay_label(onsets, active, LABEL_DELAY, T)
        t, o = rows_of(T, onsets, active, _G["neg_keep"], rng)
        return vid, T, agents, ego, [{"key": vid, "uid": None, "onsets": onsets, "active": active, "t": t, "o": o,
                                      "lo": 0, "hi": T}]
    units = []                      # an agent head: one unit per target agent (its track)
    for uid in sorted(agents):
        r = agents[uid]
        if not is_target(r, ah):
            continue
        present = ~np.isnan(r["box"][:, 3])
        if present.sum() < MIN_TRACK:
            continue
        lab = r["lab"].get(ah[1], np.zeros(T, bool)) & present
        lab = gate_label(vid, uid, lab, r, T)       # (--pr_label_gate: a simulated annotator; off: unchanged)
        onsets = agent_onsets(lab, present)
        if LABEL_DELAY:             # (the delayed label, then the frames the agent is not seen)
            onsets, lab = delay_label(onsets, lab, LABEL_DELAY, int(np.nonzero(present)[0][-1]) + 1)
        active = lab | ~present
        t, o = rows_of(T, onsets, active, _G["neg_keep"], rng)
        pf = np.nonzero(present)[0]
        units.append({"key": uid, "uid": uid, "onsets": onsets, "active": active, "t": t, "o": o,
                      "lo": int(pf[0]), "hi": int(pf[-1]) + 1})
    return vid, T, agents, ego, units


def _abk_of(vid, T):
    return agent_bk(vid, T) if (_G.get("truth") or {}).get("abk_cuts") is not None else None


_WHY_EDIT = [None]          # (2026-12-23, --pr_why) the edit `_video_rows` applies: ("drop", tube uid) / ("green", None)
WHY_KINDS = {"R1": "pedestrian", "R3": "lead"}      # the injected rules of the SUMO generator -> the body agent's kind


def why_edit(data, edit):
    """(2026-12-23, --pr_why) In place on a gt json's data: ("drop", tube uid) deletes every box of that tube (the
    person / vehicle never perceived, its labels with it); ("drop_tl", None) every box of the traffic light (the signal
    head as an object, as the other candidates; 2026-12-23: the colour-only edit changed nothing in a language without
    colour labels while rules read the light's box, "a signal ahead"); ("green", None) reads its Red / Amber as Green
    (the simulation's intervention, a property of the object)."""
    kind, tube = edit
    if kind in ("drop", "drop_tl"):
        keep_ = (lambda u: u != tube) if kind == "drop" else (lambda u: not u.endswith("-__tl__"))
        for fr_ in data["frames"].values():
            an_ = fr_.get("annos")
            if an_:
                fr_["annos"] = {k: a for k, a in an_.items() if keep_(str(a.get("tube_uid", "")))}
        return
    ac_ = label_names(_G["labels"], "action")
    red_ = {ac_.index(x) for x in ("Red", "Amber") if x in ac_}
    if red_ and "Green" in ac_:
        g_ = ac_.index("Green")
        for fr_ in data["frames"].values():
            for a_ in (fr_.get("annos") or {}).values():
                if str(a_.get("tube_uid", "")).endswith("-__tl__"):
                    a_["action_ids"] = [g_ if i_ in red_ else i_ for i_ in a_.get("action_ids") or []]


def why_unit(job):
    """--pr_why worker (C2): the ego unit of one test video as it is and with each candidate taken out (`why_edit`,
    every atom recomputed), frames [lo, hi) only; the candidates' distances to the ego in the simulator's world 1 s
    before each onset (the nearest baseline). job = (gt path, lo, hi, [(key, edit)], world file, {frame: [(key, kind)]})
    -> (vid, {key: (X, B, active)}, {(frame, key): metres})."""
    path, lo, hi, edits, wfile, dreq = job
    vid = Path(path).name[:-len("_gt.json")]
    out = {}
    for key, edit in [("base", None)] + list(edits):
        _WHY_EDIT[0] = edit
        try:
            units = process_full(path)
        except Exception as e_:     # one video's failure is counted (no_unit), never the diagnosis' end
            print(f"[Prim] C2 why: {vid} ({key}) FAILED: {e_!r}", flush=True)
            return vid, {}, {}
        finally:
            _WHY_EDIT[0] = None
        if not units:
            return vid, {}, {}
        _v, X, B, _o, act = units[0]
        out[key] = (X[lo:hi], B[lo:hi], np.asarray(act, bool)[lo:hi])
    dist = {}
    if dreq and wfile and Path(wfile).exists():
        import gzip
        try:
            with gzip.open(wfile, "rt") as fh:
                world = json.load(fh)
            for f, req in dreq.items():
                fr = world[min(max(0, int(f)), len(world) - 1)]
                ego = (fr.get("veh") or {}).get("ego")
                for key, kind in req:
                    a = (fr.get("veh") or {}).get(key) or (fr.get("ped") or {}).get(key)
                    if kind == "red_light":
                        d = float((fr.get("tl") or {}).get("dist", 1e9))
                    elif a is None or ego is None:
                        d = 1e9
                    else:
                        d = math.hypot(a["x"] - ego["x"], a["y"] - ego["y"])
                    dist[(int(f), key)] = d
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            dist = {}
    return vid, out, dist


_FULL_CACHE = {}            # (2026-12-17, faster runs) (initargs hash, path) -> process_full's units, read-only
_FULL_BYTES = [0]
FULL_CACHE_GB = float(os.environ.get("PR_FULL_CACHE_GB", 48))


def _ex_key(ex):
    """A hash of an executor's initializer arguments (the workers' state process_full depends on); None: unhashable."""
    try:
        import pickle
        return zlib.crc32(pickle.dumps(getattr(ex, "_initargs", None), protocol=4))
    except Exception:
        return None


def _frozen(units):
    nb = 0
    for u in units:
        for x in u:
            if isinstance(x, np.ndarray):
                x.setflags(write=False)     # a consumer that writes in place fails loudly instead of corrupting
                nb += x.nbytes
    return nb


def fmap(ex, fn, paths, chunksize=4):
    """ex.map over videos of a worker returning a list of units, flattened. process_full's results are kept in memory
    (--pr_full_cache, up to PR_FULL_CACHE_GB): a later pass over the same videos with the same worker state reads them
    instead of recomputing every atom (a run made ~10 passes over val / train / test)."""
    paths = list(paths)
    key = _ex_key(ex) if (fn is process_full and FULL_CACHE_GB > 0) else None
    if key is None:
        for lst in ex.map(fn, paths, chunksize=chunksize):
            yield from lst
        return
    miss = [p for p in paths if (key, p) not in _FULL_CACHE]
    it = iter(ex.map(fn, miss, chunksize=chunksize)) if miss else iter(())    # in path order: streamed
    for p in paths:
        if (key, p) in _FULL_CACHE:
            yield from _FULL_CACHE[(key, p)]
            continue
        lst = next(it)
        if _FULL_BYTES[0] < FULL_CACHE_GB * 2 ** 30:
            _FULL_BYTES[0] += _frozen(lst)
            _FULL_CACHE[(key, p)] = lst
        yield from lst


def bound_cols(T, agents):
    """(T, len(requests) * len(GEO)) bound atoms: per request (group, core state, range or None) of _G["bound"],
    "exists an agent of the group with the core and each GEO state" (the same agent)."""
    cols = []
    for g, state, rng_name in _G["bound"]:
        voc = _G["vocab"].get(g, [])
        fam = families(voc)
        k = group_states(voc).index(state)
        out = np.zeros((T, len(GEO)), bool)
        for r in agents.values():
            if r["group"] != g:
                continue
            st = agent_state(r, agent_quantities(r["box"]), voc, fam, T)
            c = st[:, k] if rng_name is None else in_ranges(run_ages(st[:, [k]]))[:, 0, RANGE_NAMES.index(rng_name)]
            out |= c[:, None] & st[:, :len(GEO)]
        cols.append(out)
    return np.concatenate(cols, axis=1) if cols else np.zeros((T, 0), bool)


def process_bound(path):
    """The bound atoms of one video's rows (the same rows as `process`)."""
    vid, T, agents, _ego, units = _video_rows(path)
    X = bound_cols(T, agents)
    parts = [X[u["t"]] for u in units if len(u["t"])]
    return vid, np.concatenate(parts) if parts else np.zeros((0, X.shape[1]), bool)


def process_full(path):
    """Every frame of each unit (the event-level evaluation): [(key, atoms (T', K0), bound atoms, onsets, active)];
    the ego: one unit, the video; an agent head: one per target agent, its frames from its first to its last
    appearance, key "<tube uid>|<first frame>" (onsets relative to it)."""
    vid, T, agents, ego, units = _video_rows(path)
    X, B = base_atoms(T, agents, ego, vid), bound_cols(T, agents)
    Qa = _abk_of(vid, T)
    out = []
    for u in units:
        if u["uid"] is None:
            ons, act = u["onsets"], u["active"]
            early = [o for o in ons if o < MIN_HISTORY]
            if early:               # no history before them: neither a detection nor a miss nor a false alarm
                act = np.array(act, bool).copy()
                act[:max(early)] = True
                ons = [o for o in ons if o >= MIN_HISTORY]
            out.append((vid, X, B, ons, act))
            continue
        lo, hi = u["lo"], u["hi"]
        out.append((f"{u['key']}|{lo}", unit_atoms(vid, T, agents, X, u, Qa, ego)[lo:hi], B[lo:hi],
                    [o - lo for o in u["onsets"]], u["active"][lo:hi]))
    return out


def _ladder_key(name):
    """"opening>0.43" -> ("opening", ">", 0.43); None for the other states."""
    m = re.match(r"^(.*?)(>=|<|>)(-?[0-9.]+(?:e[+-]?[0-9]+)?)$", name)
    return (m.group(1), m.group(2), float(m.group(3))) if m else None


def compact_states(names_on, ages):
    """The active states of one frame (GEO order) -> [(name, age in frames)]: of a ladder only its tightest active cut
    (">" / ">=": the largest, "<": the smallest); the others as they are."""
    best = {}
    for n, a in zip(names_on, ages):
        k = _ladder_key(n)
        if k is None:
            continue
        fam = (k[0], k[1])
        if fam not in best or (k[2] > best[fam][0] if k[1] != "<" else k[2] < best[fam][0]):
            best[fam] = (k[2], n)
    keep = {v[1] for v in best.values()}
    return [(n, int(a)) for n, a in zip(names_on, ages) if _ladder_key(n) is None or n in keep]


def viz_cases(path):
    """(2026-12-16, --pr_viz_spec) The test units of one video under the rule set R of a finished run (cascade_spec):
    per target agent R's alarms, its onsets and false episodes (`event_detail`); per missed onset (FN), detected onset
    (TP) and false episode (FP) the clip data: frames, the target's box, the other road users' boxes, the head's label
    (as annotated, not delayed), the masked frames, R's alarms and fired rules, the closest rule's missing literals and
    the target's active GEO states (`compact_states`) with how long each has held."""
    cfg = _G.get("viz")
    if cfg is None:
        cfg = _G["viz"] = json.loads(Path(os.environ["PR_VIZ_CFG"]).read_text())
        cfg["ix"] = {n: i for i, n in enumerate(_G["names"])}
        cfg["neg_src"] = np.array([cfg["ix"][n[1:]] for n in _G["names"] if n.startswith("!")], dtype=np.int64)
    ix, rules = cfg["ix"], cfg["rules"]
    gap, lead, pre, post, fp_pad, max_len = (cfg[k] for k in ("gap", "lead", "pre", "post", "fp_pad", "max_len"))
    vid, T, agents, ego, units = _video_rows(path)
    X, Qa = base_atoms(T, agents, ego, vid), _abk_of(vid, T)
    ah = _G["ahead"]
    out = []
    for u in units:
        lo, hi = u["lo"], u["hi"]
        r = agents[u["uid"]]
        Xu = unit_atoms(vid, T, agents, X, u, Qa, ego)[lo:hi]
        Xu = np.concatenate([Xu, ~Xu[:, cfg["neg_src"]]], axis=1)
        F = np.stack([spec_fire(rl, Xu, ix) for rl in rules], axis=1) if rules else np.zeros((hi - lo, 0), bool)
        f = F.any(axis=1)
        ons = [o - lo for o in u["onsets"]]
        act = u["active"][lo:hi]
        det, false_, _true = event_detail(f, ons, act, gap, lead)
        picks = [("TP" if d else "FN", o) for o, d in zip(ons, det)] + [("FP", ab) for ab in false_]
        if not picks:
            continue
        voc = _G["vocab"].get(r["group"], [])
        S = agent_state(r, agent_quantities(r["box"]), voc, families(voc), T)[:, :len(GEO)]
        A = run_ages(S)
        present = ~np.isnan(r["box"][:, 3])
        lab = r["lab"].get(ah[1], np.zeros(T, bool)) & present

        def lit_ok(l, t):
            kind, ns = l
            return bool(Xu[t, [ix[n] for n in ns]].any())

        def closest(t):         # the rule with the most satisfied literals at frame t (unit-relative): (k, have, need,
            best = None         # missing literals)
            for k, rl in enumerate(rules):
                c_ok = lit_ok(rl["core"], t)
                ev = [(l, lit_ok(l, t)) for l in rl["ev"]]
                th = int(rl["theta"]) if rl["ev"] else 0
                have = int(c_ok) + min(sum(o_ for _l, o_ in ev), th)
                miss = ([" | ".join(rl["core"][1])] if not c_ok else []) + \
                    ([" | ".join(l[1]) for l, o_ in ev if not o_] if sum(o_ for _l, o_ in ev) < th else [])
                sc = have / (1 + th)
                if best is None or sc > best[0]:
                    best = (sc, k, have, 1 + th, miss)
            return best[1:] if best else None
        others = [(q, rr) for q, rr in agents.items() if q != u["uid"] and rr["group"] != "tl"]
        for kind, x in picks:
            if kind == "FP":
                a, b = x
                c0, c1 = a - fp_pad, min(b + fp_pad, a - fp_pad + max_len)
                o_true = None
            else:
                o_true = x - LABEL_DELAY        # the annotated onset (x: the delayed one)
                c0, c1 = o_true - pre, o_true + post
            c0, c1 = max(c0, 0), min(c1, hi - lo - 1)
            fr = []
            for t in range(c0, c1 + 1):
                ta = t + lo
                on_ = np.nonzero(S[ta])[0]
                st = compact_states([GEO[i] for i in on_], A[ta, on_])
                cl = closest(t)
                fr.append({"t": ta, "box": None if not present[ta] else [float(v) for v in r["box"][ta]],
                           "others": [[g_["group"][0]] + [round(float(v), 4) for v in g_["box"][ta]]
                                      for _q, g_ in others if not np.isnan(g_["box"][ta, 3])],
                           "label": bool(lab[ta]), "masked": bool(act[t]), "alarm": bool(f[t]),
                           "fired": [int(k) for k in np.nonzero(F[t])[0]],
                           "closest": cl, "states": st})
            out.append({"kind": kind, "vid": vid, "uid": u["uid"], "lo": lo, "label_name": ah[1],
                        "onset": None if o_true is None else int(o_true + lo),
                        "episode": None if kind != "FP" else [int(x[0] + lo), int(x[1] + lo)],
                        "detected_by": sorted({int(k) for t in range(max(0, x - lead), x) for k in np.nonzero(F[t])[0]})
                        if kind == "TP" else [], "frames": fr})
    return out


def split_key(key):
    """A unit key of `process_full` -> (video or tube uid, first frame)."""
    if "|" in key:
        k, lo = key.rsplit("|", 1)
        return k, int(lo)
    return key, 0


def process_units(path):
    """The rows of each unit of one video: [(key, X rows, row frames, onset per row, onsets)]."""
    vid, T, agents, ego, units = _video_rows(path)
    X = base_atoms(T, agents, ego, vid)
    Qa = _abk_of(vid, T)
    K = len(_G["names"]) - sum(n.startswith("!") for n in _G["names"])
    out = []
    for u in units:
        Xu = unit_atoms(vid, T, agents, X, u, Qa, ego)
        if Xu.shape[1] != K:
            raise ValueError(f"{vid}: {Xu.shape[1]} atoms, vocabulary {K} positive")
        out.append((u["key"], Xu[u["t"]] if len(u["t"]) else np.zeros((0, K), bool), u["t"], u["o"], u["onsets"]))
    return out


def process(path):
    """The rows of one video of an ego head (concept_loop): (vid, X rows, row frames, onset per row, onsets)."""
    (out,) = process_units(path)
    return out


# ---------------------------------------------------------------- bit sets and search (pure)
def bh_mask(pv, q):
    """Benjamini-Hochberg: True where the p-value is significant at false discovery rate q."""
    pv = np.asarray(pv, float)
    m = len(pv)
    if not m:
        return np.zeros(0, bool)
    order = np.argsort(pv)
    passed = pv[order] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(passed)[0]
    out = np.zeros(m, bool)
    if len(k):
        out[order[:k[-1] + 1]] = True
    return out


def enrich_p(k, prec, p0):
    """One-sided binomial p-value of a rule covering k val onsets at precision prec against the base rate p0: the
    effective trials k / prec (as the Wilson bound uses them)."""
    from scipy.stats import binom
    k = np.asarray(k, float)
    n = np.maximum(np.round(k / np.maximum(np.asarray(prec, float), 1e-9)), k)
    return binom.sf(k - 1, n, p0)


def wilson(pos, n, z=1.96):
    """Wilson lower bound of pos / n (arrays; n may be weighted)."""
    pos, n = np.asarray(pos, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, pos / n, 0.0)
        d = 1 + z * z / np.maximum(n, 1e-9)
        lb = (p + z * z / (2 * np.maximum(n, 1e-9)) - z * np.sqrt(p * (1 - p) / np.maximum(n, 1e-9)
                                                                + z * z / (4 * np.maximum(n, 1e-9) ** 2))) / d
    return np.where(n > 0, lb, 0.0)


class Bits:
    """One split: positives (K + 1, P) bool, columns grouped by onset; negatives (K + 1, N8) packed; atom K = true."""

    def __init__(self, X, onset_key, w):
        y = np.array([k is not None for k in onset_key], dtype=bool)
        keys = [k for k in onset_key if k is not None]
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        pos = X[y][np.asarray(order, dtype=np.int64)]
        self.onsets = sorted(set(keys))
        ix = {k: i for i, k in enumerate(self.onsets)}
        oid = np.array([ix[keys[i]] for i in order], dtype=np.int64)
        self.starts = np.r_[0, np.nonzero(np.diff(oid))[0] + 1] if len(oid) else np.zeros(0, int)
        K = X.shape[1]
        self.P = np.concatenate([pos.T, np.ones((1, len(pos)), bool)], axis=0)
        neg = X[~y]
        self.N = len(neg)
        self.Nb = np.concatenate([np.packbits(neg.T, axis=1), np.packbits(np.ones((1, len(neg)), bool), axis=1)])
        self.K, self.w = K, w

    def masks(self, R):
        """(C, L) atom indices (pad K) -> positives (C, P) bool, negatives (C, N8) packed."""
        p, n = self.P[R[:, 0]], self.Nb[R[:, 0]]
        for j in range(1, R.shape[1]):
            p = p & self.P[R[:, j]]
            n = n & self.Nb[R[:, j]]
        return p, n

    def cover(self, p):
        """(C, P) -> (C, onsets) bool."""
        if p.shape[1] == 0:
            return np.zeros((len(p), 0), bool)
        return np.logical_or.reduceat(p, self.starts, axis=1)

    def stats(self, R, batch=2000):
        """pos rows, neg rows, onsets covered (C, onsets) of rules R."""
        pc, nc, cov = [], [], []
        for b in range(0, len(R), batch):
            p, n = self.masks(R[b:b + batch])
            pc.append(p.sum(1))
            nc.append(LUT[n].sum(1, dtype=np.int64))
            cov.append(self.cover(p))
        if not pc:
            return np.zeros(0), np.zeros(0), np.zeros((0, len(self.onsets)), bool)
        return np.concatenate(pc), np.concatenate(nc), np.concatenate(cov)


def pad(rules, L, K):
    R = np.full((len(rules), L), K, dtype=np.int64)
    for i, r in enumerate(rules):
        R[i, :len(r)] = sorted(r)
    return R


def spread_beam(order, cov, B, per_onset=BEAM_PER_ONSET):
    """Indices (in the given order of preference) of <= B rules, each covering an onset that fewer than per_onset
    chosen rules cover."""
    count = np.zeros(cov.shape[1], int)
    out = []
    for i in order:
        c = cov[i]
        if c.any() and (count[c] < per_onset).any():
            out.append(i)
            count[c] += 1
            if len(out) >= B:
                break
    return out


def dominated_children(bits, p, cand, clb, tau):
    """(2026-12-09, --pr_child_dominate) bool per child cand[i] of a parent (positive rows p): dominated, i.e. another
    child covers >= tau of its train onsets, covers at least as many onsets and has at least its Wilson bound (ties:
    the earlier one by the bound keeps its place). Such a child adds nothing the other does not: the confounding
    benchmark's ~1000 children 'near the stop line & <some pedestrian atom>' are all narrower copies of 'a pedestrian
    in view' and filled the --pr_children ahead of must-yield."""
    cov = bits.cover(bits.P[cand] & p[None, :])                # (C, onsets)
    f = cov.astype(np.float32)
    n = f.sum(1)
    inter = f @ f.T                                            # inter[g, r]: onsets of r that g covers too
    rank = np.empty(len(cand), np.int64)
    rank[np.argsort(-clb, kind="stable")] = np.arange(len(cand))
    lb_g, lb_r, n_g, n_r = clb[:, None], clb[None, :], n[:, None], n[None, :]
    better = (lb_g >= lb_r) & (n_g >= n_r) & ((lb_g > lb_r) | (n_g > n_r) | (rank[:, None] < rank[None, :]))
    d = better & (inter >= tau * n_r - 1e-6)
    np.fill_diagonal(d, False)
    return d.any(0)


def dominated_children_strict(bits, p, n, cand, pc, nc, chunk=64):
    """(2026-12-09, --pr_child_dom_mode strict) bool per child cand[i] of a parent (positive rows p, packed negative
    rows n; pc / nc: the children's positive / negative rows): strictly dominated, i.e. another child g with
    TP(r) <= TP(g) and FP(g) <= FP(r) (row sets, train), one of them proper. The relevancy of subgroup discovery
    (Lavrac & Gamberger 2005; Garriga, Kralj & Lavrac, JMLR 2008): g is at least as good under every measure that
    rises with TP and falls with FP, and so is every extension g & x against r & x, so the beam loses nothing.
    Children with equal TP and FP (observationally equivalent: a cause and a perfect confounder) are both kept.
    The negatives are the subsample the search sees (--pr_neg_keep)."""
    cov = bits.cover(bits.P[cand] & p[None, :])
    f = cov.astype(np.float32)
    sub = (f @ f.T) >= f.sum(1)[None, :] - 0.5                 # onsets of r within those of g: necessary
    cols = np.nonzero(p)[0]
    pk = np.packbits(bits.P[cand][:, cols], axis=1)            # positive rows within the parent's
    nb = np.nonzero(n)[0]
    nk = bits.Nb[cand][:, nb] & n[nb][None, :]                 # negative bytes within the parent's
    out = np.zeros(len(cand), bool)
    for r in range(len(cand)):
        gs = np.nonzero(sub[:, r] & (pc >= pc[r]) & (nc <= nc[r]) & ((pc > pc[r]) | (nc < nc[r])))[0]
        if not len(gs):
            continue
        gs = gs[np.argsort(-pc[gs], kind="stable")]           # the widest first: the likeliest dominators
        for b in range(0, len(gs), chunk):
            g = gs[b:b + chunk]
            ok = ~(pk[r][None, :] & ~pk[g]).any(1) & ~(nk[g] & ~nk[r][None, :]).any(1)
            if ok.any():
                out[r] = True
                break
    return out


def search(bits, args, forbid=(), trace=None, fam=None):
    """Candidate rules (tuples of atom indices) with >= min_onsets train onsets. trace (--pr_trace): {target rule
    (sorted tuple): {}} filled with, per depth, whether its sub-rules were in the beam (rank of the parent by the
    bound) and the rank of the missing atom among that parent's children. fam (--pr_child_family k > 0): an atom
    family id per atom (the name without its cut and window); a parent takes its --pr_children best children with
    at most k of one family (the best children are otherwise mostly cut / window variants of a few atoms)."""
    K, w, L = bits.K, bits.w, args.pr_max_len
    allowed = np.ones(K, bool)
    allowed[list(forbid)] = False
    singles = [(a,) for a in range(K) if allowed[a]]
    pc, nc, cov = bits.stats(pad(singles, L, K))
    ok = cov.sum(1) >= args.pr_min_onsets
    cands = {singles[i]: (pc[i], nc[i]) for i in np.nonzero(ok)[0]}
    lb = wilson(pc, pc + w * nc)
    level = [singles[i] for i in np.nonzero(ok)[0]]
    level_lb, level_cov = lb[ok], cov[ok]
    if trace is not None:       # the singles of the targets: candidate? rank by the bound
        rank1 = {level[i]: k for k, i in enumerate(np.argsort(-level_lb))}
        for tg, rec in trace.items():
            rec["singles"] = {int(a): {"candidate": (a,) in cands, "rank": rank1.get((a,)), "of": len(level),
                                       "lb": float(lb[singles.index((a,))]) if (a,) in singles else None,
                                       "train_onsets": int(cov[singles.index((a,))].sum()) if (a,) in singles else 0}
                              for a in tg}
    for _depth in range(2, L + 1):
        order_ = np.argsort(-level_lb)
        bsel = spread_beam(order_, level_cov, args.pr_beam)
        beam = [level[i] for i in bsel]
        if trace is not None:
            rk_ = {level[i]: k for k, i in enumerate(order_)}
            bset = set(beam)
            for tg, rec in trace.items():
                if len(tg) != _depth:
                    continue
                subs = [tuple(x for x in tg if x != a) for a in tg]
                rec["parents"] = [{"parent": list(sb), "candidate": sb in cands, "rank": rk_.get(sb),
                                   "of": len(level), "in_beam": sb in bset} for sb in subs]
        new, n_dom, n_child, n_seed, n_seed_new = set(), 0, 0, 0, 0
        for r in beam:
            p, n = bits.masks(pad([r], L, K))
            p, n = p[0], n[0]
            cpc = (bits.P[:K] & p).sum(1)
            par_pc, par_nc = int(p.sum()), int(LUT[n].sum())
            cand = np.nonzero(allowed & (cpc >= args.pr_min_onsets))[0]
            cand = cand[~np.isin(cand, r)]
            if not len(cand):
                continue
            cnc = LUT[bits.Nb[cand] & n].sum(1, dtype=np.int64)
            keep = (cpc[cand] < par_pc) | (cnc < par_nc)               # adds something
            cand, cnc = cand[keep], cnc[keep]
            clb = wilson(cpc[cand], cpc[cand] + w * cnc)
            if args.pr_child_dominate > 0 and len(cand) > 1:
                dom = (dominated_children_strict(bits, p, n, cand, cpc[cand], cnc)
                       if args.pr_child_dom_mode == "strict" else
                       dominated_children(bits, p, cand, clb, args.pr_child_dominate))
            else:
                dom = np.zeros(len(cand), bool)
            n_dom += int(dom.sum())
            n_child += len(cand)
            corder = np.argsort(-clb, kind="stable")
            corder = corder[~dom[corder]]
            if fam is not None and args.pr_child_family > 0:      # at most k children per atom family
                cnt_, pick_ = Counter(), []
                for j in corder:
                    f_ = fam[cand[j]]
                    if cnt_[f_] < args.pr_child_family:
                        cnt_[f_] += 1
                        pick_.append(j)
                        if len(pick_) >= args.pr_children:
                            break
                chosen_ = cand[np.array(pick_, dtype=np.int64)]
            else:
                chosen_ = cand[corder[:args.pr_children]]
            if args.pr_child_cover > 0:     # (2026-12-09) the widest children that are precise enough: the most
                k_ = min(args.pr_child_cover, args.pr_children)     # positive rows at a bound >= --pr_child_floor
                keep_lb = chosen_[:max(args.pr_children - k_, 0)]
                okf = np.nonzero((clb >= args.pr_child_floor) & ~dom)[0]
                wide = cand[okf[np.argsort(-cpc[cand][okf], kind="stable")]]
                wide = [a for a in wide if a not in set(keep_lb.tolist())][:k_]
                chosen_ = np.concatenate([keep_lb, np.asarray(wide, dtype=np.int64)])
            seed_ = []
            if args.pr_child_seeds > 0:     # (2026-12-10) one slot per containment cluster of the precise children
                par_p = par_pc / max(par_pc + w * par_nc, 1e-9)
                pre_ = np.nonzero(~dom & (clb >= par_p + args.pr_child_seed_gain))[0]
                if len(pre_):
                    scov_ = bits.cover(bits.P[cand[pre_]] & p[None, :])
                    cl_ = cluster_rules(scov_, args.pr_child_seed_t)
                    cl_ = sorted(cl_, key=len, reverse=True)[:args.pr_child_seeds]
                    nsc_ = scov_.sum(1)
                    for mem_ in cl_:
                        mem_ = np.asarray(mem_)
                        best_ = mem_[np.lexsort((-clb[pre_[mem_]], -nsc_[mem_]))[0]]  # widest, then the bound
                        seed_.append(int(cand[pre_[best_]]))
                if seed_:
                    was_ = set(chosen_.tolist())
                    n_seed += len(seed_)
                    n_seed_new += sum(a not in was_ for a in seed_)
                    rest_ = [a for a in chosen_.tolist() if a not in set(seed_)]
                    chosen_ = np.asarray((seed_ + rest_)[:max(args.pr_children, len(seed_))], dtype=np.int64)
            if trace is not None:
                for tg, rec in trace.items():
                    if len(tg) == len(r) + 1 and set(r) < set(tg):
                        a_ = (set(tg) - set(r)).pop()
                        pos_ = np.nonzero(cand == a_)[0]
                        rk_c = int((clb > clb[pos_[0]]).sum()) if len(pos_) else None
                        clu_ = None
                        if len(pos_) and not dom[pos_[0]]:      # (2026-12-10) the clusters of the children
                            und_ = np.nonzero(~dom)[0]
                            cov_ = bits.cover(bits.P[cand[und_]] & p[None, :])
                            prc_ = cpc[cand[und_]] / np.maximum(cpc[cand[und_]] + w * cnc[und_], 1e-9)
                            clu_ = child_clusters(cov_, clb[und_], prc_, int(np.nonzero(und_ == pos_[0])[0][0]))
                            for c_ in clu_:              # child positions -> atoms (for the names)
                                for g_ in c_["largest"]:
                                    g_["seed"] = int(cand[und_[g_["seed"]]])
                        rec.setdefault("children", []).append(
                            {"parent": list(r), "atom": int(a_), "child_rank": rk_c, "of": len(cand), "clusters": clu_,
                             "chosen": bool(np.isin(a_, chosen_)),
                             "seed": bool(a_ in seed_),
                             "rank_undominated": (int((clb[~dom] > clb[pos_[0]]).sum()) if len(pos_) and not
                                                  dom[pos_[0]] else None) if args.pr_child_dominate > 0 else None,
                             "of_undominated": int((~dom).sum()) if args.pr_child_dominate > 0 else None,
                             "why_not": "not a child (< min onsets with the parent, or adds nothing)" if not len(pos_) else
                             "dominated by another child (--pr_child_dominate)" if dom[pos_[0]] else None})
            for a in chosen_:
                new.add(tuple(sorted(r + (int(a),))))
        new = [r for r in new if r not in cands]
        if not new:
            break
        pc, nc, cov = bits.stats(pad(new, L, K))
        ok = cov.sum(1) >= args.pr_min_onsets
        level = [new[i] for i in np.nonzero(ok)[0]]
        for i in np.nonzero(ok)[0]:
            cands[new[i]] = (pc[i], nc[i])
        level_lb, level_cov = wilson(pc, pc + w * nc)[ok], cov[ok]
        print(f"[Prim] depth {_depth}: beam {len(beam)}, {len(level)} new candidates"
              + (f"; {n_dom} of {n_child} children dominated (--pr_child_dominate {args.pr_child_dominate})"
                 if args.pr_child_dominate > 0 else "")
              + (f"; {n_seed} cluster seeds reserved, {n_seed_new} of them not in the top by the bound "
                 f"(--pr_child_seeds {args.pr_child_seeds})" if args.pr_child_seeds > 0 else ""))
    return list(cands)


def refine_siblings(names, K):
    """atom -> the atoms that differ from it only in the cut (same subject, quantity, comparison and window; the
    coarse and the fine cuts of its ladder), for `refine_rules`; atoms without a ladder (labels, ...) have none."""
    fam = defaultdict(list)
    key = {}
    for i, n in enumerate(names[:K]):
        m = CUT_RE.match(n)
        if m:
            key[i] = (m.group(1), m.group(2), m.group(3), m.group(5) or "")
            fam[key[i]].append(i)
    return {i: np.asarray(fam[k], dtype=np.int64) for i, k in key.items() if len(fam[k]) > 1}


CUT_RE = re.compile(r"^(!?[a-z]+(?:\.[a-z]+)?:)([a-z_]+)(>=|<|>)([0-9][0-9.e+-]*)(@\[[0-9+-]+\))?$")


def refine_rules(bits, rules, sib, min_onsets, top=0, passes=3):
    """(2026-12-16, the user: after a rule is found, tune its thresholds to the data) Coordinate ascent per candidate:
    each literal with a ladder moves to the sibling cut (`refine_siblings`: the coarse and the fine cuts) with the best
    train Wilson bound of the rule (the search's criterion; >= min_onsets train onsets), the other literals fixed;
    until no literal moves or `passes`. The `top` candidates by the train bound (0: all). A refined rule replaces its
    original (the val keep test sees no extra hypotheses); duplicates merged (first place kept).
    -> (rules, report)."""
    t0 = time.time()
    w, K = bits.w, bits.K
    if not rules:
        return rules, {"refined": 0, "changed": 0, "moves": 0, "time_s": 0.0, "examples": []}
    L = max(len(r) for r in rules)
    R = pad(rules, L, K)
    pc, nc, _cov = bits.stats(R)
    lb = wilson(pc, pc + w * nc)
    order = np.argsort(-lb, kind="stable")
    if top > 0:
        order = order[:top]
    out, n_ch, n_mv, ex = list(rules), 0, 0, []
    for ci in order:
        r = list(rules[ci])
        if not any(a in sib for a in r):
            continue
        cur, moved = float(lb[ci]), False
        for _p in range(passes):
            any_ = False
            for j in range(len(r)):
                s = sib.get(r[j])
                if s is None:
                    continue
                rest = [x for k, x in enumerate(r) if k != j]
                p, n = bits.masks(pad([tuple(rest)], L, K))
                p, n = p[0], n[0]
                ps = bits.P[s] & p[None, :]
                cp = ps.sum(1)
                cn = LUT[bits.Nb[s] & n[None, :]].sum(1, dtype=np.int64)
                clb = wilson(cp, cp + w * cn)
                clb[bits.cover(ps).sum(1) < min_onsets] = -1.0
                clb[np.isin(s, rest)] = -1.0
                b = int(np.argmax(clb))
                if clb[b] > cur + 1e-9 and int(s[b]) != r[j]:
                    r[j], cur, any_, moved = int(s[b]), float(clb[b]), True, True
                    n_mv += 1
            if not any_:
                break
        if moved:
            out[ci] = tuple(sorted(r))
            n_ch += 1
            ex.append((cur - float(lb[ci]), rules[ci], out[ci], float(lb[ci]), cur))
    seen, res = set(), []
    for r in out:
        if r not in seen:
            seen.add(r)
            res.append(r)
    ex.sort(key=lambda x: -x[0])
    rep = {"refined": int(len(order)), "changed": n_ch, "moves": n_mv, "merged": len(out) - len(res),
           "time_s": round(time.time() - t0, 1), "examples": ex[:20]}
    return res, rep


def hyp_terms(h):
    """The conjunctions of a hypothesis: "rule" [atoms] = one; "any_of" [[atoms], ...] = their OR (2026-12-09: the
    cause OR the confounder, as the compression builds it, against the cause alone)."""
    return [list(t) for t in h["any_of"]] if "any_of" in h else [list(h["rule"])]


def hyp_text(terms):
    return " & ".join(terms[0]) if len(terms) == 1 else " OR ".join(f"({' & '.join(t)})" for t in terms)


def hyp_mask(X, terms, pos_of):
    """Rows of X where the hypothesis (an OR of conjunctions of atoms, "!" negated) holds."""
    m = np.zeros(len(X), bool)
    for t in terms:
        mt = np.ones(len(X), bool)
        for a in t:
            c_ = X[:, pos_of[a.lstrip("!")]]
            mt &= ~c_ if a.startswith("!") else c_
        m |= mt
    return m


def expand_hyps(hyps, names, max_each=12):
    """Hypothesis rules whose atoms may hold a glob ("!veh.lead:hw<*": the cuts differ per dataset): one hypothesis
    per matching atom (the first glob of a rule; at most max_each; a glob without "@" matches no event atom), named
    <name> [<atom>]."""
    import fnmatch
    pos = [n for n in names if not n.startswith("!")]
    out = []
    for h in hyps:
        if "any_of" in h:           # an OR: no glob expansion
            out.append(h)
            continue
        g = next((k for k, a in enumerate(h["rule"]) if "*" in a), None)
        if g is None:
            out.append(h)
            continue
        neg, pat = h["rule"][g].startswith("!"), h["rule"][g].lstrip("!")
        hits = [n for n in pos if fnmatch.fnmatchcase(n, pat) and ("@" in pat or "@" not in n)][:max_each]
        if not hits:
            out.append({"name": h["name"], "rule": h["rule"]})     # reported as missing
        for n in hits:
            r = list(h["rule"])
            r[g] = ("!" if neg else "") + n
            out += expand_hyps([{"name": f"{h['name']} [{r[g]}]", "rule": r}], names, max_each)
    return out


def add_exceptions(bits, rules, args, neg_ix):
    """Default rules with exceptions (FOLD-R++ style, 2026-12-07: a shortcut appears when a frequent general rule
    misses the precision bar and only its conjunctions with a co-occurring cue pass). For each candidate with train
    precision in [--pr_exc_lo, --pr_min_prec) and >= --pr_exc_min_onsets train onsets (most onsets first, at most
    --pr_exc_defaults): add greedily up to --pr_exc_max negated atoms, each the one with the best train Wilson bound
    among those that keep >= --pr_exc_keep of the default's onsets, while the bound rises. -> (new rules, report)"""
    K, w = bits.K, bits.w
    L = args.pr_max_len + args.pr_exc_max
    if not rules or not neg_ix:
        return [], {"defaults": 0}
    R = pad(rules, L, K)
    pc, nc, cov = bits.stats(R)
    prec = pc / np.maximum(pc + w * nc, 1e-9)
    on = cov.sum(1)
    cand = np.nonzero((prec >= args.pr_exc_lo) & (prec < args.pr_min_prec) & (on >= args.pr_exc_min_onsets))[0]
    cand = cand[np.argsort(-on[cand], kind="stable")][:args.pr_exc_defaults]
    NEG = np.asarray(neg_ix, dtype=np.int64)
    have = set(rules)
    out, steps = {}, Counter()
    for i in cand:
        cur, base_on = tuple(rules[i]), int(on[i])
        cur_lb = float(wilson(pc[i], pc[i] + w * nc[i]))
        for _ in range(args.pr_exc_max):
            p, n = bits.masks(pad([cur], L, K))
            p, n = p[0], n[0]
            ok_ = ~np.isin(NEG, cur)
            E = NEG[ok_]
            cp = bits.P[E] & p
            con = bits.cover(cp).sum(1)
            cpc = cp.sum(1)
            cnc = LUT[bits.Nb[E] & n].sum(1, dtype=np.int64)
            lb = wilson(cpc, cpc + w * cnc)
            lb[con < args.pr_exc_keep * base_on] = -1.0
            j = int(np.argmax(lb))
            if lb[j] <= cur_lb + 1e-6:
                break
            cur, cur_lb = tuple(sorted(cur + (int(E[j]),))), float(lb[j])
            if cur not in have:
                out[cur] = i
                steps[len(cur) - len(rules[i])] += 1
    return list(out), {"defaults": int(len(cand)), "rules": len(out), "by_exceptions": dict(steps),
                       "pairs": [(tuple(rules[i]), r) for r, i in list(out.items())[:200]]}


def prune(rules, prec, lb, vpos, vneg, jac, why=None):
    """Indices of the kept rules: by lb, dropping a rule whose flagged val rows overlap a kept one's by >= jac
    (Jaccard), or that a kept rule with a subset of its atoms matches in precision (-0.01). why (--pr_trace): {index:
    None} filled with (reason, index of the kept rule, Jaccard) for the dropped ones asked for."""
    order = np.argsort(-lb, kind="stable")
    kept = []
    sizes = vpos.sum(1) + LUT[vneg].sum(1, dtype=np.int64)
    for i in order:
        if kept:
            k = np.array(kept)
            inter = (vpos[k] & vpos[i]).sum(1) + LUT[vneg[k] & vneg[i]].sum(1, dtype=np.int64)
            union = sizes[k] + sizes[i] - inter
            jj = inter / np.maximum(union, 1)
            if (jj >= jac).any():
                if why is not None and i in why:
                    b_ = int(np.argmax(jj))
                    why[i] = ("near copy (Jaccard of the val rows)", int(k[b_]), float(jj[b_]))
                continue
            ri = set(rules[i])
            sub_ = [j for j in kept if set(rules[j]) < ri and prec[j] >= prec[i] - 0.01]
            if sub_:
                if why is not None and i in why:
                    why[i] = ("a kept sub-rule is as precise", int(sub_[0]), None)
                continue
        kept.append(i)
    return kept


# ---------------------------------------------------------------- events and atom families (pure)
ATOM_RE = re.compile(r"^(!?)(.*?)(?:(>=|<|>)([0-9.]+))?(?:@(\[[0-9+-]+\)))?$")


def atom_parts(name):
    """(stem, cut, window) of an atom name: "veh.centre:tau<4@[5-10)" -> ("veh.centre:tau<", "4", "[5-10)")."""
    m = ATOM_RE.match(name)
    return m.group(1) + m.group(2) + (m.group(3) or ""), m.group(4), m.group(5)


def merged_name(atoms_names):
    """Readable name of an OR over atoms of one stem: "veh.centre:tau<{3,4}@{[0-5),[5-10)}"; several stems (an
    invented predicate of --pr_abstract, 2026-12-22): the stems' names joined by " | "."""
    by = {}
    for n in atoms_names:
        by.setdefault(atom_parts(n)[0], []).append(n)
    if len(by) > 1:
        return " | ".join(merged_name(v) for v in by.values())
    parts = [atom_parts(n) for n in atoms_names]
    stem = parts[0][0]
    cuts = sorted({c for _s, c, _w in parts if c}, key=float)
    wins = sorted({w_ if w_ else "now" for _s, _c, w_ in parts},
                  key=lambda x: -1 if x == "now" else int(re.match(r"\[(\d+)", x).group(1)))
    out = stem + ("{" + ",".join(cuts) + "}" if len(cuts) > 1 else (cuts[0] if cuts else ""))
    if wins != ["now"]:
        out += "@" + ("{" + ",".join(wins) + "}" if len(wins) > 1 else wins[0])
    return out


def lead_stats(f, onsets, active, gap, leads):
    """Per tolerance L (frames): (true episodes, false episodes, detected onsets) - an episode is true if an onset lies
    in [start, end + L], an onset is detected by an alarm in [o - L, o - 1]; and per onset detected within max(leads)
    the warning time o - (start of the alarm episode holding its last alarm before o), else None."""
    f = f & ~active
    eps = episodes(f, gap)
    on = np.asarray(onsets, dtype=np.int64)
    out = {}
    for L in leads:
        tp = sum(bool(((on >= a) & (on <= b + L)).any()) for a, b in eps)
        det = sum(bool(f[max(0, o - L):o].any()) for o in onsets)
        out[L] = (tp, len(eps) - tp, det)
    warn = []
    M = max(leads)
    for o in onsets:
        idx = np.nonzero(f[max(0, o - M):o])[0]
        if not len(idx):
            warn.append(None)
            continue
        last = max(0, o - M) + int(idx[-1])
        start = next(a for a, b in eps if a <= last <= b)
        warn.append(o - start)
    return out, warn


def episodes(f, gap):
    """Runs (start, end) of a (T,) bool, runs closer than gap frames joined."""
    idx = np.nonzero(f)[0]
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > gap)[0]
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def cand_firer(cands):
    """(2026-12-17) X -> (T, len(cands)) bool: every candidate rule of "x" literals at once, = per rule
    core & (sum of its evidence literals (form "A") / their weighted sum >= theta) (no evidence: the core)."""
    C = len(cands)
    if not C:
        return lambda X: np.zeros((len(X), 0), bool)
    ors = {}                    # (2026-12-22, --pr_abstract) "m" literals (an OR over atoms): derived columns

    def col(l):
        if l[0] == "x":
            return int(l[1])
        return -2 - ors.setdefault(tuple(sorted(int(a) for a in l[1])), len(ors))
    cands = [dict(r, core=("c", col(r["core"])), ev=[("c", col(l)) for l in r["ev"]]) for r in cands]
    L = max(len(r["ev"]) for r in cands)
    core_ = np.array([r["core"][1] for r in cands], np.int64)
    ev = np.full((C, max(L, 1)), -1, np.int64)
    W = np.zeros((C, max(L, 1)), np.float64)
    th = np.full(C, -np.inf)
    for c, r in enumerate(cands):
        for j, l in enumerate(r["ev"]):
            ev[c, j] = l[1]
            W[c, j] = 1.0 if r["form"] == "A" else float(np.asarray(r["w"])[j])
        if r["ev"]:
            th[c] = r["theta"]

    def fire(X):
        if ors:                 # the derived OR columns after X's columns; -2 - j -> X.shape[1] + j
            X = np.concatenate([X, np.stack([X[:, list(t)].any(1) for t in ors], axis=1)], axis=1)
        K = X.shape[1] - len(ors)
        core = np.where(core_ <= -2, K + (-2 - core_), core_)
        evx = np.where(ev <= -2, K + (-2 - ev), ev)
        F = X[:, core]
        if L:
            Xp = np.concatenate([X, np.zeros((len(X), 1), bool)], axis=1)
            evp = np.where(evx == -1, X.shape[1], evx)
            sc = np.einsum("tcl,cl->tc", Xp[:, evp].astype(np.float64), W)
            F = F & (sc >= th[None, :])
        return F
    return fire


def event_counts(f, onsets, active, gap, lead):
    """(true episodes, false episodes, detected onsets, onsets, at-risk frames) of one video: an episode of alarms
    (head not active) is true if an onset lies in [start, end + lead]; an onset is detected if an alarm lies in
    [onset - lead, onset - 1] (the same 2 s on both sides)."""
    f = f & ~active
    if MIN_LEAD:                    # alarms in the last MIN_LEAD frames before an onset: no warning, ignored
        f = f.copy()
        for o in onsets:
            f[max(0, o - MIN_LEAD):o] = False
    tp = fp = 0
    on = np.asarray(onsets, dtype=np.int64)
    eps = episodes(f, gap)
    for a, b in eps:
        m = (on >= a) & (on <= b + lead)
        if MAX_EARLY:               # the episode began at most MAX_EARLY frames before the onset (no "always on")
            m &= on - a <= MAX_EARLY
        if m.any():
            tp += 1
        else:
            fp += 1
    if MAX_EARLY:
        det = sum(any(a < o and b >= o - lead and o - a <= MAX_EARLY and f[max(a, o - lead):min(b, o - 1) + 1].any()
                      for a, b in eps) for o in onsets)
    else:
        det = sum(bool(f[max(0, o - lead):max(0, o - MIN_LEAD)].any()) for o in onsets)
    return tp, fp, det, len(onsets), int((~active).sum())


def window_mismatch_candidates(R, X, y, oid, names, min_onsets):
    """(--pr_window_fix) Supplementary rules of R: per conjunction of single atoms and windowed literal, the positive
    rows (y; onset ids oid) where every other literal holds and the literal's state holds now ("now" atom: no window)
    but not in the rule's window; per other window of the same state and cut that holds on >= min_onsets of those
    onsets: the rule with that window. -> [{"lits", "parent", "from", "to", "n"}] (no duplicates, none of R)."""
    pos_ix = {}
    for a, n in enumerate(names):
        if not n.startswith("!"):
            pos_ix[atom_parts(n)] = a
    have = {frozenset([r["core"]] + list(r["ev"])) for r in R}
    out, seen = [], set()
    for pi, r in enumerate(R):
        lits = [r["core"]] + list(r["ev"])
        if r.get("form") != "A" or r["theta"] < len(r["ev"]) or any(l[0] != "x" for l in lits):
            continue
        cols = [X[:, l[1]] for l in lits]
        for j, l in enumerate(lits):
            st, cut, win = atom_parts(names[l[1]])
            now = pos_ix.get((st, cut, None))
            if win is None or now is None:
                continue
            oth = y.copy()
            for k, c in enumerate(cols):
                if k != j:
                    oth &= c
            mis = oth & X[:, now] & ~cols[j]
            if not mis.any():
                continue
            for w in RANGE_NAMES:
                a2 = pos_ix.get((st, cut, w))
                if w == win or a2 is None:
                    continue
                hit = mis & X[:, a2]
                n_on = len(np.unique(oid[hit]))
                if n_on < min_onsets:
                    continue
                new = [("x", a2) if k == j else x for k, x in enumerate(lits)]
                key = frozenset(new)
                if key in have or key in seen:
                    continue
                seen.add(key)
                out.append({"lits": new, "parent": pi, "from": names[l[1]], "to": names[a2], "n": int(n_on)})
    return out


_WIN_RE = re.compile(r"@\[\d+-\d+\)")


def ctx_split(text):
    """(2026-12-19, --pr_ctx_audit) a rule text -> its top-level literals (bound groups veh.v:{...} stay whole)."""
    out, cur, d = [], "", 0
    i = 0
    while i < len(text):
        c = text[i]
        d += (c == "{") - (c == "}")
        if d == 0 and text.startswith(" & ", i):
            out.append(cur.strip())
            cur, i = "", i + 3
            continue
        cur += c
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out


def ctx_lit(lit):
    """The literal without its time windows (cut kept); None for negations and the target's / ego's own atoms."""
    if lit.startswith("!") or lit.startswith("self:") or lit.startswith("ego:") or ":" not in lit:
        return None
    return _WIN_RE.sub("", lit)


def event_detail(f, onsets, active, gap, lead):
    """(2026-12-16, --pr_viz_spec) `event_counts` per event: (detected per onset [bool], false episodes [(a, b)],
    true episodes [(a, b)]); the same rules (masking, MIN_LEAD, MAX_EARLY)."""
    f = f & ~active
    if MIN_LEAD:
        f = f.copy()
        for o in onsets:
            f[max(0, o - MIN_LEAD):o] = False
    on = np.asarray(onsets, dtype=np.int64)
    eps = episodes(f, gap)
    false_, true_ = [], []
    for a, b in eps:
        m = (on >= a) & (on <= b + lead)
        if MAX_EARLY:
            m &= on - a <= MAX_EARLY
        (true_ if m.any() else false_).append((a, b))
    if MAX_EARLY:
        det = [any(a < o and b >= o - lead and o - a <= MAX_EARLY and f[max(a, o - lead):min(b, o - 1) + 1].any()
                   for a, b in eps) for o in onsets]
    else:
        det = [bool(f[max(0, o - lead):max(0, o - MIN_LEAD)].any()) for o in onsets]
    return det, false_, true_


def pair_events(fa, fb, onsets, active, gap, lead):
    """(2026-12-10) Two rules' alarms on one video compared per EVENT, not per frame (rules with shifted windows alarm
    on different frames for the same event): rows A only / B only / both, columns (detected onsets, false episodes).
    An onset is detected as in event_counts. A false episode of one rule is shared if the other alarms within lead
    frames of it ("both" holds A's shared false episodes)."""
    def prep(f):
        f = f & ~active
        if MIN_LEAD:
            f = f.copy()
            for o in onsets:
                f[max(0, o - MIN_LEAD):o] = False
        return f
    fa, fb = prep(fa), prep(fb)
    on = np.asarray(onsets, dtype=np.int64)

    def det(f):
        eps = episodes(f, gap)
        if MAX_EARLY:
            d = [any(a < o and b >= o - lead and o - a <= MAX_EARLY and f[max(a, o - lead):min(b, o - 1) + 1].any()
                     for a, b in eps) for o in onsets]
        else:
            d = [bool(f[max(0, o - lead):max(0, o - MIN_LEAD)].any()) for o in onsets]
        return np.array(d, dtype=bool), eps

    def false_eps(eps, other):
        ex = sh = 0
        for a, b in eps:
            m = (on >= a) & (on <= b + lead)
            if MAX_EARLY:
                m &= on - a <= MAX_EARLY
            if m.any():
                continue
            if other[max(0, a - lead):b + lead + 1].any():
                sh += 1
            else:
                ex += 1
        return ex, sh
    da, ea = det(fa)
    db, eb = det(fb)
    fa_ex, fa_sh = false_eps(ea, fb)
    fb_ex, _fb_sh = false_eps(eb, fa)
    return np.array([[int((da & ~db).sum()), fa_ex], [int((db & ~da).sum()), fb_ex],
                     [int((da & db).sum()), fa_sh]], dtype=np.int64)


def rule_events(Xf, R, onsets, active, gap, lead, batch=4000):
    """Event counts of many rules on one video's frames: Xf (T, K + 1) bool with a last all-true column (the pad of
    R), R (C, L) atom indices; returns (true episodes, false episodes, detected onsets) per rule (C,) - as
    `event_counts` (alarms <= gap frames apart form one episode)."""
    T = len(Xf)
    C = len(R)
    tp, fp, det = np.zeros(C, np.int64), np.zeros(C, np.int64), np.zeros(C, np.int64)
    near = np.zeros(T, bool)                 # an onset in [t, t + lead]
    on = np.asarray(onsets, dtype=np.int64)
    for o in on:
        near[max(0, o - lead):o + 1] = True
    for b in range(0, C, batch):
        Rb = R[b:b + batch]
        f = Xf[:, Rb[:, 0]].copy()
        for j in range(1, Rb.shape[1]):
            f &= Xf[:, Rb[:, j]]
        f &= ~active[:, None]
        for o in on if MIN_LEAD else ():
            f[max(0, o - MIN_LEAD):o] = False
        cs = np.cumsum(np.r_[np.zeros((1, f.shape[1]), np.int64), f.astype(np.int64)], axis=0)
        dil = (cs[1:] - cs[np.maximum(np.arange(T) + 1 - gap, 0)]) > 0       # an alarm in [t - gap + 1, t]
        starts = dil & ~np.r_[np.zeros((1, f.shape[1]), bool), dil[:-1]]
        lab = np.cumsum(starts, axis=0) * dil                                  # run id per frame (0: none)
        n_runs = starts.sum(0)
        hit = np.where(near[:, None] & f, lab, 0)                              # alarms followed by an onset
        srt = np.sort(hit, axis=0)
        n_true = ((np.diff(srt, axis=0) > 0).sum(0) + (srt[0] > 0)).astype(np.int64)
        tp[b:b + batch] += n_true
        fp[b:b + batch] += n_runs - n_true
        for o in on:
            det[b:b + batch] += f[max(0, o - lead):max(0, o - MIN_LEAD)].any(0)
    return tp, fp, det


# ---------------------------------------------------------------- scorecards (p6c, 2026-12-06)
SC_SIZES = (4, 6, 8, 12)            # literals per card at most


def fit_card(F, y, w, M, max_pts=5):
    """A scorecard: <= M literals of F (rows, bool) with integer points in [-max_pts, max_pts]: an L1 logistic path
    (weighted rows) picks the literals (the largest C with <= M non-zero), an L2 refit on them gives the weights,
    scaled to the largest |weight| = max_pts and rounded (zero points dropped). Returns (columns, points)."""
    from sklearn.linear_model import LogisticRegression
    Ff = F.astype(np.float32)
    sw = w / w.mean()
    best = None
    for C in np.logspace(-4, 1, 26):
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=300).fit(Ff, y, sample_weight=sw)
        nz = np.nonzero(m.coef_[0])[0]
        if len(nz) > M:
            break
        best = nz
    if best is None or not len(best):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(Ff[:, best], y, sample_weight=sw)
    c = m.coef_[0]
    pts = np.round(c / max(np.abs(c).max(), 1e-9) * max_pts).astype(np.int64)
    keep = pts != 0
    return best[keep], pts[keep]


# ---------------------------------------------------------------- timing rules (p6b, 2026-12-06)
TM_LAST = (0, 5, 10, 20, 40)        # frames since R last alarmed
TM_FIRST = (5, 10, 20, 40)          # frames the corrector has been armed
TM_LAMBDAS = (0.05, 0.1, 0.2, 0.4, 0.8)   # false alarms weighed against onsets in the greedy selection


def gbm_atoms(m, cols, names, X, y, sw, top=40):
    """(2026-12-16, gap analysis: what the GBM uses that the rules do not) The atoms a fitted HistGradientBoosting
    model splits on: the split gain summed per atom (share of all gain), the number of splits, and on the train rows
    the weighted precision with the atom on (prec_on) / off (prec_off; > prec_on: the model uses its ABSENCE, which a
    rule body cannot express for most atoms) and its share of the positive rows (on_pos). None: not an HGB model."""
    if not hasattr(m, "_predictors"):
        return None
    g, n = np.zeros(len(cols)), np.zeros(len(cols), np.int64)
    try:
        for it in m._predictors:
            for p in it:
                nd = p.nodes
                s = ~nd["is_leaf"].astype(bool)
                np.add.at(g, nd["feature_idx"][s], np.maximum(nd["gain"][s], 0.0))
                np.add.at(n, nd["feature_idx"][s], 1)
    except (KeyError, ValueError, IndexError) as e:   # (another sklearn tree layout)
        print(f"[Prim] GBM atom gains unavailable: {e}", flush=True)
        return None
    tot = max(float(g.sum()), 1e-12)
    y, sw = np.asarray(y, bool), np.asarray(sw, float)
    out = []
    for i in np.argsort(-g, kind="stable")[:top]:
        if g[i] <= 0:
            break
        x = np.asarray(X[:, cols[i]], bool)
        won, woff = sw[x].sum(), sw[~x].sum()
        out.append({"atom": names[cols[i]], "gain": round(float(g[i]) / tot, 4), "splits": int(n[i]),
                    "prec_on": round(float(sw[x & y].sum() / max(won, 1e-12)), 4),
                    "prec_off": round(float(sw[~x & y].sum() / max(woff, 1e-12)), 4),
                    "on_pos": round(float(x[y].mean()) if y.any() else 0.0, 4)})
    return out


def atom_group(name):
    """The atom's group: the agent class (veh / ped / cyc / tl) or the prefix of a non-agent atom (self, ego, bk, ...)."""
    b_ = name.lstrip("!")
    return b_.split(":", 1)[0].split(".", 1)[0]


def bb_discover(model_kind, data, names, drop_ix, w, repeats=3, threads=8, former_epochs=15, seed=0):
    """(2026-12-21, direction 1 baseline: can a black box find the shortcut by itself?) Fit the observational black
    box (the GBM, or the Transformer) on the train rows exactly as the baseline is fitted, then rank the atom groups
    (agent classes veh / ped / cyc / tl and the non-agent prefixes) by grouped permutation importance on the val rows:
    the drop of the weighted val AP when the rows of all of a group's columns are permuted together (one permutation
    per repeat, the same for every column of the group). Model-agnostic, the standard post-hoc attribution a
    practitioner would use to decide which agent class to intervene on. Also the split-gain share per group (GBM)."""
    from sklearn.metrics import average_precision_score
    tr, va = data["train"], data["val"]
    ytr = np.array([k is not None for k in tr["keys"]])
    yva = np.array([k is not None for k in va["keys"]])
    sw_tr, sw_va = np.where(ytr, 1.0, w), np.where(yva, 1.0, w)
    keep = np.nonzero(tr["X"][ytr].sum(0) >= 5)[0]
    if drop_ix:
        keep = np.setdiff1d(keep, drop_ix)
    t0 = time.time()
    if model_kind == "former":
        from src.exp_roadpp.baselines.prim_former import PrimFormer
        m = PrimFormer([names[c] for c in keep], epochs=former_epochs, threads=threads)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    m.fit(tr["X"][:, keep].astype(np.uint8), ytr, sample_weight=sw_tr)
    Xv = va["X"][:, keep].astype(np.uint8)
    ap = lambda X_: float(average_precision_score(yva, m.predict_proba(X_)[:, 1], sample_weight=sw_va))
    base = ap(Xv) if yva.any() else float("nan")
    grp_cols = {}
    for i, c in enumerate(keep):
        grp_cols.setdefault(atom_group(names[c]), []).append(i)
    gain = {}
    if hasattr(m, "_predictors"):
        g_ = np.zeros(len(keep))
        for it in m._predictors:
            for p in it:
                nd = p.nodes
                s = ~nd["is_leaf"].astype(bool)
                np.add.at(g_, nd["feature_idx"][s], np.maximum(nd["gain"][s], 0.0))
        tot = max(float(g_.sum()), 1e-12)
        gain = {g: float(g_[cs].sum() / tot) for g, cs in grp_cols.items()}
    rng = np.random.default_rng(seed)
    rows = []
    for g, cs in grp_cols.items():
        drops = []
        keep_ = Xv[:, cs].copy()                # in place, restored after (no full copy of the val rows)
        for _r in range(repeats):
            Xv[:, cs] = keep_[rng.permutation(len(Xv))]
            drops.append(base - ap(Xv))
        Xv[:, cs] = keep_
        rows.append({"group": g, "agent": g in GROUPS, "atoms": len(cs), "perm_drop": float(np.mean(drops)),
                     "perm_sd": float(np.std(drops)), "gain": gain.get(g)})
    rows.sort(key=lambda r: -r["perm_drop"])
    return {"model": model_kind, "val_ap": base, "atoms": int(len(keep)), "repeats": repeats,
            "seconds": round(time.time() - t0, 1), "ranking": rows}


def tm_names(names, tm_cols, n_rules):
    """Atom names of the timing rules' binary features (the order of `tm_bool`)."""
    return ([names[c] for c in tm_cols] + [f"tm:R{j + 1}_alarmed_lately" for j in range(n_rules)]
            + [f"tm:last_alarm<={k}" for k in TM_LAST] + [f"tm:last_alarm>{k}" for k in TM_LAST]
            + [f"tm:armed_for<{k}" for k in TM_FIRST] + [f"tm:armed_for>={k}" for k in TM_FIRST] + ["tm:R_now"])


def tm_bool(X_, n_cols, n_rules):
    """The timing corrector's features (atoms, rule recency, frames since the last / first alarm, R now) -> bool."""
    last, first = X_[:, n_cols + n_rules], X_[:, n_cols + n_rules + 1]
    return np.concatenate([X_[:, :n_cols + n_rules] > 0.5,
                           np.stack([last <= k for k in TM_LAST] + [last > k for k in TM_LAST]
                                    + [first < k for k in TM_FIRST] + [first >= k for k in TM_FIRST], axis=1),
                           X_[:, -1:] > 0.5], axis=1)


def frame_ap(S, lead):
    """(2026-12-17, the user: AP as a separate, threshold-free view) Frame AP over every test frame of a system's
    per-frame scores S = [(score, onsets, active, ...)]: a frame is positive if an alarm there detects an onset (t in
    [o - lead, o - MIN_LEAD)), negative otherwise; active (masked) frames are left out. R + timing: the corrector's
    probability on armed frames, -1 elsewhere; the GBM / Transformer: its probability. None: no score / positive."""
    from sklearn.metrics import average_precision_score
    ys, ss = [], []
    for sc, o_, ac_, *_r in S or []:
        sc = np.asarray(sc, float)
        keep = ~np.asarray(ac_, bool)
        y = np.zeros(len(sc), bool)
        for o in o_:
            y[max(0, o - lead):max(0, o - MIN_LEAD)] = True
        ys.append(y[keep])
        ss.append(sc[keep])
    if not ys:
        return None
    y, sc = np.concatenate(ys), np.concatenate(ss)
    return float(average_precision_score(y, sc)) if y.any() and (~y).any() else None


def list_budgets(val_s, test_s, args, budgets=BUDGETS, n_theta=24, n_tau=40, pure=False):
    """(2026-12-17, --pr_rule_list) R + timing extended by the ranked rule list: alarms = (R + timing at theta, or R
    alone, or nothing) OR (a list rule of pooled event precision >= tau fires). Per budget the (theta, tau) with the most
    val detections at val FA/min <= budget (ties: fewer false alarms, then the strictest tau); tau = inf is R + timing
    without the list, so the list never loses on val. (2026-12-23) pure: no timing corrector (theta none / R only): the
    rules-only system, whose stated rules are sufficient by construction (C1). Inputs per video: (R + timing score, -1
    not armed; R's alarms;
    list score, -1 none; onsets; active)."""
    def acc_at(S, th, tau):
        a = [0, 0, 0, 0, 0]
        for sc, u_, sl, o_, ac_ in S:
            f = (np.zeros(len(sc), bool) if th == "none" else u_ if th == "R" else sc >= th) | (sl >= tau)
            a = [x + y for x, y in zip(a, event_counts(f, o_, ac_, args.pr_episode_gap, args.pr_event_lead))]
        return a

    def ev(a):
        return {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9)}
    v_ = np.concatenate([sc[sc >= 0] for sc, *_r in val_s]) if val_s else np.zeros(0)
    ths = ["none", "R"]
    if len(v_) and not pure:    # as timed_budgets: R + timing above its lowest armed score
        ths += [float(t) for t in np.unique(np.quantile(v_, np.linspace(0.0, 0.995, n_theta))) if t > v_.min()]
    lv = np.concatenate([sl[sl >= 0] for _s, _u, sl, *_r in val_s]) if val_s else np.zeros(0)
    if getattr(args, "pr_list_tau_log", "False") == "True" and len(lv):
        # (2026-12-19) cut candidates on -log(1 - score): a noisy-OR score saturates near 1 and rounding to 3
        # decimals merges 0.999 .. 0.99999 into two cuts; the log scale keeps them apart
        z_ = -np.log1p(-np.clip(lv, 0.0, 1.0 - 1e-9))
        zs = np.unique(np.round(z_, 2))
        if len(zs) > n_tau:
            zs = np.unique(np.quantile(zs, np.linspace(0.0, 1.0, n_tau)))
        taus = np.unique(-np.expm1(-zs))
    else:
        taus = np.unique(np.round(lv, 3)) if len(lv) else np.zeros(0)
        if len(taus) > n_tau:
            taus = np.unique(np.quantile(taus, np.linspace(0.0, 1.0, n_tau)))
    taus = [np.inf] + [float(t) for t in sorted(taus, reverse=True)]
    cv = [(th, tau, acc_at(val_s, th, tau)) for th in ths for tau in taus]
    out = []
    for B in budgets:
        best = None
        for th, tau, a in cv:
            fa = a[1] / max(a[4] / FPS / 60, 1e-9)
            if fa <= B and (best is None or (a[2], -fa, tau) > (best[2][2], -best[3], best[1])):
                best = (th, tau, a, fa)
        row = {"budget": B}
        if best is not None:
            th, tau = best[0], best[1]
            row.update(theta=th, tau=None if tau == np.inf else tau, val=ev(best[2]),
                       timed=dict(ev(acc_at(test_s, th, tau)), system="+".join(     # (2026-12-23: the real parts)
                           [x for x in ({"none": "", "R": "R"}.get(th, "R+T") if isinstance(th, str) else "R+T",
                                        "list" if tau != np.inf else "") if x]) or "none"))
        out.append(row)
    return out


def timed_budgets(val_s, test_s, gval_s, gtest_s, args, budgets=BUDGETS, cause=None, val_u=None, test_u=None):
    """R + timing corrector vs the GBM at fixed FA/min budgets (the paper protocol): per budget and system the
    threshold with the most val detections at val FA/min <= budget, then the test events at it; the GBM also with its
    test-chosen threshold (an upper bound). Scores: lists of (score per frame, onsets, active[, video]); with the
    video and `cause` also the detected onsets per brake cause (2026-12-08) at each budget's threshold.
    (2026-12-14) R + timing's candidates: the corrector's thresholds above its lowest armed score (a lower one alarms
    on every armed frame = R's alarms held 6 s, no corrector: tl100 eps 0.3 val FA <= 0.25 but test 1.12) and R alone
    (val_u / test_u: R's alarms as 1 / -1 scores; preferred on a tie). (2026-12-15) With the video in the test tuples
    also the counts per test clip at each budget's thresholds: row["timed_videos"] (R or R + timing) and
    row["gbm_val_videos"] (the GBM at its val threshold), {clip: [true ep., false ep., detected, onsets, risk frames]}.
    val_s / test_s may be empty (R empty): then the rows carry the GBM only."""
    def acc_at(S, th):
        a = [0, 0, 0, 0, 0]
        for sc, o_, ac_, *_r in S:
            a = [x + y for x, y in zip(a, event_counts(sc >= th, o_, ac_, args.pr_episode_gap, args.pr_event_lead))]
        return a

    def vids_at(S, th):         # {clip: event_counts} at th; None without the clip ids
        out = {}
        for sc, o_, ac_, *r_ in S:
            if not r_:
                return None
            out[str(r_[0])] = [int(x) for x in event_counts(sc >= th, o_, ac_, args.pr_episode_gap,
                                                             args.pr_event_lead)]
        return out

    def ev(a):
        return {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9)}

    def cz_at(S, th):           # {cause: [onsets, detected]}
        out = defaultdict(lambda: [0, 0])
        if cause is None:
            return {}
        for sc, o_, ac_, *r_ in S:
            if not r_:
                return {}
            f_ = (sc >= th) & ~np.asarray(ac_, bool)
            for o in o_:
                c = cause((r_[0], o))
                out[c][0] += 1
                out[c][1] += int(f_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
        return {c: tuple(v) for c, v in out.items()}

    def grid(S):
        v = np.concatenate([sc[sc >= 0] for sc, *_r in S]) if S else np.zeros(0)
        if not len(v):
            return np.zeros(0)
        # (2026-12-23) fine in the top 10 % too: a strict budget's threshold lies in the top 1 % of the frames, where
        # the 120 linear quantiles stepped ~0.8 % of the frames (two candidates above the 0.99 quantile); + 80
        # log-spaced tail quantiles (1 - 1e-5 .. 0.9) and the 50 largest distinct scores
        tail = np.quantile(v, 1.0 - np.logspace(-5, -1, 80))
        return np.unique(np.r_[0.0, np.quantile(v, np.linspace(0.0, 0.9995, 120)), tail, np.unique(v)[-50:]])

    def curve(S):
        return [(th, acc_at(S, th)) for th in grid(S)]

    def pick(cv, B):            # the most val detections at FA/min <= B; on a tie the fewest false alarms (2026-12-09:
        best = None             # a lower threshold with the same detections only added false alarms); on a full
        for th, a in cv:        # tie the strictest threshold (2026-12-14: val FA 0 everywhere picked the loosest one,
            fa = a[1] / max(a[4] / FPS / 60, 1e-9)              # g100 ind test FA/min 0.16 vs 0.00 at R's)
            if fa <= B and (best is None or (a[2], -fa, np.inf if th is None else th)
                            > (best[1], -best[2], np.inf if best[0] is None else best[0])):
                best = (th, a[2], fa)
        return best
    out = []
    v_ = np.concatenate([sc[sc >= 0] for sc, *_r in val_s]) if val_s else np.zeros(0)
    vmin = float(v_.min()) if len(v_) else 0.0
    cv_t = [(th, a) for th, a in curve(val_s) if th > vmin]
    if val_u:                   # R alone: one more candidate, marked by theta None; first, so it wins a full tie
        cv_t = [(None, acc_at(val_u, 0.5))] + cv_t
    cv_g = curve(gval_s) if gval_s else []
    cv_gt = curve(gtest_s) if gtest_s else []
    for B in budgets:
        row = {"budget": B}
        b_ = pick(cv_t, B)
        tv_ = None
        if b_ is not None and b_[0] is None:    # R alone chosen on val
            row["timed"] = dict(ev(acc_at(test_u, 0.5)), theta=None, system="R")
            row["timed_cause"] = cz_at(test_u, 0.5)
            tv_ = vids_at(test_u, 0.5)
        elif b_ is not None:
            row["timed"] = dict(ev(acc_at(test_s, b_[0])), theta=float(b_[0]), system="R+T")
            row["timed_cause"] = cz_at(test_s, b_[0])
            tv_ = vids_at(test_s, b_[0])
        if tv_ is not None:
            row["timed_videos"] = tv_
        b_ = pick(cv_g, B) if cv_g else None
        if b_ is not None:
            row["gbm_val"] = dict(ev(acc_at(gtest_s, b_[0])), theta=float(b_[0]))
            row["gbm_cause"] = cz_at(gtest_s, b_[0])
            gv_ = vids_at(gtest_s, b_[0])
            if gv_ is not None:
                row["gbm_val_videos"] = gv_
        b_ = pick(cv_gt, B) if cv_gt else None
        if b_ is not None:
            row["gbm_test"] = dict(ev(acc_at(gtest_s, b_[0])), theta=float(b_[0]))
        out.append(row)
    return out


def ctx_audit(ctx_c, ctx_m, ttest, ttest_u, tL, tmr, gbm_scores, rsR, rule_list, rule_text, prec_L, args):
    """(2026-12-19, --pr_ctx_audit) per audited context literal: test onsets with / without it in the detection window
    (any frame of [o - lead, o - MIN_LEAD)), false-alarm minutes with / without it (non-active frames), and per group
    the recall and FA / min of R + T + list and the baseline at their budget-1 val thresholds (false episodes by their
    first frame). A system whose recall falls where the context is absent leans on it; the baseline's gap is the
    reference (a true cause lowers both)."""
    b1L = next((r_ for r_ in tmr.get("budgets_list") or [] if r_.get("budget") == 1.0), None)
    b1G = next((r_ for r_ in tmr.get("budgets") or [] if r_.get("budget") == 1.0), None)
    thG = ((b1G or {}).get("gbm_val") or {}).get("theta")
    gsc = {str(g_[3]): g_[0] for g_ in (gbm_scores or [])}
    tau = (b1L or {}).get("tau")
    adm = [rule_text(r_) for (r_, _p), p_ in zip(rule_list, prec_L) if tau is not None and p_ >= tau]
    rtx = [rule_text(r_) for r_ in (rsR or [])]
    K = len(ctx_c)
    acc = {s_: np.zeros((K, 2, 3)) for s_ in ("L", "G")}   # [literal, without / with, (detected, false ep., frames)]
    n_on = np.zeros((K, 2), np.int64)
    for k_, ((sc_, o_, ac_, v_), su_) in enumerate(zip(ttest, ttest_u)):
        M_ = ctx_m.get(str(v_))
        if M_ is None:
            continue
        ac_ = np.asarray(ac_, bool)
        fL = None
        if b1L is not None and "theta" in b1L:
            th_ = b1L.get("theta")
            fL = (np.zeros(len(sc_), bool) if th_ in (None, "none") else su_[0] > 0 if th_ == "R" else sc_ >= th_)
            if tau is not None and k_ < len(tL):
                fL = fL | (tL[k_] >= tau)
        gs = gsc.get(str(v_))
        fG = gs >= thG if gs is not None and thG is not None else None
        win = np.array([M_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any(0) for o in o_], bool) \
            if len(o_) else np.zeros((0, K), bool)
        for o_i in range(len(o_)):
            n_on[np.arange(K), win[o_i].astype(int)] += 1
        for s_, f_ in (("L", fL), ("G", fG)):
            if f_ is None:
                continue
            det, false_, _t = event_detail(f_, o_, ac_, args.pr_episode_gap, args.pr_event_lead)
            for o_i, d_ in enumerate(det):
                acc[s_][np.arange(K), win[o_i].astype(int), 0] += bool(d_)
            for a_, _b in false_:
                acc[s_][np.arange(K), M_[a_].astype(int), 1] += 1
            nf = (~ac_).sum()
            w_ = (M_ & ~ac_[:, None]).sum(0)
            acc[s_][:, 1, 2] += w_
            acc[s_][:, 0, 2] += nf - w_
    rows = []
    for k in range(K):
        r_ = {"literal": ctx_c[k], "in_R": sum(any(ctx_lit(x) == ctx_c[k] for x in ctx_split(t)) for t in rtx),
              "in_list_b1": sum(any(ctx_lit(x) == ctx_c[k] for x in ctx_split(t)) for t in adm),
              "onsets_without": int(n_on[k, 0]), "onsets_with": int(n_on[k, 1])}
        for s_, nm in (("L", "rules"), ("G", "base")):
            for g, gn in ((0, "without"), (1, "with")):
                d_, fe_, fr_ = acc[s_][k, g]
                r_[f"{nm}_recall_{gn}"] = float(d_ / max(n_on[k, g], 1))
                r_[f"{nm}_fa_{gn}"] = float(fe_ / max(fr_ / FPS / 60, 1e-9))
                r_[f"min_{gn}"] = float(fr_ / FPS / 60)
        rows.append(r_)
    print(f"[Prim] context audit at budget 1 (recall without / with the literal in the window; rules | base):",
          flush=True)
    for r_ in rows[:15]:
        print(f"[Prim]   {r_['literal']:44s} R {r_['in_R']} list {r_['in_list_b1']:3d}  on {r_['onsets_without']:3d}/"
              f"{r_['onsets_with']:3d}  rules {r_['rules_recall_without']:.2f}/{r_['rules_recall_with']:.2f} "
              f"FA {r_['rules_fa_without']:.2f}/{r_['rules_fa_with']:.2f} | base {r_['base_recall_without']:.2f}/"
              f"{r_['base_recall_with']:.2f} FA {r_['base_fa_without']:.2f}/{r_['base_fa_with']:.2f}", flush=True)
    return {"budget": 1.0, "theta": (b1L or {}).get("theta"), "tau": tau, "base_theta": thG, "literals": rows}


def cov_diag(args, rsR, rule_list, kept_rules, mined, gbm, gbm_cols, budgets, paths, initargs, neg_src, fires,
             rule_text, n_ex=25):
    """(2026-12-18, --pr_cov_diag; diagnosis only, nothing is chosen by it) The ranked list saturates below 1 FA/min
    on several heads (TurLft: its last operating point at test FA .23): the test onsets no rule reaches. Per test
    onset, in the detection window [o - event_lead, o - MIN_LEAD) (head not active), the first stage that covers it:
      R / list      R or a list rule fires (the list's reach at its loosest cut)
      no frame      the window has no frame (the track starts at the onset) or the head is active throughout
      kept          a val-kept rule fires but is not in the list (val event precision < --pr_list_min_prec, no val
                    detection, or in too few videos)
      mined         a mined rule (>= --pr_min_onsets train onsets) fires but was dropped by the val check
      none          no mined rule fires: no rule of the search's language / support reaches it
    and per stage how many of its onsets the GBM detects at its budget-1 val threshold (its operating point at 1
    FA/min); examples (clip, onset frame, the best firing rule) for the visualisation."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    L_ = args.pr_event_lead
    fire_L = cand_firer([r_ for r_, _p in rule_list]) if rule_list else None
    list_ids = {rule_text(r_) for r_, _p in rule_list}
    kept_x = [r_ for r_ in kept_rules if all(l[0] == "x" for l in [r_["core"]] + list(r_["ev"]))
              and rule_text(r_) not in list_ids]
    fire_K = cand_firer(kept_x) if kept_x else None
    kept_ids = {rule_text(r_) for r_ in kept_rules}
    mined_x = [(r_, p_) for r_, p_ in mined if rule_text(r_) not in kept_ids]
    fms_ = [cand_firer([r_ for r_, _p in mined_x[k:k + 2000]]) for k in range(0, len(mined_x), 2000)]
    fire_M = (lambda X: np.concatenate([f_(X) for f_ in fms_], axis=1)) if fms_ else None
    thg = next((r_.get("gbm_val", {}).get("theta") for r_ in budgets if r_.get("budget") == 1.0), None)
    stage = Counter()
    gdet = Counter()
    ex_ = defaultdict(list)
    rule_hits = {"kept": Counter(), "mined": Counter()}
    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
        for vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths["test"]):
            Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
            act = np.asarray(active, bool)
            T = len(Xf)
            u = (np.logical_or.reduce([fires(r, "test", Xf, Bf) for r in rsR]) if rsR else np.zeros(T, bool)) & ~act
            FL = fire_L(Xf) & ~act[:, None] if fire_L is not None else np.zeros((T, 0), bool)
            FK = fire_K(Xf) & ~act[:, None] if fire_K is not None else np.zeros((T, 0), bool)
            FM = fire_M(Xf) & ~act[:, None] if fire_M is not None else np.zeros((T, 0), bool)
            sc = (gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1]
                  if gbm is not None and thg is not None else None)
            for o in onsets:
                lo, hi = max(0, o - L_), max(0, o - MIN_LEAD)
                rule = None
                if hi <= lo or act[lo:hi].all():
                    st = "no frame"
                elif u[lo:hi].any() or FL[lo:hi].any():
                    st = "R / list"
                elif FK[lo:hi].any():
                    st = "kept"
                    j = np.nonzero(FK[lo:hi].any(0))[0]
                    for jj in j:
                        rule_hits["kept"][rule_text(kept_x[jj])] += 1
                    rule = rule_text(kept_x[max(j, key=lambda jj: kept_x[jj].get("val_precision", 0.0))])
                elif FM[lo:hi].any():
                    st = "mined"
                    j = np.nonzero(FM[lo:hi].any(0))[0]
                    for jj in j:
                        rule_hits["mined"][rule_text(mined_x[jj][0])] += 1
                    rule = rule_text(mined_x[max(j, key=lambda jj: mined_x[jj][1])][0])
                else:
                    st = "none"
                stage[st] += 1
                g_ = None
                if sc is not None and hi > lo:
                    g_ = bool(((sc[lo:hi] >= thg) & ~act[lo:hi]).any())
                    gdet[st] += g_
                if st != "R / list" and len(ex_[st]) < n_ex:
                    ex_[st].append({"vid": str(vid), "onset": int(o), "gbm": g_, "rule": rule})
    n = sum(stage.values())
    out = {"onsets": n, "gbm_theta_b1": thg, "list_rules": len(rule_list), "kept_not_list": len(kept_x),
           "mined_not_kept": len(mined_x),
           "stages": {k: {"onsets": stage[k], "share": round(stage[k] / max(n, 1), 3),
                          "gbm_detects": gdet[k] if thg is not None else None}
                      for k in ("R / list", "no frame", "kept", "mined", "none")},
           "top_rules": {k: [{"rule": r_, "onsets": c_} for r_, c_ in v.most_common(15)] for k, v in rule_hits.items()},
           "examples": dict(ex_), "time_s": round(time.time() - t0)}
    print(f"[Prim] coverage diagnosis ({n} test onsets; list {len(rule_list)}, kept not in list {len(kept_x)}, mined "
          f"not kept {len(mined_x)}; GBM theta at budget 1 {thg}): " + "; ".join(
              f"{k} {v['onsets']} (GBM detects {v['gbm_detects']})" for k, v in out["stages"].items())
          + f"; {out['time_s']} s", flush=True)
    return out


FAITH_K = (1, 2, 3, 5, 8, 13, 21)


def faith_diag(args, rsR, fires, tm, tm_feats, tm_cols, list_score, fire_L, prec_L, list_cl, rule_list, rule_text,
               gbm, gbm_cols, tmr, paths, initargs, neg_src, names):
    """(2026-12-23, --pr_faith; C1 of the main line "faithful / grounded / verifiable"; a diagnosis, nothing is chosen
    by it) Is the explanation the decision? Per system at its val operating point of each budget in --pr_faith_budgets
    (R + T + list: theta / tau of budgets_list; the GBM: its gbm_val threshold) up to --pr_faith_n alarm decisions (the
    first frame t of an alarm episode on the test units; uniform sample, fixed seed), the system's explanation of the
    alarm and tests on it. Unit: an atom; a literal is falsified by setting its atom to the other value (its negation
    column follows); the empty scene: every atom 0. Over the window [t - H, t] for the rules (R arms the corrector
    there), at t for the GBM (it reads one frame).
      suff_null  the explanation's atoms (their values) in the empty scene raise the alarm
      suff_ctx   the same inserted into --pr_faith_ctx contexts in which the system does not alarm (test frames /
                 windows of other units): the explanation is the reason whatever else holds (share of contexts)
      comp       falsifying the explanation's atoms in the original removes the alarm
      min_comp   the fewest atoms whose falsification removes the alarm (greedy; rules: the atom of most firing rules
                 first; GBM: the largest score drop first, over the top-100 occlusion atoms; capped at --pr_faith_kmax)
    Explanations. Rules: the list rules firing at t, the fewest (largest score gain first) whose list score reaches tau
    (their literals true at t); else (an R / R + T alarm) the R rules that fired in [t - H, t] (the corrector only times
    them); `all`: every firing rule (every route). GBM: `greedy`: the fewest atoms true at t that raise the alarm in the
    empty scene (forward selection, capped; the most favourable post-hoc explanation); `loo@k`: the top k atoms of
    leave-one-out occlusion (the usual attribution). Control `rand`: random atoms of the model's vocabulary, same size.
    A list alarm's explanation is sufficient in every context by construction (a firing rule fires whatever else
    holds, and the list score only grows with more firing rules); the test measures it for the R + T alarms (the
    corrector reads the context) and for the GBM."""
    import heapq
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    H = args.pr_tm_hold
    n_al, n_ctx, k_max = args.pr_faith_n, args.pr_faith_ctx, args.pr_faith_kmax
    rng = np.random.default_rng(0)
    rows_G = {round(float(r_["budget"]), 4): r_ for r_ in tmr.get("budgets") or []}
    SYS = (("rules", "budgets_list"), ("rules_pure", "budgets_list_pure"))     # R + T + list; rules only (2026-12-23)
    rows_S = {sy: {round(float(r_["budget"]), 4): r_ for r_ in tmr.get(key) or []} for sy, key in SYS}
    ops = {}
    for B in [round(float(b), 4) for b in str(args.pr_faith_budgets).split(",") if b.strip()]:
        rG = rows_G.get(B) or {}
        ops[B] = {"thG": (rG.get("gbm_val") or {}).get("theta") if gbm is not None else None}
        for sy, _k in SYS:
            rL = rows_S[sy].get(B) or {}
            ops[B][sy] = {"theta": rL.get("theta") if rL.get("timed") else None,
                          "tau": rL.get("tau") if rL.get("timed") else None}
        if ops[B]["rules_pure"] == ops[B]["rules"]:     # the same operating point: one system, tested once
            ops[B]["rules_pure"] = {"theta": None, "tau": None, "same": True}
    is_num = lambda th: th is not None and not isinstance(th, str)
    has_R = lambda op: bool(rsR) and (op["theta"] == "R" or is_num(op["theta"]))
    has_rules = lambda op: has_R(op) or (op["tau"] is not None and fire_L is not None)
    noisy = args.pr_list_score == "noisyor" and len(list_cl) == len(prec_L)
    st = {"K0": None}
    gcol = np.asarray(gbm_cols) if gbm is not None else None

    def g_score(Xr):
        return gbm.predict_proba(Xr[:, gcol].astype(np.uint8))[:, 1]

    def lit_cols(l):            # -> [(atom, its false value)], [bound columns]
        if l[0] == "b":
            return [], [int(l[1])]
        cols = [int(l[1])] if l[0] == "x" else [int(c) for c in l[1]]
        K0 = st["K0"]
        return [(c, False) if c < K0 else (int(neg_src[c - K0]), True) for c in cols], []

    def atoms_of(r, x=None, b=None):    # a rule's atoms {atom: false value} + bound columns; with a frame (x, b) of a
        A, J = {}, set()                # firing "A" rule only its literals true there (enough to fire)
        at_t = x is not None and r.get("form") == "A"
        for l in [r["core"]] + list(r["ev"]):
            if l[0] == "b":
                if not at_t or b[int(l[1])]:
                    J.add(int(l[1]))
                continue
            cols = [int(l[1])] if l[0] == "x" else [int(c) for c in l[1]]
            for c in cols:
                if at_t and not x[c]:
                    continue
                a_, fv = lit_cols(("x", c))[0][0]
                A.setdefault(a_, fv)
        return A, J

    def atoms_R(j, Xw, Bw, F):  # an R rule's atoms over its firing frames in a window (literals true there)
        return union(*[atoms_of(rsR[j], Xw[f], Bw[f]) for f in np.nonzero(F[:, j])[0]])

    def fix_neg(Xb, A):
        nc = st["negcol"][A]
        m = nc >= 0
        if m.any():
            Xb[:, nc[m]] = ~Xb[:, A[m]]

    def keep(base, baseB, orig, origB, E):  # base with E's atoms / bound columns as in orig
        A, J = np.fromiter(E[0], np.int64, len(E[0])), sorted(E[1])
        Xn, Bn = base.copy(), baseB.copy()
        if len(A):
            Xn[:, A] = orig[:, A]
            fix_neg(Xn, A)
        if J:
            Bn[:, J] = origB[:, J]
        return Xn, Bn

    def falsify(orig, origB, E):
        A = np.fromiter(E[0], np.int64, len(E[0]))
        Xn, Bn = orig.copy(), origB.copy()
        if len(A):
            Xn[:, A] = np.array([E[0][a] for a in A], bool)[None, :]
            fix_neg(Xn, A)
        if E[1]:
            Bn[:, sorted(E[1])] = False
        return Xn, Bn

    def union(*Es):
        A, J = {}, set()
        for a_, j_ in Es:
            for k, v in a_.items():
                A.setdefault(k, v)
            J |= set(j_)
        return A, J

    def subset_score(Js):       # the list score of these list rules alone (monotone in the set)
        if not Js:
            return -1.0
        if noisy:
            best = {}
            for j in Js:
                c = int(list_cl[j])
                best[c] = max(best.get(c, 0.0), float(prec_L[j]))
            return 1.0 - float(np.prod([1.0 - p for p in best.values()]))
        return float(max(prec_L[j] for j in Js))

    def r_fire(Xw, Bw, aw):     # (H + 1, R) firing of the R rules in a window, head-active frames masked
        return np.stack([fires(r, "test", Xw, Bw) for r in rsR], 1) & ~aw[:, None]

    def rules_dec(vs, op, route=None):  # decisions at the window's last frame; vs: [(Xw, Bw, aw, u_pre, pre_len)]
        d = np.zeros(len(vs), bool)
        if route != "R" and op["tau"] is not None and fire_L is not None and vs:
            d |= list_score(np.stack([v[0][-1] for v in vs])) >= op["tau"]
        if route != "list" and has_R(op):
            rows, idx = [], []
            for i, (Xw, Bw, aw, up, pl) in enumerate(vs):
                F = r_fire(Xw, Bw, aw)
                uw = F.any(1)
                if op["theta"] == "R":
                    d[i] |= bool(uw[-1])
                    continue
                cs = np.r_[0, np.cumsum(np.r_[up, uw])]
                i_ = np.arange(H + 1)
                arm = ((cs[i_ + H + 1] - cs[i_]) > 0) & ~aw
                if not arm[-1]:
                    continue
                j = H
                while j > 0 and arm[j - 1]:
                    j -= 1
                first = H + pl if (j == 0 and pl) else H - j
                last = H - int(np.nonzero(uw)[0][-1])
                rows.append(np.r_[Xw[-1, tm_cols].astype(np.float32), F.any(0).astype(np.float32),
                                  np.float32(last), np.float32(first), np.float32(uw[-1])])
                idx.append(i)
            if rows:
                d[np.array(idx)] |= tm.predict_proba(np.stack(rows).astype(np.float32))[:, 1] >= op["theta"]
        return d & np.array([not v[2][-1] for v in vs], bool)

    def push(heap, make, cap):  # uniform sample without replacement: keep the cap smallest random keys (the item
        k = float(rng.random())  # is built only when kept)
        if len(heap) < cap:
            item = make()
            heapq.heappush(heap, (-k, id(item), item))
        elif -heap[0][0] > k:
            item = make()
            heapq.heapreplace(heap, (-k, id(item), item))

    S_R = {(sy, B): [] for B in ops for sy, _k in SYS}  # alarms: (vid, t, true, block)
    S_G = {B: [] for B in ops}
    C_R = {(sy, B): [] for B in ops for sy, _k in SYS}  # contexts: block / frame
    C_G = {B: [] for B in ops}
    voc = {}                        # the rule model's vocabulary (atoms), the random control
    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
        for vid, Xr, Bf, onsets, active in fmap(ex, process_full, paths["test"]):
            if st["K0"] is None:
                K0 = st["K0"] = Xr.shape[1]
                Kf = K0 + len(neg_src)
                st["negcol"] = np.full(K0, -1, np.int64)
                st["negcol"][np.asarray(neg_src, np.int64)] = K0 + np.arange(len(neg_src))
                st["nullX"] = np.zeros((H + 1, Kf), bool)
                st["nullX"][:, K0:] = True
                st["nb"] = Bf.shape[1]
                for r in list(rsR) + [r_ for r_, _p in rule_list]:
                    voc.update(atoms_of(r)[0])
                st["gatoms"] = (np.unique([c if c < K0 else int(neg_src[c - K0]) for c in gcol])
                                if gcol is not None else np.zeros(0, np.int64))
            K0 = st["K0"]
            Xf = np.concatenate([Xr, ~Xr[:, neg_src]], axis=1)
            act = np.asarray(active, bool)
            T = len(Xf)
            nullB = np.zeros((H + 1, Bf.shape[1]), bool)
            u = armed = pT = run_len = None
            if rsR and any(has_R(op[sy]) for op in ops.values() for sy, _k in SYS):
                armed, X_, _y, u = tm_feats(Xf, Bf, act, onsets)
                pT = np.zeros(T)
                if tm is not None and armed.any():
                    pT[armed] = tm.predict_proba(X_[armed])[:, 1]
                ix_ = np.arange(T)
                rs_ = np.maximum.accumulate(np.where(armed & ~np.r_[False, armed[:-1]], ix_, -1))
                run_len = np.where(armed, ix_ - rs_ + 1, 0)
            sl = list_score(Xf) if fire_L is not None else None
            gs = g_score(Xf) if gbm is not None else None

            def block(t):           # the window [t - H, t] (padded: empty, head active) + R's state before it
                lo = t - H
                pad = max(0, -lo)
                Xw = np.concatenate([st["nullX"][:pad], Xf[max(lo, 0):t + 1]])
                Bw = np.concatenate([nullB[:pad], Bf[max(lo, 0):t + 1]])
                aw = np.r_[np.ones(pad, bool), act[max(lo, 0):t + 1]]
                up = np.zeros(H, bool)
                pl = 0
                if u is not None:
                    a0 = t - 2 * H
                    seg = u[max(a0, 0):max(lo, 0)]
                    up[H - len(seg):] = seg
                    pl = int(run_len[lo - 1]) if lo - 1 >= 0 else 0
                return Xw, Bw, aw, up, pl
            for B, opB in ops.items():
                for sy, _k in SYS:
                    op = opB[sy]
                    if not has_rules(op):
                        continue
                    fR = np.zeros(T, bool)
                    if op["theta"] == "R":
                        fR |= u
                    elif is_num(op["theta"]):
                        fR |= armed & (pT >= op["theta"])
                    if op["tau"] is not None and sl is not None:
                        fR |= sl >= op["tau"]
                    fR &= ~act
                    _d, fe_, te_ = event_detail(fR, onsets, act, args.pr_episode_gap, args.pr_event_lead)
                    for (a, _b), tr in [(e, False) for e in fe_] + [(e, True) for e in te_]:
                        push(S_R[(sy, B)], lambda a=a, tr=tr: (str(vid), int(a), tr, block(int(a))), n_al)
                    cand = np.nonzero(~fR & ~act)[0]
                    for t in rng.choice(cand, min(2, len(cand)), replace=False) if len(cand) else []:
                        push(C_R[(sy, B)], lambda t=t: block(int(t)), 2 * n_ctx)
                op = opB
                if op["thG"] is not None and gs is not None:
                    fG = (gs >= op["thG"]) & ~act
                    _d, fe_, te_ = event_detail(fG, onsets, act, args.pr_episode_gap, args.pr_event_lead)
                    for (a, _b), tr in [(e, False) for e in fe_] + [(e, True) for e in te_]:
                        push(S_G[B], lambda a=a, tr=tr: (str(vid), int(a), tr, Xf[int(a)].copy()), n_al)
                    cand = np.nonzero(~fG & ~act)[0]
                    for t in rng.choice(cand, min(2, len(cand)), replace=False) if len(cand) else []:
                        push(C_G[B], lambda t=t: Xf[int(t)].copy(), 2 * n_ctx)
    if st["K0"] is None:
        return {"error": "no test unit"}
    voc_a = np.array(sorted(voc), np.int64)

    def stats(v):
        v = [x for x in v if x is not None]
        return ({"n": len(v), "mean": round(float(np.mean(v)), 2), "median": float(np.median(v)),
                 "p90": float(np.quantile(v, 0.9))} if v else {"n": 0})

    def mean(v):
        v = [float(x) for x in v if x is not None]
        return round(float(np.mean(v)), 3) if v else None

    out = {"H": H, "n_alarms": n_al, "n_ctx": n_ctx, "k_max": k_max, "list_score": args.pr_list_score, "budgets": {}}

    def rules_report(sy, op, B):    # the tests of one rules system at one budget (contexts: the window's atoms of
        # another unit, the alarm's own head-active mask - the mask is the target's state, not an atom)
        al = [it for _k, _i, it in S_R[(sy, B)]]
        ctx = [c for _k, _i, c in sorted(C_R[(sy, B)], key=lambda e_: e_[0])][1::2]    # the held-out half
        if al:
            recs, ex_r, mm = [], [], 0
            for vid, t, tr, (Xw, Bw, aw, up, pl) in al:
                v0 = (Xw, Bw, aw, up, pl)
                if not rules_dec([v0], op)[0]:
                    mm += 1             # the window recomputation does not reproduce the alarm (should not happen)
                    continue
                on_list = op["tau"] is not None and fire_L is not None and bool(rules_dec([v0], op, "list")[0])
                on_R = has_R(op) and bool(rules_dec([v0], op, "R")[0])
                FLt = np.nonzero(fire_L(Xw[-1:])[0])[0] if fire_L is not None else np.zeros(0, np.int64)
                F0 = r_fire(Xw, Bw, aw) if rsR else np.zeros((len(Xw), 0), bool)
                FR = np.nonzero(F0.any(0))[0]
                if on_list:             # the fewest list rules whose score reaches tau, largest gain first
                    Js, left = [], list(FLt)
                    while left and subset_score(Js) < op["tau"]:
                        j = max(left, key=lambda j_: (subset_score(Js + [j_]),
                                                      -len(atoms_of(rule_list[j_][0], Xw[-1], Bw[-1])[0])))
                        Js.append(j)
                        left.remove(j)
                    E = union(*[atoms_of(rule_list[j][0], Xw[-1], Bw[-1]) for j in Js])
                    why = [rule_text(rule_list[j][0]) for j in Js]
                    route = "list"
                elif op["theta"] == "R":    # R alone: one rule firing at t suffices, the smallest
                    Ej = [(atoms_of(rsR[j], Xw[-1], Bw[-1]), j) for j in np.nonzero(F0[-1])[0]]
                    E, j = min(Ej, key=lambda e_: len(e_[0][0]) + len(e_[0][1]))
                    why = [rule_text(rsR[j])]
                    route = "R"
                else:                       # R + T: the R rules that armed the corrector in [t - H, t]
                    E = union(*[atoms_R(j, Xw, Bw, F0) for j in FR])
                    why = [rule_text(rsR[j]) for j in FR]
                    route = "R+T"
                E_all = union(*([atoms_of(rule_list[j][0], Xw[-1], Bw[-1]) for j in FLt] +
                                [atoms_R(j, Xw, Bw, F0) for j in FR]))
                n_E = len(E[0]) + len(E[1])
                rec = {"true": tr, "route": route, "both": bool(on_list and on_R), "size": n_E, "rules": len(why),
                       "size_all": len(E_all[0]) + len(E_all[1])}
                up0 = np.zeros_like(up)     # the empty scene: no R alarm before the window either
                rec["suff_null"] = bool(rules_dec([keep(st["nullX"], np.zeros_like(Bw), Xw, Bw, E) + (aw, up0, 0)],
                                                  op)[0])
                if ctx:
                    rec["suff_ctx"] = float(rules_dec([keep(c[0], c[1], Xw, Bw, E) + (aw,) + c[3:] for c in ctx],
                                                      op).mean())
                rec["comp"] = not rules_dec([falsify(Xw, Bw, E) + (aw, up, pl)], op)[0]
                rec["comp_all"] = not rules_dec([falsify(Xw, Bw, E_all) + (aw, up, pl)], op)[0]
                cur, D = (Xw, Bw), ({}, set())          # greedy minimal deletion
                for _s in range(k_max):
                    if not rules_dec([cur + (aw, up, pl)], op)[0]:
                        break
                    cnt = Counter()
                    fv_ = {}
                    for j in (np.nonzero(fire_L(cur[0][-1:])[0])[0] if fire_L is not None else []):
                        a_, j_ = atoms_of(rule_list[j][0], cur[0][-1], cur[1][-1])
                        cnt.update(("a", k) for k in a_ if k not in D[0])
                        cnt.update(("b", k) for k in j_ if k not in D[1])
                        fv_.update({k: v for k, v in a_.items()})
                    if rsR:
                        Fc = r_fire(cur[0], cur[1], aw)
                        for j in np.nonzero(Fc.any(0))[0]:
                            a_, j_ = atoms_R(j, cur[0], cur[1], Fc)
                            cnt.update(("a", k) for k in a_ if k not in D[0])
                            cnt.update(("b", k) for k in j_ if k not in D[1])
                            fv_.update({k: v for k, v in a_.items() if k not in fv_})
                    if not cnt:
                        break
                    kind, k = cnt.most_common(1)[0][0]
                    step = ({k: fv_[k]}, set()) if kind == "a" else ({}, {k})
                    D = union(D, step)
                    cur = falsify(cur[0], cur[1], step)
                rec["min_comp"] = (len(D[0]) + len(D[1])) if not rules_dec([cur + (aw, up, pl)], op)[0] else None
                if len(voc_a) and n_E:  # control: random atoms of the rules' vocabulary, the same size
                    R_ = rng.choice(voc_a, min(n_E, len(voc_a)), replace=False)
                    Er = ({int(a): not bool(Xw[-1, a]) for a in R_}, set())
                    rec["rand_suff_null"] = bool(rules_dec([keep(st["nullX"], np.zeros_like(Bw), Xw, Bw, Er)
                                                            + (aw, up0, 0)], op)[0])
                    rec["rand_comp"] = not rules_dec([falsify(Xw, Bw, Er) + (aw, up, pl)], op)[0]
                    if ctx:
                        rec["rand_suff_ctx"] = float(rules_dec([keep(c[0], c[1], Xw, Bw, Er) + (aw,) + c[3:]
                                                                for c in ctx], op).mean())
                recs.append(rec)
                if len(ex_r) < 8:
                    ex_r.append({"vid": vid, "t": t, "true": tr, "route": route, "rules": why[:4],
                                 "atoms": [names[a] for a in list(E[0])[:12]]})
            agg = lambda rs: {"alarms": len(rs), "true": sum(r["true"] for r in rs),
                              "size": stats([r["size"] for r in rs]), "rules": mean([r["rules"] for r in rs]),
                              **{k: mean([r.get(k) for r in rs]) for k in ("suff_null", "suff_ctx", "comp", "comp_all",
                                                                           "rand_suff_null", "rand_suff_ctx",
                                                                           "rand_comp")},
                              "size_all": stats([r["size_all"] for r in rs]),
                              "min_comp": stats([r["min_comp"] for r in rs]),
                              "min_comp_fail": mean([r["min_comp"] is None for r in rs])}
            return dict(agg(recs), mismatch=mm, route=dict(Counter(r["route"] for r in recs)),
                                both=sum(r["both"] for r in recs),
                                by_route={k: agg([r for r in recs if r["route"] == k])
                                          for k in sorted({r["route"] for r in recs})},
                                by_true={str(k): agg([r for r in recs if r["true"] == k]) for k in (True, False)},
                                examples=ex_r)
        return None

    for B, op in ops.items():
        res = {"thG": op["thG"]}
        for sy, _k in SYS:
            res[sy + "_op"] = {"theta": op[sy]["theta"], "tau": op[sy]["tau"]}
            res[sy] = ({"same_as": "rules"} if op[sy].get("same") else rules_report(sy, op[sy], B))
        # ---- GBM
        alg = [it for _k, _i, it in S_G[B]]
        cg_ = [c for _k, _i, c in sorted(C_G[B], key=lambda e_: e_[0])]
        ctxg = np.stack(cg_[1::2]) if len(cg_) >= 2 else None          # held out: every suff_ctx
        ctxf = np.stack(cg_[0::2]) if len(cg_) >= 2 else None          # fit: the anchor
        if alg:
            GA = st["gatoms"]
            negc = st["negcol"]
            null1 = st["nullX"][:1]
            thG = op["thG"]

            def setv(Xr, A, vals):  # rows of Xr with the atoms A at vals (broadcast), negation columns kept
                A = np.asarray(A, np.int64)
                Xr[:, A] = vals
                fix_neg(Xr, A)
                return Xr
            recs, ex_g = [], []
            s_null = float(g_score(null1)[0])
            for vid, t, tr, x in alg:
                x1 = x[None, :]
                s0 = float(g_score(x1)[0])
                # leave-one-out occlusion over the GBM's atoms
                XL = np.repeat(x1, len(GA), 0)
                XL[np.arange(len(GA)), GA] = ~x[GA]
                nc = negc[GA]
                m = nc >= 0
                XL[np.nonzero(m)[0], nc[m]] = ~XL[np.nonzero(m)[0], GA[m]]
                drop = s0 - g_score(XL)
                rank = GA[np.argsort(-drop, kind="stable")]
                # greedy forward: the fewest atoms true at t that raise the alarm in the empty scene
                pres = [int(a) for a in GA if x[a]]
                cur, kept, s_ = null1.copy(), [], s_null
                while s_ < thG and len(kept) < k_max and pres:
                    Xc = np.repeat(cur, len(pres), 0)
                    Xc[np.arange(len(pres)), pres] = True
                    ncp = negc[np.asarray(pres)]
                    mp = ncp >= 0
                    Xc[np.nonzero(mp)[0], ncp[mp]] = False
                    sc_ = g_score(Xc)
                    b_ = int(np.argmax(sc_))
                    kept.append(pres.pop(b_))
                    cur, s_ = Xc[b_:b_ + 1].copy(), float(sc_[b_])
                ok_f = s_ >= thG
                rec = {"true": tr, "score": s0, "null_alarm": s_null >= thG, "size": len(kept) if ok_f else None}
                Ek = np.asarray(kept, np.int64)
                if ok_f:
                    rec["comp"] = bool(g_score(setv(x1.copy(), Ek, ~x[Ek]))[0] < thG) if len(Ek) else False
                    if ctxg is not None:
                        rec["suff_ctx"] = float((g_score(setv(ctxg.copy(), Ek, x[Ek])) >= thG).mean()) if len(Ek) \
                            else float((g_score(ctxg) >= thG).mean())
                # greedy backward: the fewest atoms whose falsification removes the alarm
                cand = [int(a) for a in rank[:100]]
                cur, D, s_ = x1.copy(), [], s0
                while s_ >= thG and len(D) < k_max and cand:
                    Xc = np.repeat(cur, len(cand), 0)
                    ca = np.asarray(cand)
                    Xc[np.arange(len(cand)), ca] = ~x[ca]
                    ncc = negc[ca]
                    mc = ncc >= 0
                    Xc[np.nonzero(mc)[0], ncc[mc]] = ~Xc[np.nonzero(mc)[0], ca[mc]]
                    sc_ = g_score(Xc)
                    b_ = int(np.argmin(sc_))
                    D.append(cand.pop(b_))
                    cur, s_ = Xc[b_:b_ + 1].copy(), float(sc_[b_])
                rec["min_comp"] = len(D) if s_ < thG else None
                if ctxf is not None:    # anchor (as Anchors, Ribeiro et al. 2018): the fewest literals (atoms at their
                    cand = [int(a) for a in rank[:60] if drop[np.searchsorted(GA, a)] > 0]  # values at t) that raise
                    curf, kept_a = ctxf.copy(), []      # the alarm in >= 95 % of the fit contexts; forward selection
                    pr_ = float((g_score(curf) >= thG).mean())  # over the 60 atoms of the largest occlusion drop
                    nf = len(curf)
                    while pr_ < 0.95 and len(kept_a) < k_max and cand:
                        ca = np.asarray(cand)
                        Xc = np.repeat(curf[None], len(ca), 0)          # (cand, fit contexts, atoms)
                        Xc[np.arange(len(ca)), :, ca] = x[ca][:, None]
                        ncc = negc[ca]
                        for i_ in np.nonzero(ncc >= 0)[0]:
                            Xc[i_, :, ncc[i_]] = ~Xc[i_, :, ca[i_]]
                        sc_ = g_score(Xc.reshape(-1, Xc.shape[2])).reshape(len(ca), nf)
                        b_ = int(np.lexsort((-sc_.mean(1), -(sc_ >= thG).mean(1)))[0])
                        kept_a.append(cand.pop(b_))
                        curf, pr_ = Xc[b_], float((sc_[b_] >= thG).mean())
                    Ea = np.asarray(kept_a, np.int64)
                    rec["anchor_size"] = len(kept_a) if pr_ >= 0.95 else None
                    rec["anchor_fit"] = pr_
                    rec["anchor_neg"] = int(sum(not x[a] for a in kept_a))      # literals "atom absent"
                    if len(Ea):
                        rec["anchor_suff_ctx"] = float((g_score(setv(ctxg.copy(), Ea, x[Ea])) >= thG).mean())
                        rec["anchor_suff_null"] = bool(g_score(setv(null1.copy(), Ea, x[Ea]))[0] >= thG)
                        rec["anchor_comp"] = bool(g_score(setv(x1.copy(), Ea, ~x[Ea]))[0] < thG)
                for k in FAITH_K:       # the usual attribution: top k of the occlusion
                    tk = rank[:k]
                    rec[f"loo{k}_comp"] = bool(g_score(setv(x1.copy(), tk, ~x[tk]))[0] < thG)
                    rec[f"loo{k}_suff_null"] = bool(g_score(setv(null1.copy(), tk, x[tk]))[0] >= thG)
                    if ctxg is not None:
                        rec[f"loo{k}_suff_ctx"] = float((g_score(setv(ctxg.copy(), tk, x[tk])) >= thG).mean())
                n_r = len(kept) if ok_f and kept else min(k_max, len(GA))
                Rg = rng.choice(GA, min(max(n_r, 1), len(GA)), replace=False)
                rec["rand_comp"] = bool(g_score(setv(x1.copy(), Rg, ~x[Rg]))[0] < thG)
                rec["rand_suff_null"] = bool(g_score(setv(null1.copy(), Rg, x[Rg]))[0] >= thG)
                if ctxg is not None:
                    rec["rand_suff_ctx"] = float((g_score(setv(ctxg.copy(), Rg, x[Rg])) >= thG).mean())
                recs.append(rec)
                if len(ex_g) < 8:
                    ex_g.append({"vid": vid, "t": t, "true": tr, "greedy": [names[a] for a in kept],
                                 "anchor": [("" if x[a] else "!") + names[a] for a in (kept_a if ctxf is not None else [])],
                                 "loo5": [names[int(a)] + ("" if x[a] else " (absent)") for a in rank[:5]]})
            keys_g = (["comp", "suff_ctx", "rand_comp", "rand_suff_null", "rand_suff_ctx", "anchor_fit", "anchor_neg",
                       "anchor_suff_ctx", "anchor_suff_null", "anchor_comp"]
                      + [f"loo{k}_{m_}" for k in FAITH_K for m_ in ("comp", "suff_null", "suff_ctx")])
            aggg = lambda rs: {"alarms": len(rs), "true": sum(r["true"] for r in rs),
                               "size": stats([r["size"] for r in rs]), "size_fail": mean([r["size"] is None for r in rs]),
                               "anchor_size": stats([r.get("anchor_size") for r in rs]),
                               "anchor_fail": mean([r.get("anchor_size") is None for r in rs if "anchor_fit" in r]),
                               "min_comp": stats([r["min_comp"] for r in rs]),
                               "min_comp_fail": mean([r["min_comp"] is None for r in rs]),
                               **{k: mean([r.get(k) for r in rs]) for k in keys_g}}
            res["gbm"] = dict(aggg(recs), null_alarm=bool(s_null >= thG), atoms=int(len(GA)),
                              by_true={str(k): aggg([r for r in recs if r["true"] == k]) for k in (True, False)},
                              examples=ex_g)
        out["budgets"][str(B)] = res
        r_, g_, q_ = res.get("rules") or {}, res.get("gbm") or {}, res.get("rules_pure") or {}
        print(f"[Prim] faithfulness at budget {B:g}: rules {r_.get('alarms')} alarms (routes {r_.get('route')}), "
              f"size {(r_.get('size') or {}).get('median')}, suff_null {r_.get('suff_null')}, suff_ctx "
              f"{r_.get('suff_ctx')}, comp {r_.get('comp')} (all {r_.get('comp_all')}), min deletion "
              f"{(r_.get('min_comp') or {}).get('median')}; rules only "
              f"{'= rules' if q_.get('same_as') else str(q_.get('alarms')) + ' alarms, suff_ctx ' + str(q_.get('suff_ctx'))}"
              f"; GBM {g_.get('alarms')} alarms, greedy size "
              f"{(g_.get('size') or {}).get('median')} (fail {g_.get('size_fail')}), suff_ctx {g_.get('suff_ctx')}, "
              f"comp {g_.get('comp')}, min deletion {(g_.get('min_comp') or {}).get('median')}; anchor size "
              f"{(g_.get('anchor_size') or {}).get('median')} (fail {g_.get('anchor_fail')}), suff_ctx "
              f"{g_.get('anchor_suff_ctx')}, comp {g_.get('anchor_comp')}; loo5 comp "
              f"{g_.get('loo5_comp')} / suff_ctx {g_.get('loo5_suff_ctx')}", flush=True)
    out["time_s"] = round(time.time() - t0)
    return out


def _paired_ci(a, b, boot=2000, seed=0):
    """mean(a - b) of two paired score lists (0 / 1 or fractional hits) and its 95 % bootstrap interval (events
    resampled); None without events."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a):
        return None
    d = a - b
    m = d[np.random.default_rng(seed).integers(0, len(d), (boot, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def why_diag(args, rsR, fires, list_score, fire_L, prec_L, list_cl, rule_list, rule_text, gbm, gbm_cols, tmr, paths,
             initargs, neg_src, dataset, drop_ix=()):
    """(2026-12-23, --pr_why; C2 of the main line "faithful / grounded / verifiable"; a diagnosis, nothing is chosen by
    it) Does the system's explanation name the object that caused the event? SUMO only (the causes are known): the why
    dataset of the source videos (`synth/sumo/run.py --why_from`, meta/why_events.json) lists per ego brake (AV-Brake
    onset of a test video) the candidate objects (the lead, a junction vehicle, pedestrians, the scripted vehicles, the
    red light) and two truths: `injected` (the agents whose injected rule fired toward the brake, R1 pedestrian / R3
    lead; exact, several allowed) and `butfor` (the brake is gone in the re-simulation without the object; noisier: the
    removal also shifts timing). Attribution, the same for both reasoners (the component swap: the rules-only system of
    budgets_list_pure vs the GBM at its val threshold, the same atoms, the rest of the system unchanged): each candidate
    taken out of the input (`why_edit`: its boxes deleted from the whole video, every atom recomputed; the red light:
    the signal head's boxes, the object - the perception-only language has no colour), the alarms in the detection
    window [o - lead, o - min lead) compared.
      strict          (2026-12-23, the main C2 measure: the system-level but-for) per budget, the single-cause events
                      the system detects: nec = removing the cause leaves no alarm in the window; spec = removing another
                      candidate keeps it; top1 = the candidates whose removal leaves no alarm, |G & cause| / |G| (0 if
                      none); random = 1 / candidates on the same events
      decision level  per budget, the events the system detects: the blamed object = the candidate whose removal
                      removes the most alarm frames (ties: the larger score drop over them); none removes any or lowers
                      the score: no object blamed (a miss) - graded: rewards any small dependence (a GBM's P moves
                      with every object; with 1-2 candidates per event a free hit)
      score level     every event (the old why_eval protocol): the largest drop of the window's mean score (rules: R's
                      alarms 2, else the list score; the GBM: P)
      explanation     (rules, decision level) per alarm frame its rules (R's firing rules; else the fewest list rules,
                      most precise first, reaching tau) and per rule the candidates whose removal stops it there; per
                      event the share of its alarm frames whose explanation has a rule stopped by a cause
    Ties among the top candidates count fractionally (|top & causes| / |top|); with several causes a hit is any of them.
    Baselines: the lead first (else the nearest), the nearest (world, 1 s before the onset), random (1 / candidates)."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    L = args.pr_event_lead
    wpath = Path(args.pr_why)
    if wpath.suffix != ".json":
        wpath = Path(dataset).parent / args.pr_why / "meta" / "why_events.json"
    why = json.loads(wpath.read_text())
    if args.pr_head != "AV-Brake":
        print(f"[Prim] C2 why: the why events are AV-Brake onsets, the head is {args.pr_head}", flush=True)
    test_v = {Path(p_).name[:-len("_gt.json")]: p_ for p_ in paths["test"]}
    evs, skip = [], Counter()
    for e in why.get("events") or []:
        if e.get("status") != "ok":
            skip["status"] += 1
            continue
        if e["vid"] not in test_v:
            skip["not_test"] += 1
            continue
        o = int(e["t_brake"]) - 1               # the brake onset: 1-based -> 0-based frame (head_onsets)
        if o - L < 0:
            skip["early"] += 1
            continue
        cands = {str(c["id"]): c["kind"] for c in e.get("candidates") or []}
        inj = set()
        for i in e.get("injected") or []:       # a body agent outside the candidates joins them
            inj.add(str(i["body_agent"]))
            cands.setdefault(str(i["body_agent"]), WHY_KINDS.get(i.get("rule"), "other"))
        bf = ({str(c["id"]) for c in e.get("candidates") or [] if c.get("cause")}
              if e.get("label") in ("single", "several") else set())
        if not (inj or bf):
            skip["no_cause"] += 1
            continue
        evs.append({"vid": e["vid"], "o": o, "cands": cands, "truth": {"injected": inj, "butfor": bf}})
    if args.pr_why_max > 0:
        evs = evs[:args.pr_why_max]
    out = {"file": str(wpath), "events": len(evs), "lead": L, "min_lead": MIN_LEAD, "tl_edit": "drop_tl"}
    if not evs:
        out["skipped"] = dict(skip)
        print(f"[Prim] C2 why: no events of {wpath} in the test videos ({dict(skip)})", flush=True)
        return out
    rows_G = {round(float(r_["budget"]), 4): r_ for r_ in tmr.get("budgets") or []}
    rows_P = {round(float(r_["budget"]), 4): r_ for r_ in tmr.get("budgets_list_pure") or []}
    ops = {}
    for B in [round(float(b), 4) for b in str(args.pr_why_budgets).split(",") if b.strip()]:
        rP = rows_P.get(B) or {}
        th, tau = (rP.get("theta"), rP.get("tau")) if rP.get("timed") else (None, None)
        ops[B] = {"useR": th == "R" and bool(rsR), "tau": tau if fire_L is not None else None,
                  "system": (rP.get("timed") or {}).get("system"),
                  "thG": ((rows_G.get(B) or {}).get("gbm_val") or {}).get("theta") if gbm is not None else None}
    out["ops"] = {str(B): op for B, op in ops.items()}
    SYSS = ("rules", "gbm") if gbm is not None else ("rules",)
    has = lambda sy, op: (op["thG"] is not None) if sy == "gbm" else (op["useR"] or op["tau"] is not None)
    gcol = np.asarray(gbm_cols) if gbm is not None else None
    noisy = len(list_cl) == len(prec_L)
    by_vid = defaultdict(list)
    for e in evs:
        by_vid[e["vid"]].append(e)
    jobs, lo_of = [], {}
    for vid, es in sorted(by_vid.items()):
        kinds = {}
        for e in es:
            kinds.update(e["cands"])
        lo_of[vid] = lo = max(0, min(e["o"] for e in es) - L)
        edits = [(k, ("drop_tl", None) if kinds[k] == "red_light" else ("drop", f"{vid}-{k}")) for k in sorted(kinds)]
        dreq = {}
        for e in es:
            dreq.setdefault(max(0, e["o"] - 10), set()).update(e["cands"].items())
        jobs.append((test_v[vid], lo, max(e["o"] for e in es), edits,
                     str(Path(dataset) / "meta" / "world" / f"{vid}.json.gz"), {f: sorted(r) for f, r in dreq.items()}))

    def scores(X, Bw, act):     # the per-frame firing / scores of one variant (alarms masked on head-active frames)
        Xf = np.concatenate([X, ~X[:, neg_src]], axis=1)
        T_ = len(Xf)
        FR = (np.stack([fires(r, "test", Xf, Bw) for r in rsR], 1) if rsR else np.zeros((T_, 0), bool)) & ~act[:, None]
        FL = (fire_L(Xf) if fire_L is not None else np.zeros((T_, 0), bool)) & ~act[:, None]
        sl = np.where(act, -1.0, list_score(Xf)) if fire_L is not None else np.full(T_, -1.0)
        pg = np.where(act, 0.0, gbm.predict_proba(Xf[:, gcol].astype(np.uint8))[:, 1]) if gbm is not None else None
        return {"X": X, "FR": FR, "FL": FL, "sl": sl, "pg": pg}

    def alarm(s, sy, op):
        if sy == "gbm":
            return s["pg"] >= op["thG"]
        a = np.zeros(len(s["sl"]), bool)
        if op["useR"]:
            a |= s["FR"].any(1)
        if op["tau"] is not None:
            a |= s["sl"] >= op["tau"]
        return a

    def score(s, sy, op=None):  # op None: the system's full score (R's alarms 2, else the list score; the GBM: P)
        if sy == "gbm":
            return s["pg"]
        sc = np.zeros(len(s["sl"]))
        if op is None or op["tau"] is not None:
            sc = np.maximum(sc, s["sl"])
        if op is None or op["useR"]:
            sc = np.maximum(sc, 2.0 * s["FR"].any(1))
        return sc

    def top_sc(drops):
        m = max(drops.values(), default=0.0)
        return sorted(k for k, v in drops.items() if v >= m - 1e-12) if m > 1e-9 else []

    def top_dec(vals):
        el = {k: v for k, v in vals.items() if v[0] > 0 or v[1] > 1e-9}
        if not el:
            return []
        m = max(el.values())
        return sorted(k for k, v in el.items() if v == m)

    def expl(s0, S, keys, W, t, op):    # the rules of alarm frame t, each with the candidates that stop it there
        FRt, FLt = s0["FR"][W][t], s0["FL"][W][t]
        if op["useR"] and FRt.any():
            got = [("R", int(j)) for j in np.nonzero(FRt)[0]]
        else:
            js = sorted((int(j) for j in np.nonzero(FLt)[0]), key=lambda j: -float(prec_L[j]))
            got, used, q = [], set(), 1.0
            for j in js:
                c = int(list_cl[j]) if noisy else j
                if c in used:
                    continue
                used.add(c)
                got.append(("L", j))
                q *= 1.0 - float(prec_L[j])
                if op["tau"] is None or 1.0 - q >= op["tau"] - 1e-12:
                    break
        return [(src, j, [k for k in keys if not S[k]["FR" if src == "R" else "FL"][W][t, j]]) for src, j in got]

    recs, st_ = [], {}
    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
        for vid, var, dist in ex.map(why_unit, jobs, chunksize=1):
            if "base" not in var:
                skip["no_unit"] += len(by_vid.get(vid, []))
                continue
            lo = lo_of[vid]
            S = {k: scores(*v) for k, v in var.items()}
            s0 = S["base"]
            if "use" not in st_:        # the atoms the reasoners may read (--pr_drop_atoms excluded): "in the input"
                K0_ = s0["X"].shape[1]
                st_["use"] = np.ones(K0_, bool)
                st_["use"][[int(i) for i in drop_ix if int(i) < K0_]] = False
            use = st_["use"]
            for e in by_vid[vid]:
                W = slice(e["o"] - L - lo, e["o"] - MIN_LEAD - lo)
                keys = [k for k in sorted(e["cands"]) if k in S]
                rec = {"vid": vid, "o": e["o"], "cands": {k: e["cands"][k] for k in keys},
                       "truth": {t_: sorted(v_) for t_, v_ in e["truth"].items()},
                       "moves": {k: bool((S[k]["X"][W][:, use] != s0["X"][W][:, use]).any()) for k in keys},
                       "dist": {k: round(float(dist.get((max(0, e["o"] - 10), k), 1e9)), 2) for k in keys},
                       "score": {}, "dec": {}}
                for sy in SYSS:
                    b_ = float(score(s0, sy)[W].mean())
                    rec["score"][sy] = {"top": top_sc({k: b_ - float(score(S[k], sy)[W].mean()) for k in keys}),
                                        "base": round(b_, 4), "max": round(float(score(s0, sy)[W].max()), 4)}
                for B, op in ops.items():
                    d_ = {}
                    for sy in SYSS:
                        if not has(sy, op):
                            continue
                        A = alarm(s0, sy, op)[W]
                        if not A.any():
                            d_[sy] = None
                            continue
                        sc0 = score(s0, sy, op)[W]
                        vals = {}
                        for k in keys:
                            Ak = alarm(S[k], sy, op)[W]
                            vals[k] = (round(float((A & ~Ak).sum() / A.sum()), 6),
                                       round(float((sc0 - score(S[k], sy, op)[W])[A].mean()), 6))
                        d_[sy] = {"top": top_dec(vals), "kill": {k: v[0] for k, v in vals.items()}}
                        if sy == "rules":       # per alarm frame of the window
                            d_[sy]["expl"] = [expl(s0, S, keys, W, int(t), op) for t in np.nonzero(A)[0]]
                    rec["dec"][str(B)] = d_
                recs.append(rec)
    out["skipped"] = dict(skip)
    mean = lambda v: round(float(np.mean(v)), 4) if len(v) else None
    frac = lambda top, tr: len(set(top) & tr) / len(top) if top else 0.0

    def nearest(r):
        m = min(r["dist"].values(), default=1e9)
        return sorted(k for k, d in r["dist"].items() if d == m) if m < 1e9 else sorted(r["cands"])

    def lead_first(r):
        return sorted(k for k, kd in r["cands"].items() if kd == "lead") or nearest(r)

    def agg(R, tk):             # one truth over the records R
        tr = lambda r: set(r["truth"][tk])
        res = {"n": len(R), "n_single": sum(len(tr(r)) == 1 for r in R), "cands": mean([len(r["cands"]) for r in R]),
               "in_input": mean([r["moves"][k] for r in R for k in tr(r) if k in r["moves"]]),
               "moves_all": mean([v for r in R for v in r["moves"].values()])}
        base = {"lead_first": [frac(lead_first(r), tr(r)) for r in R], "nearest": [frac(nearest(r), tr(r)) for r in R],
                "random": [len(set(r["cands"]) & tr(r)) / max(len(r["cands"]), 1) for r in R]}
        res["base"] = {k: mean(v) for k, v in base.items()}
        sc = {sy: [frac(r["score"][sy]["top"], tr(r)) for r in R] for sy in SYSS}
        res["score"] = {sy: {"acc": mean(v), "none": mean([not r["score"][sy]["top"] for r in R])}
                        for sy, v in sc.items()}
        res["score"]["vs_lead_first"] = {sy: _paired_ci(v, base["lead_first"]) for sy, v in sc.items()}
        if "gbm" in sc:
            res["score"]["rules_minus_gbm"] = _paired_ci(sc["rules"], sc["gbm"])
        res["budgets"] = {}
        for B in ops:
            d = {"system": ops[B]["system"]}
            hit, strict = {}, {}
            for sy in SYSS:
                if not has(sy, ops[B]):
                    continue
                det = [(i, r) for i, r in enumerate(R) if (r["dec"].get(str(B)) or {}).get(sy) is not None]
                hit[sy] = {i: frac(r["dec"][str(B)][sy]["top"], tr(r)) for i, r in det}
                d[sy] = {"det": len(det), "acc": mean(list(hit[sy].values())),
                         "none": mean([not r["dec"][str(B)][sy]["top"] for _i, r in det]),
                         "lead_first": mean([base["lead_first"][i] for i, _r in det])}
                sg = [(i, r) for i, r in det if len(tr(r)) == 1 and next(iter(tr(r))) in r["dec"][str(B)][sy]["kill"]]
                kl = lambda r: r["dec"][str(B)][sy]["kill"]
                gone = lambda r: [k for k, v in kl(r).items() if v >= 1.0]
                c1 = lambda r: next(iter(tr(r)))
                strict[sy] = {i: frac(gone(r), tr(r)) for i, r in sg}
                d[sy]["strict"] = {"n": len(sg), "nec": mean([kl(r)[c1(r)] >= 1.0 for _i, r in sg]),
                                   "spec": mean([v < 1.0 for _i, r in sg for k, v in kl(r).items() if k != c1(r)]),
                                   "n_spec": sum(len(kl(r)) - 1 for _i, r in sg),
                                   "top1": mean(list(strict[sy].values())),
                                   "random": mean([1.0 / len(r["cands"]) for _i, r in sg])}
                if sy == "rules" and det:   # per event the mean over its alarm frames' explanations
                    E = [r["dec"][str(B)]["rules"]["expl"] for _i, r in det]
                    d[sy]["expl_size"] = mean([np.mean([len(x) for x in fr_]) for fr_ in E])
                    d[sy]["expl_grounded"] = mean([np.mean([any(g for _s, _j, g in x) for x in fr_]) for fr_ in E])
                    d[sy]["expl_true"] = mean([np.mean([any(set(g) & tr(r) for _s, _j, g in x) for x in fr_])
                                               for fr_, (_i, r) in zip(E, det)])         # some rule names a cause
                    d[sy]["rules_grounded"] = mean([bool(g) for fr_ in E for x in fr_ for _s, _j, g in x])
            if "rules" in strict and "gbm" in strict:
                b2 = sorted(set(strict["rules"]) & set(strict["gbm"]))
                d["both_strict"] = {"n": len(b2), "rules": mean([strict["rules"][i] for i in b2]),
                                    "gbm": mean([strict["gbm"][i] for i in b2]),
                                    "rules_minus_gbm": _paired_ci([strict["rules"][i] for i in b2],
                                                                  [strict["gbm"][i] for i in b2])}
            if "rules" in hit and "gbm" in hit:
                both = sorted(set(hit["rules"]) & set(hit["gbm"]))
                d["both"] = {"n": len(both), "rules": mean([hit["rules"][i] for i in both]),
                             "gbm": mean([hit["gbm"][i] for i in both]),
                             "rules_minus_gbm": _paired_ci([hit["rules"][i] for i in both],
                                                           [hit["gbm"][i] for i in both])}
            res["budgets"][str(B)] = d
        kinds = sorted({r["cands"].get(k, "?") for r in R for k in tr(r)})
        B1 = str(next(iter(ops))) if ops else None
        res["by_kind"] = {}
        for kd in kinds:
            Rk = [r for r in R if any(r["cands"].get(k) == kd for k in tr(r))]
            e_ = {"n": len(Rk), "in_input": mean([r["moves"][k] for r in Rk for k in tr(r)
                                                   if r["cands"].get(k) == kd and k in r["moves"]]),
                  "lead_first": mean([frac(lead_first(r), tr(r)) for r in Rk])}
            for sy in SYSS:
                e_[f"score_{sy}"] = mean([frac(r["score"][sy]["top"], tr(r)) for r in Rk])
                if B1 is not None:
                    dk = [r for r in Rk if (r["dec"].get(B1) or {}).get(sy) is not None]
                    e_[f"{sy}@{B1}"] = [len(dk), mean([frac(r["dec"][B1][sy]["top"], tr(r)) for r in dk])]
                    ds = [r for r in dk if len(tr(r)) == 1 and next(iter(tr(r))) in r["dec"][B1][sy]["kill"]]
                    e_[f"{sy}_strict@{B1}"] = [len(ds), mean([frac([k for k, v in r["dec"][B1][sy]["kill"].items()
                                                                    if v >= 1.0], tr(r)) for r in ds])]
            res["by_kind"][kd] = e_
        return res

    out["truth"] = {}
    for tk in ("injected", "butfor"):
        R = [r for r in recs if r["truth"][tk]]
        out["truth"][tk] = agg(R, tk) if R else {"n": 0}
    lab = lambda r, k: f"{r['cands'].get(k, '?')}:{k}"
    txt = lambda src, j: rule_text(rsR[j]) if src == "R" else rule_text(rule_list[j][0])
    B1 = str(next(iter(ops))) if ops else None
    ex_ = []
    for r in recs:
        d_ = (r["dec"].get(B1) or {}).get("rules") if B1 else None
        if d_ is None or len(ex_) >= 12:
            continue
        fr_ = next((x for x in d_["expl"] if any(g for _s, _j, g in x)), d_["expl"][0])     # a grounded frame first
        ex_.append({"vid": r["vid"], "o": r["o"], "truth": {t_: [lab(r, k) for k in v_] for t_, v_ in r["truth"].items()},
                    "rules_blame": [lab(r, k) for k in d_["top"]],
                    "gbm_blame": [lab(r, k) for k in ((r["dec"][B1].get("gbm") or {}).get("top") or [])],
                    "alarm_frames": len(d_["expl"]),
                    "expl": [[txt(s_, j_), [lab(r, k) for k in g_]] for s_, j_, g_ in fr_]})
    out["examples"] = ex_
    for r in recs:                  # compact records (a later report without recomputing); explanations as indices
        for d_ in r["dec"].values():
            if (d_.get("rules") or {}).get("expl") is not None:
                d_["rules"]["expl"] = [[[s_, int(j_), g_] for s_, j_, g_ in x] for x in d_["rules"]["expl"]]
    out["records"] = recs
    out["time_s"] = round(time.time() - t0)
    for tk, res in out["truth"].items():
        if not res.get("n"):
            continue
        sc_ = res["score"]
        line = (f"[Prim] C2 why ({tk}): {res['n']} events ({res['n_single']} single), causes in the input "
                f"{res['in_input']}; score level rules {sc_['rules']['acc']} (none {sc_['rules']['none']})"
                + (f", GBM {sc_['gbm']['acc']}, rules - GBM {sc_.get('rules_minus_gbm')}" if "gbm" in sc_ else "")
                + f"; lead first {res['base']['lead_first']}, nearest {res['base']['nearest']}, random "
                f"{res['base']['random']}")
        for B, d in res["budgets"].items():
            line += f"; @{B} ({d.get('system')}): " + ", ".join(
                f"{sy} det {d[sy]['det']} acc {d[sy]['acc']} strict n {d[sy]['strict']['n']} nec "
                f"{d[sy]['strict']['nec']} spec {d[sy]['strict']['spec']} top1 {d[sy]['strict']['top1']}"
                for sy in SYSS if sy in d)
            if "both" in d:
                line += f", both {d['both']['n']}: {d['both']['rules']} vs {d['both']['gbm']} {d['both']['rules_minus_gbm']}"
            if "rules" in d and d["rules"].get("expl_true") is not None:
                line += f", expl names a cause {d['rules']['expl_true']}"
        print(line, flush=True)
    print(f"[Prim] C2 why: {len(recs)} events, {time.time() - t0:.0f} s (skipped {dict(skip)})", flush=True)
    return out


def timing_rules(args, rsR, tm_feats, tm_cols, names, initargs, neg_src, paths, cause, rule_text):
    """Rules say WHEN (--pr_tm_rules), as the GBM corrector does it: keep R's alarms, hold back the premature ones,
    alarm again at a better moment. Over the timing corrector's features as binary atoms (frames armed by an R alarm
    in the last --pr_tm_hold frames), two kinds of rules found by the head rules' beam search:
      veto   "R alarms too early here": on R's alarm frames, positives = no onset in the next --pr_event_lead frames
      when   "the onset comes now": on the armed frames, positives = within WINDOW of an onset
    Alarm = (R now & no veto) | a when-rule. A local search from R on val (start: R itself, so never below it on val):
    add the veto / when-rule with the most onsets gained - lambda x false alarms added (a veto removes false alarms),
    within FA/min <= R's; per lambda (TM_LAMBDAS) the best val detection. Test as the GBM corrector."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    nR, nC = len(rsR), len(tm_cols)
    tnames = tm_names(names, tm_cols, nR)
    Kt = len(tnames)
    Lw, H, L = args.pr_event_lead, args.pr_tm_hold, args.pr_max_len

    def split(s):
        out = []
        with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
            for vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths[s]):
                Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                armed, X_, y_, u = tm_feats(Xf, Bf, active, onsets)
                Xb = tm_bool(X_, nC, nR) & armed[:, None]
                out.append((vid, armed, Xb if s != "train" else Xb[armed], y_, onsets, active, u))
        return out

    def candidates(X, keys, label):
        if not any(k is not None for k in keys):
            return [], np.zeros((0, L), np.int64), 0
        bt = Bits(X, keys, 1.0)
        cs = search(bt, args)
        Rc = pad(cs, L, Kt)
        pc, nc, cov_ = bt.stats(Rc)
        top = np.array(spread_beam(np.argsort(-wilson(pc, pc + nc)), cov_, args.pr_tm_cands, per_onset=5), np.int64)
        print(f"[Prim] timing rules ({label}): {len(X)} frames ({sum(k is not None for k in keys)} positive), "
              f"{len(cs)} candidates, {len(top)} kept; {time.time() - t0:.0f} s", flush=True)
        return [cs[i] for i in top], Rc[top], len(cs)
    tr = split("train")
    Xs, ks, Xv, kv = [], [], [], []
    for vid, armed, Xb, y_, onsets, active, u in tr:
        T = len(y_)
        on_of = np.full(T, -1)
        useful = np.zeros(T, bool)                     # an onset in (t, t + lead]: R's alarm at t detects it
        for o in sorted(onsets, reverse=True):
            on_of[max(0, o - LEAD0 - WINDOW):max(0, o - LEAD0)] = o
            useful[max(0, o - Lw):max(0, o - MIN_LEAD)] = True
        ia = np.nonzero(armed)[0]
        Xs.append(Xb)
        ks += [(vid, int(on_of[t])) if y_[t] and on_of[t] >= 0 else None for t in ia]
        r_on = u[ia]
        Xv.append(Xb[r_on])
        kv += [(vid, int(t) // 10) if not useful[t] else None for t in ia[r_on]]
    Xtr, Xvt = np.concatenate(Xs), np.concatenate(Xv)
    del tr, Xs, Xv
    c_when, R_when, n_when = candidates(Xtr, ks, "when")
    c_veto, R_veto, n_veto = candidates(Xvt, kv, "veto")
    n_tr = len(Xtr)
    del Xtr, Xvt
    if not c_when and not c_veto:
        return {"error": "no candidates"}
    cands = [("when", c) for c in c_when] + [("veto", c) for c in c_veto]
    Rall = np.concatenate([R_when, R_veto]) if len(c_veto) else R_when

    def fire(Xb, armed, Rr):
        Xp = np.concatenate([Xb, armed[:, None]], axis=1)          # the pad column = armed
        F = Xp[:, Rr[:, 0]].copy()
        for j in range(1, Rr.shape[1]):
            F &= Xp[:, Rr[:, j]]
        return F
    va = split("val")
    Fv = [fire(Xb, armed, Rall) for _vid, armed, Xb, *_r in va]
    U = [v[6] for v in va]

    def ec(f, k):                    # one unit's event counts
        return np.asarray(event_counts(f, va[k][4], va[k][5], args.pr_episode_gap, Lw), np.int64)

    def total(alarms):
        return [int(x) for x in sum(ec(alarms[k], k) for k in range(len(va)))]
    fa_of = lambda acc: acc[1] / max(acc[4] / FPS / 60, 1e-9)
    # (2026-12-17, faster runs) a candidate changes the alarms only of the units it fires in: totals are updated
    # there (exact: an unaffected unit keeps its counts)
    units_of = [[] for _ in cands]
    for k, F in enumerate(Fv):
        for i in np.nonzero(F.any(0))[0]:
            units_of[i].append(k)
    cur_R = [ec(U[k], k) for k in range(len(va))]
    accR_ = np.sum(cur_R, axis=0) if cur_R else np.zeros(5, np.int64)
    accR = [int(x) for x in accR_]
    faR = fa_of(accR)
    nW = len(c_when)
    zero_ = accR_.copy()
    zero_[:3] = 0                    # no alarm: (0, 0, 0, onsets, at-risk frames)
    single = []
    for i in range(len(cands)):
        if i < nW:
            a_ = zero_ + sum((ec(Fv[k][:, i], k) for k in units_of[i]), np.zeros(5, np.int64))
            a_[3:] = zero_[3:]
        else:
            a_ = accR_ + sum((ec(U[k] & ~Fv[k][:, i], k) - cur_R[k] for k in units_of[i]), np.zeros(5, np.int64))
        single.append([int(x) for x in a_])
    pw = [i for i in range(nW) if single[i][2] >= args.pr_min_val_onsets and single[i][0] / max(single[i][0] + single[i][1], 1) >= 0.3]
    pv = [i for i in range(nW, len(cands)) if single[i][1] < accR[1]]
    pv = sorted(pv, key=lambda i: -((accR[1] - single[i][1]) - 3 * (accR[2] - single[i][2])))[:args.pr_tm_cands // 2]
    pw = sorted(pw, key=lambda i: -single[i][2])[:args.pr_tm_cands // 2]
    pool = pw + pv

    def local(lam):
        VU = [np.zeros(len(u), bool) for u in U]
        TU = [np.zeros(len(u), bool) for u in U]
        chosen, acc0, left = [], accR, list(pool)
        best_state = (accR, [])
        cur = list(cur_R)
        acc0_ = accR_.copy()

        def alarm(i, k):
            u, v, t, F = U[k], VU[k], TU[k], Fv[k]
            return (u & ~v) | (t | F[:, i]) if i < nW else (u & ~(v | F[:, i])) | t
        while len(chosen) < args.pr_tm_max and left:
            best = None
            for i in left:
                acc = [int(x) for x in acc0_ + sum((ec(alarm(i, k), k) - cur[k] for k in units_of[i]),
                                                   np.zeros(5, np.int64))]
                if fa_of(acc) > faR:
                    continue
                sc = (acc[2] - acc0[2]) - lam * (acc[1] - acc0[1])
                if sc > 0 and (best is None or sc > best[2]):
                    best = (i, acc, sc)
            if best is None:
                break
            i = best[0]
            for k in units_of[i]:
                cur[k] = ec(alarm(i, k), k)
            acc0_ = np.sum(cur, axis=0)
            chosen.append(i)
            left.remove(i)
            acc0 = best[1]
            if i < nW:
                TU = [t | F[:, i] for t, F in zip(TU, Fv)]
            else:
                VU = [v | F[:, i] for v, F in zip(VU, Fv)]
            if acc0[2] > best_state[0][2] or (acc0[2] == best_state[0][2] and acc0[1] < best_state[0][1]):
                best_state = (acc0, list(chosen))
        return best_state[1], best_state[0]
    runs = {lam: local(lam) for lam in TM_LAMBDAS}
    lam_best = max(runs, key=lambda l_: (runs[l_][1][2], -runs[l_][1][1]))
    chosen, best_acc = runs[lam_best]
    print("[Prim] timing rules, val onsets (FA/min) per lambda: " + ", ".join(
        f"{l_:g}: {runs[l_][1][2]} ({fa_of(runs[l_][1]):.2f}, {len(runs[l_][0])} rules)" for l_ in TM_LAMBDAS)
        + f"; R {accR[2]} ({faR:.2f})", flush=True)
    del va, Fv, U
    res = {"train_frames": n_tr, "candidates": n_when + n_veto,
           "val": {"R_det": accR[2], "R_fa": faR, "det": best_acc[2], "fa": fa_of(best_acc), "onsets": accR[3],
                   "lambda": lam_best, "per_lambda": {str(l_): [runs[l_][1][2], len(runs[l_][0])] for l_ in TM_LAMBDAS}}}
    text = lambda r: " & ".join(tnames[a] for a in r)
    res["rules"] = []
    for i in chosen:
        kind, c = cands[i]
        a_ = single[i]
        res["rules"].append({"kind": kind, "rule": text(c),
                             "val_det": int(a_[2] - (accR[2] if kind == "veto" else 0)),
                             "val_event_precision": a_[0] / max(a_[0] + a_[1], 1)})
    if not chosen:
        res["test"] = None
        res["R_rules"] = [rule_text(r) for r in rsR]
        return res
    Rs = Rall[chosen]
    isw = np.array([cands[i][0] == "when" for i in chosen])
    accT, accU = [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]
    czN, czU, czT = Counter(), Counter(), Counter()
    early = early_fixed = 0
    per_rule = np.zeros((len(chosen), 2), np.int64)
    for vid, armed, Xb, y_, onsets, active, u in split("test"):
        F = fire(Xb, armed, Rs)
        W_ = F[:, isw].any(axis=1) if isw.any() else np.zeros(len(u), bool)
        V_ = F[:, ~isw].any(axis=1) if (~isw).any() else np.zeros(len(u), bool)
        g = (u & ~V_) | W_
        accT = [x + y for x, y in zip(accT, event_counts(g, onsets, active, args.pr_episode_gap, Lw))]
        accU = [x + y for x, y in zip(accU, event_counts(u, onsets, active, args.pr_episode_gap, Lw))]
        for k in range(len(chosen)):
            f_ = F[:, k] if isw[k] else u & ~F[:, k]
            per_rule[k] += event_counts(f_, onsets, active, args.pr_episode_gap, Lw)[:2]
        for o in onsets:
            cz = cause((vid, o))
            dU, dT = bool(u[max(0, o - Lw):max(0, o - MIN_LEAD)].any()), bool(g[max(0, o - Lw):max(0, o - MIN_LEAD)].any())
            czN[cz] += 1
            czU[cz] += dU
            czT[cz] += dT
            if not dU and u[max(0, o - H):max(0, o - Lw)].any():
                early += 1
                early_fixed += dT
    ev = lambda a: {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                    "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9)}
    res["test"] = {"R": ev(accU), "timed": ev(accT), "early_only": early, "early_fixed": early_fixed,
                   "by_cause": {c: (czN[c], czU[c] / max(czN[c], 1), czT[c] / max(czN[c], 1)) for c in czN}}
    for k in range(len(chosen)):
        tp_, fp_ = per_rule[k]
        res["rules"][k]["test_event_precision"] = float(tp_ / max(tp_ + fp_, 1))
    res["R_rules"] = [rule_text(r) for r in rsR]
    res["time_s"] = time.time() - t0
    print(f"[Prim] timing rules: {len(chosen)} kept ({int((~isw).sum())} vetoes); test {res['test']['timed']}; "
          f"{res['time_s']:.0f} s", flush=True)
    return res


# ---------------------------------------------------------------- predicate invention (pure)
def cluster_rules(cov, min_overlap=0.6):
    """Clusters (lists of row indices of cov) of rules by their train onsets: the seed covers the most onsets among
    the unassigned rules; its members are the unassigned rules with >= min_overlap of their onsets in the seed's."""
    n = cov.sum(1)
    left = np.ones(len(cov), bool)
    out = []
    while left.any():
        seed = int(np.argmax(np.where(left, n, -1)))
        inter = (cov & cov[seed]).sum(1)
        mem = np.nonzero(left & (inter >= min_overlap * np.maximum(n, 1)))[0]
        mem = np.union1d(mem, [seed])
        out.append([int(i) for i in mem])
        left[mem] = False
    return out


def child_clusters(cov, clb, prec, tj, ths=(0.95, 0.9, 0.8, 0.6), floor=0.9):
    """(2026-12-10, --pr_trace diagnosis) How many clusters do a parent's children form by their train onsets, from
    strict (many) to loose (few)? cov (C, onsets) of the undominated children, clb their bound, prec their train
    precision, tj the traced child's index (or None). Per population (all undominated / precise: train P >= floor),
    method and threshold t: the number of clusters, singletons, the 3 largest, and the traced child's cluster.
    Methods: contain = cluster_rules (seed = the widest unassigned child, members: >= t of their onsets inside the
    seed's), jaccard = the same seeds, members: Jaccard >= t, link = connected components of Jaccard >= t (the
    loosest: chains)."""
    f_all = cov.astype(np.float32)
    out = []
    for pop, m in (("undominated", np.ones(len(cov), bool)), (f"train P >= {floor}", prec >= floor)):
        ix = np.nonzero(m)[0]
        if not len(ix) or (pop != "undominated" and m.all()):     # empty, or the same as all undominated
            continue
        f = f_all[ix]
        n = f.sum(1)
        inter = f @ f.T
        jac = inter / np.maximum(n[:, None] + n[None, :] - inter, 1e-9)
        cont = inter / np.maximum(n[None, :], 1e-9)            # cont[s, r]: share of r's onsets inside s's
        for meth in ("contain", "jaccard", "link"):
            for t in ths:
                lab = -np.ones(len(ix), np.int64)
                seeds = []
                if meth == "link":
                    adj = jac >= t
                    for s0 in np.argsort(-n, kind="stable"):
                        if lab[s0] >= 0:
                            continue
                        c_ = len(seeds)
                        seeds.append(int(s0))
                        stack = [int(s0)]
                        lab[s0] = c_
                        while stack:
                            u = stack.pop()
                            nb = np.nonzero(adj[u] & (lab < 0))[0]
                            lab[nb] = c_
                            stack.extend(nb.tolist())
                else:
                    sim = cont if meth == "contain" else jac
                    for s0 in np.argsort(-n, kind="stable"):
                        if lab[s0] >= 0:
                            continue
                        mem = (lab < 0) & (sim[s0] >= t - 1e-9)
                        mem[s0] = True
                        lab[mem] = len(seeds)
                        seeds.append(int(s0))
                sz = np.bincount(lab, minlength=len(seeds))
                big = np.argsort(-sz, kind="stable")[:3]
                rec = {"population": pop, "n": int(len(ix)), "method": meth, "t": t, "clusters": int(len(seeds)),
                       "singletons": int((sz == 1).sum()),
                       "largest": [{"size": int(sz[c]), "seed": int(ix[seeds[c]]), "onsets": int(n[seeds[c]]),
                                    "prec": float(prec[ix[seeds[c]]])} for c in big]}
                if tj is not None and m[tj]:
                    k = int(np.nonzero(ix == tj)[0][0])
                    c = lab[k]
                    memb = np.nonzero(lab == c)[0]
                    rec["target"] = {"size": int(sz[c]), "seed": bool(seeds[c] == k),
                                     "rank_in": int((clb[ix[memb]] > clb[tj]).sum()),
                                     "cluster_rank": int((sz > sz[c]).sum())}
                out.append(rec)
    return out


def eval_at(sp, oid, sn, w, theta, n_on):
    """(onsets covered, precision) of score >= theta."""
    hp, hn = sp >= theta, sn >= theta
    on = int((np.bincount(oid[hp], minlength=n_on) > 0).sum()) if hp.any() else 0
    npos = int(hp.sum())
    return on, npos / max(npos + w * int(hn.sum()), 1e-9)


def best_threshold(sp, oid, sn, w, target, min_onsets, n_on):
    """The threshold on a score (positives sp with their onset index oid, negatives sn of weight w) that covers the
    most onsets with precision >= target and >= min_onsets onsets: (theta, onsets, precision) or None."""
    if not len(sp):
        return None
    m = np.full(n_on, -np.inf)
    np.maximum.at(m, oid, sp)
    cand = np.unique(sp)
    if len(cand) > 200:
        cand = np.unique(np.quantile(sp, np.linspace(0, 1, 200)))
    sps, sns, ms = np.sort(sp), np.sort(sn), np.sort(m)
    npos = len(sps) - np.searchsorted(sps, cand, side="left")
    nneg = len(sns) - np.searchsorted(sns, cand, side="left")
    non = len(ms) - np.searchsorted(ms, cand, side="left")
    prec = npos / np.maximum(npos + w * nneg, 1e-9)
    ok = np.nonzero((prec >= target) & (non >= min_onsets))[0]
    if not len(ok):
        return None
    j = ok[np.lexsort((-prec[ok], -non[ok]))[0]]
    return float(cand[j]), int(non[j]), float(prec[j])


def invent_mofn(Ep, oid, En, w, target, min_onsets, n_on, kmax, explore=False):
    """Form A: "at least m of k evidence atoms" (m = 1: OR), greedy forward over the evidence columns, the most
    onsets at precision >= target. Returns (chosen columns, m, onsets, precision) or None. No evidence = the core
    alone (if it already reaches the target). explore (weak evidence, p5): a step may stay below the target (then
    the evidence with the best precision at >= min_onsets is added) and the search runs to kmax; the best step that
    reaches the target is returned."""
    on0, p0 = eval_at(np.ones(len(Ep)), oid, np.ones(len(En)), w, 1, n_on)
    best = ([], 0, on0, p0) if p0 >= target and on0 >= min_onsets else None
    chosen = []
    cp, cn = np.zeros(len(Ep), np.int16), np.zeros(len(En), np.int16)
    for _ in range(kmax):
        step, weak = None, None
        for j in range(Ep.shape[1]):
            if j in chosen:
                continue
            sp, sn = cp + Ep[:, j], cn + En[:, j]
            for mm in range(1, len(chosen) + 2):
                on, p = eval_at(sp, oid, sn, w, mm, n_on)
                if p >= target and on >= min_onsets and (step is None or (on, p) > (step[2], step[3])):
                    step = (j, mm, on, p)
                if explore and on >= min_onsets and (weak is None or (p, on) > (weak[3], weak[2])):
                    weak = (j, mm, on, p)
        if explore:
            nxt = step if step is not None else weak
            if nxt is None:
                break
            chosen.append(nxt[0])
            cp, cn = cp + Ep[:, nxt[0]], cn + En[:, nxt[0]]
            if step is not None and (best is None or (step[2], step[3]) > (best[2], best[3] + 0.01)):
                best = (list(chosen), step[1], step[2], step[3])
            continue
        if step is None or (best is not None and (step[2], step[3]) <= (best[2], best[3] + 0.01)):
            break
        chosen.append(step[0])
        cp, cn = cp + Ep[:, step[0]], cn + En[:, step[0]]
        best = (list(chosen), step[1], step[2], step[3])
    return best


def invent_linear(Ep, oid, En, w, target, min_onsets, n_on, kmax):
    """Form B: a sparse weighted threshold sum_j w_j e_j >= theta over <= kmax evidence atoms (L1 logistic path),
    the most onsets at precision >= target. Returns (columns, weights, theta, onsets, precision) or None."""
    from sklearn.linear_model import LogisticRegression
    on0, p0 = eval_at(np.ones(len(Ep)), oid, np.ones(len(En)), w, 1, n_on)
    best = (np.zeros(0, int), np.zeros(0), 0.0, on0, p0) if p0 >= target and on0 >= min_onsets else None
    if not len(Ep) or not len(En) or not Ep.shape[1]:
        return best
    X = np.vstack([Ep, En]).astype(np.float32)
    y = np.r_[np.ones(len(Ep)), np.zeros(len(En))]
    sw = np.r_[np.ones(len(Ep)), np.full(len(En), w)]
    for C in np.logspace(-3, 0.5, 12):
        try:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=300).fit(X, y, sample_weight=sw)
        except ValueError:
            return best
        coef = m.coef_[0]
        nz = np.nonzero(np.abs(coef) > 1e-4)[0]
        if not len(nz):
            continue
        if len(nz) > kmax:
            break
        wt = np.round(coef[nz], 2)
        r = best_threshold(Ep[:, nz] @ wt, oid, En[:, nz] @ wt, w, target, min_onsets, n_on)
        if r and (best is None or (r[1], r[2]) > (best[3], best[4])):
            best = (nz, wt, r[0], r[1], r[2])
    return best


# ---------------------------------------------------------------- main
def load_split(output_dir, dataset, val_share=0.15):
    """{train, val, test: [video ids]}: the step_dataset split (<output_dir>/step_dataset_output/atoms/split.json);
    without it (e.g. the atoms a dangling link to another machine's local cache) a split of its own from the ground
    truth's split_ids, saved to <output_dir>/prim_split.json and reused: the official val videos -> test, the train
    videos -> train / val by a hash of the video id (val_share)."""
    adir = Path(output_dir) / "step_dataset_output" / "atoms"
    f = adir / "split.json"
    if f.exists():
        return json.loads(f.read_text())["splits"]
    own = Path(output_dir) / "prim_split.json"
    prev = json.loads(own.read_text()) if own.exists() else None
    if prev and prev.get("source") == "atoms":
        print(f"[Prim] split: {own} (the step_dataset atom files' videos)", flush=True)
        return prev["splits"]
    files = {s_: adir / f"{s_}_atoms_compressed.json" for s_ in ("train", "val", "test")}
    if all(x.exists() for x in files.values()):      # older step_dataset (no split.json): the split = the atom files
        out = {}
        for s_, x in files.items():
            with open(x) as fh:
                out[s_] = sorted(json.load(fh).keys())
        _atomic_write(own, json.dumps({"splits": out, "source": "atoms", "note": "the videos of the step_dataset atom files"}))
        print(f"[Prim] split from the step_dataset atom files -> {own}: "
              + ", ".join(f"{k} {len(v)}" for k, v in out.items()), flush=True)
        return out
    if prev:
        print(f"[Prim] split: {own} (step_dataset split.json missing)", flush=True)
        return prev["splits"]
    out = {"train": [], "val": [], "test": []}
    for g in sorted((Path(dataset) / "gt").glob("*_gt.json")):
        vid = g.name[:-len("_gt.json")]
        with open(g) as fh:
            head = fh.read(4096)                     # split_ids sit near the top; else the whole file
        m = re.search(r'"split_ids"\s*:\s*\[([^\]]*)\]', head)
        ids = m.group(1) if m else json.dumps(json.loads(g.read_text())["data"].get("split_ids", []))
        if "val" in ids or "test" in ids:
            out["test"].append(vid)
        elif "train" in ids:
            out["val" if zlib.crc32(vid.encode()) % 1000 < val_share * 1000 else "train"].append(vid)
    own.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(own, json.dumps({"splits": out, "source": "gt", "note": "own split: official val -> test, train hashed"}))
    print(f"[Prim] split.json missing: own split from the gt split_ids -> {own}: "
          + ", ".join(f"{k} {len(v)}" for k, v in out.items()), flush=True)
    return out


def find_viz_spec(args):
    """--pr_viz_spec: a cascade_spec.json, or 'auto': the latest <output_dir>/sync/*_prim_rules* run whose
    prim_rules.json has the tag --pr_tag."""
    if args.pr_viz_spec != "auto":
        return Path(args.pr_viz_spec)
    best = None
    for d in sorted((Path(args.output_dir) / "sync").glob("2026*_prim_rules*")):
        j, c = d / "prim_rules.json", d / "cascade_spec.json"
        if j.exists() and c.exists() and json.loads(j.read_text()).get("tag") == args.pr_tag:
            best = c
    if best is None:
        raise SystemExit(f"[Prim] --pr_viz_spec auto: no sync run with tag {args.pr_tag} and a cascade_spec.json")
    return best


def rule_text(rl):
    """An exported rule (cascade spec) as text."""
    lit = lambda l: " | ".join(l[1]) if len(l[1]) > 1 else l[1][0]
    ev = [lit(l) for l in rl["ev"]]
    if not ev:
        return lit(rl["core"])
    th = int(rl["theta"])
    body = " & ".join(ev) if th >= len(ev) else f"{th} of ({', '.join(ev)})"
    return f"{lit(rl['core'])} & {body}"


def viz_main(args, spec, spec_path, test_paths, names, initargs):
    """--pr_viz_spec: the cases of the test videos (`viz_cases`), a random sample per kind rendered (`rule_viz`)."""
    from concurrent.futures import ProcessPoolExecutor
    from src.exp_roadpp import config, rule_viz
    if agent_head(args.pr_head) is None:
        raise SystemExit("[Prim] --pr_viz_spec: agent heads only (e.g. Car:MovAway)")
    if list(spec["names"]) != list(names):
        diff = next((i for i, (a, b) in enumerate(zip(spec["names"], names)) if a != b), min(len(names), len(spec["names"])))
        raise SystemExit(f"[Prim] --pr_viz_spec: the atoms differ from the run's ({len(names)} vs {len(spec['names'])}; "
                         f"first at {diff}: {names[diff:diff + 1]} vs {spec['names'][diff:diff + 1]}) - use the run's flags")
    out = config.sync_dir(args, f"rule_viz_{args.pr_tag or args.pr_head.replace(':', '_')}")
    cfg = {"rules": spec["rules"], "gap": args.pr_episode_gap, "lead": args.pr_event_lead, "pre": 40, "post": 40,
           "fp_pad": 30, "max_len": 200}
    (out / "viz_cfg.json").write_text(json.dumps(cfg))
    os.environ["PR_VIZ_CFG"] = str(out / "viz_cfg.json")
    t0 = time.time()
    cases = []
    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
        for lst in ex.map(viz_cases, test_paths, chunksize=2):
            cases += lst
    n = Counter(c["kind"] for c in cases)
    print(f"[Prim] viz: {len(test_paths)} test videos, {dict(n)} ({time.time() - t0:.0f} s)", flush=True)
    rng = random.Random(args.pr_viz_seed)
    pick = []
    for kind, k in (("FN", args.pr_viz_num), ("FP", args.pr_viz_num), ("TP", args.pr_viz_tp)):
        pool = [c for c in cases if c["kind"] == kind]
        if kind == "TP" and args.pr_viz_tp_diverse == "True":   # (2026-12-17) success examples: one per rule first
            rng.shuffle(pool)
            seen, first = set(), []
            for c in pool:
                if len(first) < k and set(c["detected_by"]) - seen:
                    first.append(c)
                    seen |= set(c["detected_by"])
            rest = [c for c in pool if c not in first]
            pick += first + rest[:max(0, k - len(first))]
            continue
        pick += rng.sample(pool, min(k, len(pool)))
    texts = [rule_text(rl) for rl in spec["rules"]]
    dataset = Path(args.dataset_path)
    jobs = [(c, str(dataset / "videos" / f"{c['vid']}.mp4"), str(out / rule_viz.case_name(c)), args.pr_viz_fps,
             args.pr_head, texts, FPS, args.pr_event_lead) for c in pick]
    with ProcessPoolExecutor(min(args.pr_workers, max(len(jobs), 1))) as ex:
        done = list(ex.map(rule_viz.render_case, jobs))
    rule_viz.write_index(out, args, spec_path, texts, cases, pick, done, n)
    print(f"[Prim] viz: {sum(bool(d) for d in done)} of {len(pick)} clips -> {out} ({time.time() - t0:.0f} s)",
          flush=True)


def main():
    import glob
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.metrics import average_precision_score

    from src.exp_roadpp import config, utils_pipe
    parser = utils_pipe.get_parser()
    parser.add_argument("--pr_head", type=str, default="AV-Brake")
    parser.add_argument("--pr_videos", type=int, default=0, help="videos per split at most (0: all)")
    parser.add_argument("--pr_workers", type=int, default=16)
    parser.add_argument("--pr_neg_keep", type=float, default=0.25)
    parser.add_argument("--pr_beam", type=int, default=300)
    parser.add_argument("--pr_children", type=int, default=150,
                        help="children per beam parent (150 since 2026-12-07: with 40 the junction rules of the lead scene were never generated)")
    parser.add_argument("--pr_max_len", type=int, default=3)
    parser.add_argument("--pr_neg_states", type=str, default="False",
                        help="True: the negation of every current state of each road-user selector joins the atoms")
    parser.add_argument("--pr_exceptions", type=str, default="False",
                        help="True: default rules with exceptions - a frequent candidate below --pr_min_prec gets up "
                             "to --pr_exc_max negated atoms (greedy on the train Wilson bound) that keep >= "
                             "--pr_exc_keep of its train onsets; the results join the candidates (same keep test)")
    parser.add_argument("--pr_exc_lo", type=float, default=0.2, help="train precision of a default rule at least")
    parser.add_argument("--pr_exc_min_onsets", type=int, default=10, help="train onsets of a default rule at least")
    parser.add_argument("--pr_exc_defaults", type=int, default=300, help="default rules tried (most onsets first)")
    parser.add_argument("--pr_exc_max", type=int, default=2, help="exceptions per default rule at most")
    parser.add_argument("--pr_exc_keep", type=float, default=0.7,
                        help="share of the default rule's train onsets its exceptions keep")
    parser.add_argument("--pr_int", type=str, default="",
                        help="a do(distractor) dataset (synth/sumo/run.py --do_from, e.g. sumo_conf2_100_do): the kept "
                             "rules are scored on its pairs and those with event precision < --pr_int_prec dropped "
                             "before the compression (interventional selection, 2026-12-09; never training data)")
    parser.add_argument("--pr_int_k", type=int, default=0, help="the first k pairs of --pr_int (0: all)")
    parser.add_argument("--pr_calib_exclude", type=str, default="",
                        help="(2026-12-15) tubes whose uid ends with -<this> (e.g. dstr: the ROAD++ do-pair entity of "
                             "scripts/shortcut_clips.py) do not enter the horizon / box-based ego speed estimates")
    parser.add_argument("--pr_int_desc_n", type=int, default=0,
                        help="(2026-12-12) entity mode: which atoms describe the distractor is decided on the ped1 arms "
                             "of this many pairs of --pr_int with its boxes deleted (perception only, no causal claim, "
                             "no re-simulation); 0: all pairs of the int split, -1: only the --pr_int_k pairs (the "
                             "pre-12-12 behaviour). The causal contrast always uses the --pr_int_k pairs")
    parser.add_argument("--pr_int_rule_check", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-13) entity mode, the distractor no cause: in the re-search, a candidate rule is "
                             "rejected before the near-copy pruning when its frames on the describe videos change "
                             "with the distractor's boxes deleted (--pr_int_rule_frac); a near copy that does not use "
                             "the distractor survives (veh.v:{Brake & in_lane & z<43} vs veh.v:{Brake & z<43})")
    parser.add_argument("--pr_int_rule_frac", type=float, default=0.05,
                        help="rule check: rejected when >= this share of the frames where it holds (with or without "
                             "the distractor) change")
    parser.add_argument("--pr_int_desc_frac", type=float, default=0.5,
                        help="(2026-12-13) entity mode: an atom describes the distractor when, over the describe "
                             "videos, at least this share of the frames where it holds (with or without the "
                             "distractor) change when its boxes are deleted. 0: any change in any video (the 12-12 "
                             "behaviour; it bans every selector that ever picks the distractor, e.g. veh.lead)")
    parser.add_argument("--pr_baseline_model", type=str, default="hgb", choices=["hgb", "former"],
                        help="(2026-12-11) the model in the GBM's place (all its tables): hgb = gradient boosting; "
                             "former = a Transformer over the atoms' time windows (baselines/prim_former.py), the "
                             "same columns, rows, weights and --pr_gbm_int variants")
    parser.add_argument("--pr_former_epochs", type=int, default=15)
    parser.add_argument("--pr_gbm_int", type=str, default="none", choices=["none", "data", "balance", "ban"],
                        help="(2026-12-11) fair baselines: the GBM gets the same k do-pairs as the rules (only when "
                             "the interventions run). data: their rows added to the training rows; balance: added "
                             "with the same total weight as the observational rows; ban: our no-effect verdict "
                             "applied to the GBM (the banned atoms removed from its features)")
    parser.add_argument("--pr_int_seed", type=int, default=-1, help=">= 0: the pairs shuffled with this seed first")
    parser.add_argument("--pr_int_prec", type=float, default=0.7)
    parser.add_argument("--pr_int_mode", type=str, default="entity", choices=["prec", "pair", "family", "entity", "cause"],
                        help="(default entity since 2026-12-10: stem scope, 2 pairs with brakes match 10 family pairs) prec: drop rules with event precision < --pr_int_prec on the interventional videos; "
                             "pair (2026-12-09): the paired contrast, drop rules whose alarms follow do(distractor) "
                             "while the brakes do not (see --pr_int_pairs)")
    parser.add_argument("--pr_int_agent", type=str, default="ped",
                        help="entity mode: the SUMO id of the intervened agent (its boxes' tube uid ends with -<id>)")
    parser.add_argument("--pr_int_min_inf", type=int, default=2,
                        help="entity mode: pairs with a brake needed before the distractor is called no cause")
    parser.add_argument("--pr_int_max_changed", type=int, default=0,
                        help="entity mode: informative pairs whose brakes may change (0: none)")
    parser.add_argument("--pr_int_on_request", type=str, default="False",
                        help="(2026-12-10) True: run the disagreement analysis (the audit) first and the --pr_int "
                             "interventions only if a pair requests one on --pr_int_class; else none (budget 0)")
    parser.add_argument("--pr_bb_discover", type=str, default="none", choices=["none", "auto", "gbm", "former"],
                        help="(2026-12-21, direction 1 baseline) the BLACK BOX decides whether the --pr_int "
                             "interventions run: the observational model (auto = --pr_baseline_model) ranks the agent "
                             "groups by grouped permutation importance on val; do(--pr_int_class) runs only if that "
                             "class is among the top --pr_bb_top agent groups (else the budget goes elsewhere, no "
                             "ban). Overrides --pr_int_on_request. Use with --pr_gbm_int ban: black box + self-found "
                             "ban, the fair baseline of 'rules discover, black boxes cannot'")
    parser.add_argument("--pr_bb_top", type=int, default=1, help="agent groups the black box may intervene on")
    parser.add_argument("--pr_bb_repeats", type=int, default=3, help="permutations per group")
    parser.add_argument("--pr_int_research", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-12) True: after the entity / family ban, search again without the banned atoms "
                             "and rebuild the kept pool (the same keep test / pruning; the paired contrast again); "
                             "False: only drop the kept rules that use them (the pre-12-12 behaviour)")
    parser.add_argument("--pr_int_class", type=str, default="ped",
                        help="the agent class (atom group) of the entity --pr_int intervenes on")
    parser.add_argument("--pr_int_brakes_first", type=str, default="True",
                        help="True: the pairs with a brake of the head come first (before --pr_int_k)")
    parser.add_argument("--pr_int_atom_p", type=float, default=0.05,
                        help="family mode: an atom follows the distractor if a two-sided sign test over the pairs "
                             "(frames it holds with vs without the distractor; tied pairs left out) has p < this")
    parser.add_argument("--pr_int_ban_scope", type=str, default="stem", choices=["stem", "atom", "group"],
                        help="family mode: ban every atom of a flagged atom's family (stem: the name without cut and "
                             "window, e.g. ped.any:hw<), only the flagged atoms, or every atom of its agent group "
                             "(group: ped.* - the intervened entity's whole description; for scenes where it is the "
                             "only agent of its group). Only agent atoms (veh. ped. cyc. tl.) are banned: a flagged "
                             "ego / bk atom is a measurement the distractor disturbs, reported, not banned")
    parser.add_argument("--pr_int_random_ban", type=int, default=-1,
                        help="(2026-12-15, R1 control) >= 0: entity mode, the distractor no cause - the true ban is "
                             "replaced by a random ban of about the same size (seed = this value): whole stems (scope "
                             "stem; atoms for scope atom) of the same agent groups that do not describe the "
                             "distractor; the paired contrast and the rule deletion check are off, so nothing about "
                             "the distractor is used (does the effect come from removing it or from a smaller "
                             "language?). -1: off")
    parser.add_argument("--pr_int_pairs", type=int, default=2,
                        help="pair mode: drop a rule if |pairs where it alarms more with the distractor - pairs where "
                             "it alarms more without| >= this, over the pairs whose two arms have the same onsets; cause "
                             "mode: see --pr_int_cause_pairs")
    parser.add_argument("--pr_int_cause_family", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-14) cause mode: ban the atom families the dropped rules use unless a rule that "
                             "follows the cause needs them, then search again (--pr_int_research); False: rule-level "
                             "drops only")
    parser.add_argument("--pr_int_cause_rounds", type=int, default=3,
                        help="(2026-12-14) cause families: at most this many re-searches; each bans the families of "
                             "the rules the same pairs contradict in the new pool, until a round bans none")
    parser.add_argument("--pr_int_cause_pairs", type=int, default=1,
                        help="(2026-12-14) cause mode: drop a rule that alarms in the cause-off arm of at least this "
                             "many pairs. Default 1: that arm has no brake by construction, so one alarm there is a "
                             "certain counterexample (with 2, a shortcut variant that alarmed in 1 of 2 pairs survived "
                             "into R on tlc100: flip FA 1.87)")
    parser.add_argument("--pr_envs", type=str, default="",
                        help="rule-level invariance (2026-12-07): comma list of further exps (e.g. sumo_ego_l0) whose "
                             "train / val videos join the search and the keep test as environments of their own; a "
                             "candidate is kept only if in every environment where it fires on >= --pr_env_min_rows "
                             "(weighted) val rows the Wilson upper bound of its precision reaches --pr_min_prec. The "
                             "test (and every full-video stage: timing, events) stays the main exp's")
    parser.add_argument("--pr_states_groups", type=str, default="",
                        help="(2026-12-18) with --pr_states: only the states of these agent groups (comma, e.g. "
                             "veh,cyc = no pedestrian states); '' = all")
    parser.add_argument("--pr_label_gate", type=str, default="",
                        help="(2026-12-18) agent heads: a simulated annotator gates the head's label - det:D (labelled "
                             "from the first frame closer than D m), soft:D:delay_s:drop (random distance in "
                             "[D/2, 3D/2), random start delay, a track never labelled with probability drop); '' = off")
    parser.add_argument("--pr_label_gate_test", type=str, default="gated", choices=["gated", "true"],
                        help="with --pr_label_gate: the test labels gated (the benchmark score) or true (the behaviour)")
    parser.add_argument("--pr_gate_only", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-18) control: rules and baseline use only the target's box height, distance "
                             "and track age (with --pr_track_age True) - does annotation gating explain a head?")
    parser.add_argument("--pr_states", type=str, default="",
                        help="(2026-12-17) state_detect.py spec.json: detected agent states as labels st_<label> (the "
                             "head's own label excluded; kept under --pr_no_labels: perception-only detectors)")
    parser.add_argument("--pr_st_order", type=str, default="True",
                        help="with --pr_states: ever:st_X / seq:st_A->st_B atoms over the last 8 s")
    parser.add_argument("--pr_lit_test", type=str, default="False", choices=["False", "diag", "apply"],
                        help="(2026-12-17) shortcut test of R by natural contrasts: per rule and literal the rule without "
                             "it on the selection's videos; diag: report only; apply: drop redundant literals (the rule "
                             "without it keeps event precision >= hp; R's union too)")
    parser.add_argument("--pr_lt_support", type=int, default=3,
                        help="onsets / episodes the contrast (rest & not L) needs for a verdict")
    parser.add_argument("--pr_env_map", type=str, default="",
                        help="(2026-12-17) environments inside the exp: json {video: {key: group}} (scripts/city_split.py "
                             "--env_out), the group of --pr_env_key per video; the invariance keep test of --pr_envs "
                             "then runs over these groups (unmapped videos: 'unknown')")
    parser.add_argument("--pr_env_key", type=str, default="city", help="the group key of --pr_env_map (city / tod)")
    parser.add_argument("--pr_env_on", type=str, default="val", choices=["val", "pool"],
                        help="the rows of the invariance test per environment: val, or train + val pooled")
    parser.add_argument("--pr_comp_prec_drop", type=float, default=0.0,
                        help="> 0: in the compression an invented rule does not replace a carried (kept) rule whose "
                             "train precision is higher by more than this, unless it covers --pr_comp_cov_gain more "
                             "of the residual onsets (2026-12-09)")
    parser.add_argument("--pr_comp_cov_gain", type=float, default=0.1)
    parser.add_argument("--pr_audit", type=str, default="False",
                        help="candidate-pool audit (2026-12-09, diagnosis only): the reference rules in the pool (ranks "
                             "per ordering and per train fold), competing groups, their Rashomon sets (paired bootstrap "
                             "over val videos), screening off between members")
    parser.add_argument("--pr_audit_ref", type=str, default="",
                        help='json {"true": [{name, rule}], "shortcut": [...], "other": [...]}: the rules to locate '
                             '(synthetic truth)')
    parser.add_argument("--pr_audit_folds", type=int, default=3)
    parser.add_argument("--pr_audit_overlap", type=float, default=0.6, help="cluster_rules min overlap of the groups")
    parser.add_argument("--pr_audit_boot", type=int, default=200)
    parser.add_argument("--pr_audit_alpha", type=float, default=0.05,
                        help="a member is outside the Rashomon set if it scores below the group's best in >= 1 - "
                             "alpha of the bootstrap samples")
    parser.add_argument("--pr_audit_reps", type=int, default=12,
                        help="(2026-12-10) disagreement diagnosis: per competing group, the best rule of each of the this "
                             "many best class signatures (stems, agent stems replaced by their class), all pairs")
    parser.add_argument("--pr_audit_indep", type=float, default=0.3,
                        help="disagreement diagnosis: 'complementary' needs, per rule, >= this share of its detected "
                             "onsets detected by it alone; else it rests on co-occurrence with the other (intervene)")
    parser.add_argument("--pr_audit_min_share", type=float, default=0.5,
                        help="disagreement diagnosis: an explanation competes if it detects >= this share of the val onsets "
                             "of the group's widest explanation (similar amount of data); only competitors are paired")
    parser.add_argument("--pr_cs_cause_agent", type=str, default="",
                        help="(2026-12-11) strongest-shortcut confounding strength: the cause's tube suffix (e.g. pedc); "
                             "its boxes are deleted from the val videos before the candidates are scored")
    parser.add_argument("--pr_cs_exclude", type=str, default="",
                        help="... or / and the cause's atom stems set false (e.g. bk:must_yield,bk:has_priority)")
    parser.add_argument("--pr_cs_top", type=int, default=200, help="candidates paired with the true reference")
    parser.add_argument("--pr_audit_train_support", type=int, default=20,
                        help="disagreement diagnosis: train rows an exclusive region needs for the train verdict")
    parser.add_argument("--pr_audit_support", type=int, default=3,
                        help="val episodes of 'A and not B' needed to judge it (screening off)")
    parser.add_argument("--pr_r_mode", type=str, default="compress", choices=["compress", "precise"],
                        help="how R is built: compress (m-of-n / weighted invention, the target chosen on val) or "
                             "precise (2026-12-09, the user: precision first - the kept rules with val event precision "
                             ">= --pr_hp_prec on >= --pr_hp_videos videos, a greedy cover by them whose union stays at "
                             "that precision, <= --pr_hp_max rules, then a merge of rules that differ only in cuts / "
                             "windows when the merged rule stays at that precision; the completion uses the same bar)")
    parser.add_argument("--pr_hp_prec", type=float, default=0.9)
    parser.add_argument("--pr_bind", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-13) same-agent bound atoms: after a first search over the any atoms, bind the "
                             "literals of one group its candidates combine to one agent (veh.v:{Brake & z<43}) and "
                             "search again (ego heads only)")
    parser.add_argument("--pr_bind_max", type=int, default=300, help="bound literal sets taken from the candidates")
    parser.add_argument("--pr_bind_ext", type=int, default=20,
                        help="the best bound sets each extended by one more state of the same agent (a descriptor)")
    parser.add_argument("--pr_bind_size", type=int, default=3, help="literals per bound atom at most")
    parser.add_argument("--pr_search_cache", type=str, default="True",
                        help="(2026-12-10) reuse the search's candidates (<output root>/_search_cache/<hash>.pkl) when the "
                             "train bits, atom names and search flags are unchanged")
    parser.add_argument("--pr_hp_videos", type=int, default=3, help="videos a precise rule detects an onset in")
    parser.add_argument("--pr_hp_select", type=str, default="",
                        help="(2026-12-10) e.g. 0.9,0.85,0.8,0.75: build the precise R per hp and keep the one with the "
                             "highest val F-beta of event recall / precision (--pr_hp_beta; ties: the higher hp); empty: "
                             "the fixed --pr_hp_prec")
    parser.add_argument("--pr_hp_beta", type=float, default=0.5, help="F-beta of --pr_hp_select (0.5: precision first)")
    parser.add_argument("--pr_full_cache_gb", type=float, default=48,
                        help="(2026-12-17) GB of process_full results kept in memory across the run's passes over the "
                             "same videos (same worker state); 0: off")
    parser.add_argument("--pr_r_pool", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-17) precise R (--pr_r_mode precise): the event precision, videos, new onsets "
                             "and the hp choice over train + val pooled instead of val alone (the candidates are still "
                             "the val-kept rules); against the val winner's curse of the greedy selection")
    parser.add_argument("--pr_hp_min_new", type=int, default=0,
                        help="(2026-12-17) precise R: new (val or pooled) onsets a rule must add to R; 0: "
                             "--pr_min_val_onsets (the keep test's bar stays unchanged)")
    parser.add_argument("--pr_hp_max", type=int, default=12, help="rules of the precision-first R at most")
    parser.add_argument("--pr_rule_list", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-17) precise R: the other val-kept rules (>= --pr_hp_videos videos, pooled event "
                             "precision >= --pr_list_min_prec) as a ranked list below R + timing: extra budget rows "
                             "(timing.budgets_list) and frame AP (frame_ap.rules_list); R + timing's rows unchanged")
    parser.add_argument("--pr_list_max", type=int, default=100, help="rules of the ranked list at most (0: no cap)")
    parser.add_argument("--pr_list_videos", type=int, default=-1,
                        help="videos a list rule detects an onset in (-1: --pr_hp_videos)")
    parser.add_argument("--pr_list_score", type=str, default="max", choices=["max", "noisyor"],
                        help="(2026-12-18) the list's frame score: the best firing rule's precision (max) or the "
                             "evidence of all firing rules, 1 - prod(1 - p) over clusters of near-duplicates (noisyor)")
    parser.add_argument("--pr_list_tau_log", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-19) the list's cut candidates on the -log(1 - score) scale (a saturated noisy-OR "
                             "score near 1 keeps distinct cuts) instead of the score rounded to 3 decimals")
    parser.add_argument("--pr_list_dedup", type=float, default=0.8,
                        help="with --pr_list_score noisyor: rules whose detected onsets overlap this much (Jaccard) "
                             "are one cluster (one piece of evidence)")
    parser.add_argument("--pr_ctx_audit", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-19, diagnosis only, shortcut audit step 5) the context literals (other agents, "
                             "traffic lights; not self: / ego:) used most by R and the ranked list; per literal the test "
                             "onsets and false-alarm minutes split by its presence (any window) and the recall / FA per "
                             "minute of R + T + list and the baseline at their budget-1 val thresholds in each group. "
                             "JSON timing.ctx_audit; summary: scripts/ctx_audit_table.py")
    parser.add_argument("--pr_ctx_top", type=int, default=40, help="--pr_ctx_audit: context literals audited")
    parser.add_argument("--pr_gap_cases", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-19, diagnosis only) per test onset: detected by R + T + list and by the GBM at "
                             "their budget-1 val thresholds, the list rules firing in its window, the GBM's top-gain "
                             "atoms on at its best window frame; JSON onset_cases (det_list_b1, det_gbm_b1, ...) for "
                             "scripts/gap_viz.py")
    parser.add_argument("--pr_faith", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-23, diagnosis only; C1 faithfulness) per system (R + T + list, the GBM) and "
                             "budget, test alarm decisions: is the explanation sufficient (empty scene, other "
                             "contexts) and comprehensive (falsified: alarm gone)? Firing rules vs post-hoc GBM "
                             "explanations (greedy smallest, occlusion top-k); random atoms as control (faith_diag)")
    parser.add_argument("--pr_faith_budgets", type=str, default="1,0.25", help="(--pr_faith) FA/min budgets")
    parser.add_argument("--pr_faith_n", type=int, default=200, help="(--pr_faith) alarm decisions per system, budget")
    parser.add_argument("--pr_faith_ctx", type=int, default=20, help="(--pr_faith) non-alarm contexts (suff_ctx)")
    parser.add_argument("--pr_faith_kmax", type=int, default=30, help="(--pr_faith) cap of the greedy sizes")
    parser.add_argument("--pr_why", type=str, default="",
                        help="(2026-12-23, diagnosis only; C2 grounding, SUMO, head AV-Brake) a why dataset (its name "
                             "next to the dataset, e.g. sumo_maps_v8_why, or a why_events.json): per ego brake of the "
                             "test videos, which candidate object the rules-only system's alarms depend on (object "
                             "taken out of the input, atoms recomputed) vs the injected / but-for causes; the GBM on "
                             "the same atoms as the component swap; lead-first / nearest / random (why_diag)")
    parser.add_argument("--pr_why_budgets", type=str, default="1,0.25", help="(--pr_why) FA/min budgets")
    parser.add_argument("--pr_why_max", type=int, default=0, help="(--pr_why) at most this many events (0: all)")
    parser.add_argument("--pr_cov_diag", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-18, diagnosis only) why the rule list never reaches test onsets the GBM detects: "
                             "per test onset that R and every list rule miss, the first stage that loses it - no "
                             "frame before the onset / a val-kept rule fires but is not in the list / a mined rule "
                             "fires but was dropped on val / no mined rule fires - and whether the GBM detects it at "
                             "its budget-1 val threshold; JSON cov_diag")
    parser.add_argument("--pr_list_min_prec", type=float, default=0.2, help="pooled event precision of a list rule")
    parser.add_argument("--pr_select_metric", type=str, default="det", choices=["det", "rp"],
                        help="the val score of a compression (--pr_target_select): det = the most onsets at val FA/min "
                             "<= --pr_select_budget; rp (2026-12-09) = the highest recall x event precision of a prefix "
                             "of R (within the budget if any prefix is), the chosen prefix becomes R")
    parser.add_argument("--pr_comp_marginal", type=str, default="False",
                        help="True: in the compression an invented rule replaces a carried (kept) rule only if its "
                             "rows beyond the carried rule's have train precision >= --pr_min_prec (2026-12-09)")
    parser.add_argument("--pr_child_seeds", type=int, default=10,   # default since 2026-12-10
                        help="(2026-12-10, the user) > 0: per beam parent, reserve a slot for each cluster seed (at "
                             "most this many, the largest clusters first): the undominated children with a Wilson bound "
                             ">= the parent's precision + --pr_child_seed_gain are clustered by containment (seed = the "
                             "widest; members have >= --pr_child_seed_t of their train onsets inside it); the rest of "
                             "the --pr_children by the bound as before. On sumo_conf2_90 the ~630 precise children of "
                             "'near' form 2 clusters, seeded by the true rule and by 'a pedestrian in view'")
    parser.add_argument("--pr_child_seed_t", type=float, default=0.95)
    parser.add_argument("--pr_child_seed_gain", type=float, default=0.1)
    parser.add_argument("--pr_child_cover", type=int, default=0,
                        help="> 0: this many of a beam parent's --pr_children children are the ones with the most "
                             "positive rows among those with a Wilson bound >= --pr_child_floor (the rest by the bound): "
                             "a cause that covers most onsets at a slightly lower precision is not crowded out by "
                             "hundreds of narrow, perfectly precise children (2026-12-09: the confounding benchmark's "
                             "must-yield ranked 1621 of 2215 children of 'near the stop line')")
    parser.add_argument("--pr_child_floor", type=float, default=0.6)
    parser.add_argument("--pr_child_dominate", type=float, default=1.0,   # strict + seeds: default since 2026-12-10
                        help="> 0 (tau): a beam parent's child is dropped before the --pr_children are chosen if "
                             "another child covers >= tau of its train onsets, at least as many onsets in all, at a "
                             "Wilson bound at least its own (2026-12-09: ~1000 children 'near the stop line & <a "
                             "pedestrian atom>', each a narrower copy of 'a pedestrian in view', crowded out must-yield)")
    parser.add_argument("--pr_child_dom_mode", type=str, default="strict", choices=("relaxed", "strict"),
                        help="relaxed: the rule above (train onsets, tau, Wilson bound; a heuristic: it may drop a "
                             "parent whose extensions would have been better, and of two equivalent children the later); "
                             "strict: TP(r) <= TP(g) and FP(g) <= FP(r) over the train rows, one proper (subgroup "
                             "relevancy: no extension is lost; equivalent children kept; tau unused)")
    parser.add_argument("--pr_child_family", type=int, default=0,
                        help="> 0: a beam parent's children hold at most this many atoms of one family (the name "
                             "without cut and window), so cut / window variants do not fill the --pr_children")
    parser.add_argument("--pr_target_select", type=str, default="0.8:0.7,0.8:0.45,0.65:0.55,0.5:0.45",   # 2026-12-08
                        help="\"t:r,t:r,...\": compress (m-of-n / weighted target t, residual target r) once per pair and "
                             "keep the rule set with the most val onsets at val FA/min <= --pr_select_budget")
    parser.add_argument("--pr_select_budget", type=float, default=1.0)
    parser.add_argument("--pr_min_history", type=int, default=-1,
                        help="onsets earlier than this many frames into a clip are not evaluated (for every model; "
                             "-1: --pr_event_lead, the 2 s detection window; 0: all)")
    parser.add_argument("--pr_complete", type=str, default="auto",
                        help="coverage completion after the compression (auto: ego heads): kept rules added to R "
                             "greedily by the val onsets R misses that they detect, each with marginal val event "
                             "precision >= --pr_min_prec and >= --pr_min_val_onsets new onsets")
    parser.add_argument("--pr_complete_max", type=int, default=20, help="rules the completion adds at most")
    parser.add_argument("--pr_counterex", type=int, default=-1,
                        help="(2026-12-11, confounding benchmark) keep only this many counterexample videos (cause "
                             "without distractor or distractor without cause, by meta/results confound) in train + val "
                             "together, drawn with --pr_counterex_seed; -1: all. The x-axis of the counterexample "
                             "curve (rho 0.9 data, val / test / do-pairs otherwise unchanged)")
    parser.add_argument("--pr_counterex_seed", type=int, default=0)
    parser.add_argument("--pr_split_file", type=str, default="",
                        help="(2026-12-15) a split json {splits: {train, val, test: [video ids]}} instead of the "
                             "dataset's split, e.g. scripts/city_split.py (train San Francisco, test Phoenix)")
    parser.add_argument("--pr_tag", type=str, default="",
                        help="(2026-12-15) a free run label (e.g. sc_lpark_f0_100_ours), written to prim_rules.json "
                             "('tag') and the top of prim_rules.md")
    parser.add_argument("--pr_temporal", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-15) motion over several frames: speed change over 0.5 / 2 s (slow0.5s>1 sudden, "
                             "slow2s>1 gradual, fast2s>1) and 'held at some frame 0.5-2 / 2-4 s ago' of the motion "
                             "states, labels and speed changes (was[20-40):fast2s>1), per group, self: and the ego")
    parser.add_argument("--pr_scene_others", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-15) agent heads: scene atoms over the other agents only (False: the target "
                             "too, the behaviour before 2026-12-15: veh.any: atoms leak the target's own states)")
    parser.add_argument("--pr_drop_atoms", type=str, default="",
                        help="(2026-12-15) regex on atom names: matching atoms are never used by the rule search, "
                             "the GBM / Transformer baseline, the residual or the timing corrector (computed, not "
                             "used), e.g. '^.?(ego:(v|dec)[<>]|self:(v_obj|dec|Brake))' = no own-motion precursors ('.?': a '!')")
    parser.add_argument("--pr_obj_drop", type=str, default="",
                        help="(2026-12-10, B1) perception noise on agents: 'suffix:eps[,suffix:eps]' - per video, with "
                             "probability eps every box of the tubes ending in -suffix is deleted (a missed detection; "
                             "the labels / brakes stay), e.g. pedc:0.1")
    parser.add_argument("--pr_bk_noise", type=float, default=0.0,
                        help="perception noise of the junction control (2026-12-09, the confounding benchmark): per "
                             "video with this probability the control is perceived wrong for the whole video - a "
                             "stop junction as main road (bk:must_yield off, has_priority on) or the main road as a "
                             "stop junction; deterministic per video, the same for the rules, the GBM and every split")
    parser.add_argument("--pr_do_eval", type=str, default="auto", choices=["auto", "True", "False"],
                        help="(2026-12-11) evaluate R and the GBM (its val thresholds) on both arms of every --pr_int "
                             "do-pair (ped0: the intervened entity gone): a rule bound to the distractor fails there; "
                             "auto = on with --pr_int")
    parser.add_argument("--pr_do_eval_max", type=int, default=200, help="do-pairs evaluated at most (0: all)")
    parser.add_argument("--pr_do_eval_from", type=str, default="",
                        help="a do-pair dataset to evaluate on only (default --pr_int); e.g. the no-intervention run, "
                             "whose rules never saw the pairs")
    parser.add_argument("--pr_tl_noise", type=float, default=0.0,
                        help="(2026-12-11, V2) perception noise on the cause: per video with this probability the ego's "
                             "red light is missed for the whole video (the signal head's Red / Amber labels read Green, "
                             "bk:must_yield from the light off, bk:has_priority on); deterministic per source video")
    parser.add_argument("--pr_trace", type=str, default="",
                        help="json {rules: [{name, rule: [atoms]}]}: where each rule drops out (search beam / "
                             "children, keep test, near-copy pruning); a section of the report")
    parser.add_argument("--pr_env_min_rows", type=float, default=40,
                        help="weighted val rows a rule fires on in an environment before the environment tests it")
    parser.add_argument("--pr_env_rank", type=str, default="True",
                        help="True: near copies are pruned in the order (environments with a covered val onset, "
                             "bound): a rule that holds in more environments wins over its shortcut twin")
    parser.add_argument("--pr_min_onsets", type=int, default=5, help="train onsets a candidate covers")
    parser.add_argument("--pr_min_prec", type=float, default=0.7, help="val precision of a kept rule")
    parser.add_argument("--pr_min_val_onsets", type=int, default=2)
    parser.add_argument("--pr_keep_test", type=str, default="binom", choices=("binom", "wilson"),
                        help="a candidate's val evidence beyond precision and onsets: binom (2026-12-07, default) = "
                             "significantly above the base rate (one-sided binomial, Benjamini-Hochberg over all "
                             "candidates at --pr_fdr; a rare but precise rule (3 of 3 onsets) passes); wilson = the Wilson "
                             "lower bound >= --pr_min_lb (it drops every rule with few onsets)")
    parser.add_argument("--pr_fdr", type=float, default=0.05, help="false discovery rate of --pr_keep_test binom")
    parser.add_argument("--pr_alpha1", type=float, default=0.001,
                        help="p-value of a single later check (invented rules) under --pr_keep_test binom")
    parser.add_argument("--pr_jaccard", type=float, default=0.8)
    parser.add_argument("--pr_baseline", type=str, default="True")
    parser.add_argument("--pr_show", type=int, default=60, help="kept rules listed in the report")
    parser.add_argument("--pr_invent", type=str, default="True", help="compress the kept rules (predicate invention)")
    parser.add_argument("--pr_target_prec", type=float, default=0.8, help="train precision of an invented rule")
    parser.add_argument("--pr_evidence", type=int, default=5, help="evidence atoms of an invented predicate at most")
    parser.add_argument("--pr_rules_per_cluster", type=int, default=5)
    parser.add_argument("--pr_cores", type=int, default=8, help="core candidates per step (most frequent atoms)")
    parser.add_argument("--pr_pool", type=int, default=60, help="evidence atoms per cluster (most frequent)")
    parser.add_argument("--pr_min_lb", type=float, default=0.5,
                        help="Wilson lower bound of the val precision over the val onsets a rule covers")
    parser.add_argument("--pr_event_lead", type=int, default=20, help="frames before an onset an alarm detects it")
    parser.add_argument("--pr_episode_gap", type=int, default=5, help="alarm frames this close form one episode")
    parser.add_argument("--pr_bound_cores", type=int, default=3, help="core candidates per cluster with bound atoms")
    parser.add_argument("--pr_residual", type=str, default="True",
                        help="residual invention (p5): weak cues enriched before the onsets rule set A misses")
    parser.add_argument("--pr_res_rounds", type=int, default=15, help="residual rules at most")
    parser.add_argument("--pr_res_pool", type=int, default=40, help="enriched evidence atoms per round")
    parser.add_argument("--pr_res_cores", type=int, default=10, help="core candidates per round")
    parser.add_argument("--pr_res_evidence", type=int, default=8, help="evidence atoms of a residual predicate")
    parser.add_argument("--pr_res_prec", type=float, default=0.7,
                        help="train and val precision of a residual rule (judged at last by the events / FA/min)")
    parser.add_argument("--pr_latent", type=str, default="False",
                        help="latent_cues: factors of the weak cues before the onsets A misses, their truth match, "
                             "conditional independence given truth / factors (causal check)")
    parser.add_argument("--pr_lat_k", type=int, default=6, help="latent factors")
    parser.add_argument("--pr_truth", type=str, default="False",
                        help="upper-bound analysis: SUMO world quantities of the ego x deciles as atoms (wq:, tier C)")
    parser.add_argument("--pr_bk", type=str, default="auto",
                        help="background knowledge atoms bk: (traffic law: must yield / has priority / pedestrian "
                             "priority; navigation: the route, the distance / time to the junction), grounded by SUMO "
                             "truth; auto (default since 2026-12-06): on for SUMO datasets (meta/world + meta/maps.json)")
    parser.add_argument("--pr_keep_event", type=str, default="auto",   # auto (2026-12-08): True for ego heads
                        help="keep rules by their val EVENT precision (alarm episodes, as the final evaluation) instead "
                             "of the frame precision: a rule for a situation fires on more frames than the 5 before an "
                             "onset")
    parser.add_argument("--pr_window", type=int, default=0,
                        help="frames predicted ahead (positives: an onset in the next W frames after the min lead); 0 "
                             "(default since 2026-12-07): the whole detection window, --pr_event_lead - min lead "
                             "(2 s - 0.5 s = 15 frames), so the training target is what the evaluation counts")
    parser.add_argument("--pr_agent_concepts", type=str, default="",
                        help="agent_concepts spec.json: learned agent concepts as agent labels c:... (tier B)")
    parser.add_argument("--pr_timing", type=str, default="False",
                        help="timing corrector: the rules (set R) say THAT the head will start, a gradient-boosted "
                             "model on the context history says WHEN (armed by an R alarm in the last --pr_tm_hold)")
    parser.add_argument("--pr_tm_hold", type=int, default=60, help="frames an R alarm keeps the corrector armed")
    parser.add_argument("--pr_tm_top", type=int, default=300, help="context atoms (most enriched) of the corrector")
    parser.add_argument("--pr_tm_rules", type=str, default="True",
                        help="with --pr_timing: also timing RULES (the corrector's features as binary atoms, the head "
                             "rules' beam search on the armed frames, kept greedily on val at FA/min <= R's)")
    parser.add_argument("--pr_tm_cands", type=int, default=400, help="timing-rule candidates checked on val")
    parser.add_argument("--pr_scorecard", type=str, default="True",
                        help="scorecards: integer points over <= 4 / 6 / 8 / 12 literals (R's alarm one of them; L1 "
                             "logistic selection, rounded weights), alarm when the sum reaches a threshold (val: the "
                             "most onsets at FA/min <= R's); vs the GBM at the same test FA/min")
    parser.add_argument("--pr_sc_pool", type=int, default=300, help="candidate literals of the cards (most enriched)")
    parser.add_argument("--pr_sc_points", type=int, default=5, help="points of the strongest literal")
    parser.add_argument("--pr_tm_max", type=int, default=30, help="timing rules kept at most")
    parser.add_argument("--pr_ext", type=str, default="",
                        help="alarm_eval --ae_export json: other models' per-frame scores (AtomFormer, rule-lab rules) "
                             "of the head, evaluated with the same events at the FA/min of R (and of R + timing)")
    parser.add_argument("--pr_hyp", type=str, default="",
                        help="hypothesis rules (json) evaluated per split and cause: diagnosis only, not learned; "
                             "wq:<quantity><op><cut> atoms need --pr_truth True")
    parser.add_argument("--pr_inv", type=str, default="",
                        help="concept_loop spec.json: invented predicates (ORs of rules over the primitives) as atoms")
    parser.add_argument("--pr_extra", type=str, default="",
                        help="concept_lag spec.json: extra atoms (windowed scene / concept quantities; p4)")
    parser.add_argument("--pr_abk", type=str, default="auto",
                        help="agent heads (--pr_head Car:Brake): the ego's background knowledge transferred to the "
                             "target agent as abk: atoms (right of way of its arm, distance / time to its stop line, "
                             "required deceleration, headway / TTC to its lead, conflicts near it; SUMO truth, tier C); "
                             "auto: on with bk:")
    parser.add_argument("--pr_min_lead", type=int, default=0,
                        help="frames an alarm must come before the onset to detect it (e.g. 5: >= 0.5 s warning; the "
                             "last frames before an onset count neither as a detection nor as a false alarm)")
    parser.add_argument("--pr_label_delay", type=int, default=0,
                        help="(2026-12-15) detection of the current state: the head's label series shifted this many "
                             "frames later, so an alarm in [o + D - event_lead, o + D) detects the onset o (20 with "
                             "the default event lead: an alarm in the first 2 s of the action); the target's own "
                             "action labels are then dropped from the atoms (--pr_own_labels)")
    parser.add_argument("--pr_no_labels", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16) perception-only inputs: drop every annotated label atom (actions, locations, "
                             "traffic-light colours, the ego's labels) for the rules and the baselines; boxes, tracks, "
                             "classes, lidar quantities and the ego's odometry stay")
    parser.add_argument("--pr_abstract", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-22) predicate invention for readability after the search: R + the ranked "
                             "list rewritten into fewer rules over invented predicates (drop unneeded literals, widen "
                             "a literal to its stem's variants, merge rules equal but for one slot, select by "
                             "description length on the selection evidence; rule_abstract.py)")
    parser.add_argument("--pr_abs_eps", type=float, default=0.05,
                        help="--pr_abstract: a list rule may lose this much pooled precision (R rules keep hp)")
    parser.add_argument("--pr_abs_list", type=str, default="cover", choices=["cover", "all"],
                        help="--pr_abstract: the list keeps the abstract rules that detect a new selection onset "
                             "(cover) or all of them (all)")
    parser.add_argument("--pr_abs_merge", type=str, default="coherent", choices=["coherent", "any"],
                        help="--pr_abstract (v2, 2026-12-22): rules merge only into a coherent predicate (one subject, "
                             "<= --pr_abs_max_stems stems); any = v1 (every merge that keeps the bar)")
    parser.add_argument("--pr_abs_max_stems", type=int, default=3, help="--pr_abstract: stems of a merged predicate")
    parser.add_argument("--pr_abs_max_pool", type=int, default=1500,
                        help="--pr_abstract: list rules taken into the abstraction at most (by pooled precision)")
    parser.add_argument("--pr_intent", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-22, agent heads, SUMO) ORACLE: the target vehicle's route turn at the junction "
                             "(int:left / int:right / int:straight while before / in it; from its future roads) - the "
                             "predictability ceiling of the information ablation (scripts/sumo_info.sh, O)")
    parser.add_argument("--pr_keep_labels", type=str, default="",
                        help="(2026-12-22, with --pr_no_labels) comma list of label names kept as atoms (e.g. the "
                             "indicators IncatLft,IncatRht,HazLit or the light colours Red,Green): which annotated "
                             "information a forecast needs (scripts/sumo_info.sh)")
    parser.add_argument("--pr_sel_diag", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-16, with --pr_r_mode precise) diagnosis only: why the precise R misses onsets - "
                             "the kept rules that detect val onsets R misses, the reason each is not in R, and their "
                             "test events (reported, never used); JSON r_select_diag")
    parser.add_argument("--pr_sel_diag_top", type=int, default=40, help="rules listed by --pr_sel_diag")
    parser.add_argument("--pr_own_labels", type=str, default="auto", choices=["auto", "drop", "keep"],
                        help="(2026-12-15) the target's own action labels as atoms (ego heads: every ego:<AV label>; "
                             "agent heads: self:<action label or family>; with their ranges, past and negations; the "
                             "location labels stay): drop = never used (as --pr_drop_atoms); auto: drop when "
                             "--pr_label_delay > 0 (they would state the label itself)")
    parser.add_argument("--pr_max_early", type=int, default=-1,
                        help="frames an alarm episode may begin before the onset it detects (0: no limit; -1 auto: 50 "
                             "for agent heads, where one alarm over a whole track would otherwise count, 0 for ego)")
    parser.add_argument("--pr_cascade", type=str, default="",
                        help="multi-step reasoning: cascade_spec.json of an agent-head run (e.g. --pr_head veh:Brake): "
                             "its rules R predict per agent that it will start the label soon -> agent label "
                             "p:<label> (veh.lead:p:Brake, ...) in this run's language")
    parser.add_argument("--pr_ego_speed", type=str, default="auto", choices=("auto", "boxes", "none", "odom"),
                        help="the ego's speed for the headway / object speed atoms: auto = odometry with bk: (SUMO), "
                             "else estimated from the boxes (standing vehicles' closing speed; ROAD++); boxes = always "
                             "the estimate (the ROAD++ setting on SUMO); none = unknown; odom (2026-12-22) = SUMO's "
                             "odometry also without bk: (as ROAD++'s Waymo speed)")
    parser.add_argument("--pr_wod3d", type=str, default="",
                        help="(2026-12-15) ROAD++: folder of scripts/wod3d.py (Waymo v2 vehicle pose + lidar boxes per "
                             "video): measured depth / lateral offset / own lane / closing / TTC / object speed / ego "
                             "speed over the box estimates, + agent and ego deceleration states (dec>, ego:v<, "
                             "ego:dec>). Tier A (sensors, not the video)")
    parser.add_argument("--pr_heading", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16, with --pr_wod3d) the agents' orientation from their lidar boxes as states of "
                             "every agent: yaw rate in the world frame (yaw_l>c / yaw_r>c rad/s: turning left / right) "
                             "and heading relative to the ego (hd_same / hd_opp / hd_left / hd_right)")
    parser.add_argument("--pr_two_sided", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16) the other side of the one-sided metric ladders as states of every agent "
                             "(the quantities exist, the atoms were missing): opening>c (the distance to the ego grows, "
                             "m/s), dist_steady (|closing| < 0.5 m/s), v_obj>=c (the agent itself moves), acc>c (it "
                             "speeds up; with --pr_wod3d)")
    parser.add_argument("--pr_calib_frac", type=float, default=0.0,
                        help="(2026-12-18) share of the val videos held out as a calibration split: the FA/min budget "
                             "thresholds of R + timing, the rule list and the GBM are chosen on it, every rule choice on "
                             "the rest of val (val FA under-estimated test FA: the list rules are kept on val); 0 = off")
    parser.add_argument("--pr_ego_yaw", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-18) the ego's measured yaw rate (Waymo) as states: yaw_l>c / yaw_r>c / straight")
    parser.add_argument("--pr_ego_kin", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-18) the ego's measured speed / acceleration (Waymo, needs --pr_wod3d) as "
                             "two-sided states with held-for windows, like an agent's self: ladders")
    parser.add_argument("--pr_track_age", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16) how long every agent has been visible as states: age<c / age>=c (c = 1, 2, "
                             "4, 8 s; frames since its current visible run began, gaps <= 1 s joined) - just entered "
                             "the view / came out of an occlusion vs. tracked for a while")
    parser.add_argument("--pr_order", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16) order states without fixed windows, per agent: ever:X (X held in the last "
                             "8 s) for heading / side / turn states, seq:A->B (A before B, both in the last 8 s) for "
                             "pairs of hd_same/opp/left/right, left_of_me, right_of_me, yaw_l>0.1, yaw_r>0.1")
    parser.add_argument("--pr_past_pose", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16, with --pr_temporal) the past of the pose states - heading relative to the "
                             "ego (hd_*) and side (left_of_me, right_of_me, in_lane, out_lane) - as was[a-b): atoms, "
                             "and a third past window [40-80) frames: orders like 'crossed from the right, turned, "
                             "now moves away'")
    parser.add_argument("--pr_window_fix", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16, the user) with --pr_r_mode precise: supplementary rules of R where one "
                             "literal's state holds but with another duration than the rule's window (mined on train, "
                             "accepted by R's val test; the rule with that window joins R)")
    parser.add_argument("--pr_wfix_max", type=int, default=12, help="--pr_window_fix: at most this many supplements")
    parser.add_argument("--pr_viz_spec", type=str, default="",
                        help="(2026-12-16) no search: failure clips of a finished agent-head run - its cascade_spec.json "
                             "(R, vocabulary, cuts), or 'auto' = the latest sync run with this --pr_tag; run with the "
                             "run's own flags (the atoms must match). Missed onsets (FN), false episodes (FP), a few "
                             "detections (TP) of the test videos as mp4: the video with the target's box (left), its "
                             "active states and how long each has held (right), a timeline (bottom)")
    parser.add_argument("--pr_viz_num", type=int, default=12, help="--pr_viz_spec: clips per kind FN / FP (random)")
    parser.add_argument("--pr_viz_tp", type=int, default=4, help="--pr_viz_spec: clips of detected onsets (TP)")
    parser.add_argument("--pr_viz_tp_diverse", type=str, default="True", choices=["True", "False"],
                        help="(2026-12-17) --pr_viz_spec: the TP clips cover as many rules of R as possible (each clip "
                             "detected by a rule no earlier clip shows), then random")
    parser.add_argument("--pr_viz_fps", type=int, default=4, help="--pr_viz_spec: playback frames per second (data: 10)")
    parser.add_argument("--pr_viz_seed", type=int, default=0)
    parser.add_argument("--pr_refine", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-16, the user) learn the thresholds of the found rules: the search runs on the "
                             "coarse ladders, then each literal of a candidate moves to the cut of its fine ladder "
                             "(same subject, quantity, comparison and window) with the best train Wilson bound")
    parser.add_argument("--pr_refine_top", type=int, default=10000,
                        help="candidates refined: the best by the train bound (0: all)")
    parser.add_argument("--pr_refine_passes", type=int, default=3,
                        help="coordinate-ascent passes over a candidate's literals (stops early without a move)")
    parser.add_argument("--pr_min_box_h", type=float, default=0.0,
                        help="(2026-12-15) drop a road user's frames whose box is lower than this share of the image "
                             "height (far small objects; traffic lights kept); 0.03 ~ beyond ~80 m (the lidar labels)")
    parser.add_argument("--pr_atom_rates", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-22, real to sim) store per split the rate of every atom in the positive and the "
                             "negative rows (json atom_rates): the method-free language check across datasets")
    parser.add_argument("--pr_gbm_export", type=str, default="False", choices=["True", "False"],
                        help="(2026-12-23, real to sim) pickle the GBM baseline to <output_dir>/models and record it "
                             "with its feature atoms (json gbm_export): --pr_apply_from then also transfers the GBM")
    parser.add_argument("--pr_apply_from", type=str, default="",
                        help="(2026-12-22, real to sim G5) another run's prim_rules.json: its R and ranked list "
                             "evaluated on this dataset's val / test (nothing learned; the run ends there). Use the "
                             "source's GEO cuts (--pr_geo_cuts_from) and language flags")
    parser.add_argument("--pr_geo_cuts_from", type=str, default="",
                        help="(2026-12-22, real to sim) the metric GEO cuts of another run (its prim_rules.json, a "
                             "json dict or its log): the same atom names on another dataset; overrides --pr_geo_cuts")
    parser.add_argument("--pr_geo_cuts", type=str, default="quantile", choices=("quantile", "fixed"),
                        help="the cuts of the metric GEO quantities (TTC, closing, object speed, headway, depth, "
                             "lateral offset / speed): quantile = the quantiles GEO_LEVELS of the train agents "
                             "(2026-12-07, default); fixed = the hand ladders")
    parser.add_argument("--pr_threads", type=int, default=8,
                        help="OpenMP threads of the main process (the GBM; several runs at once oversubscribe)")
    args = utils_pipe.parse_args(parser)
    args = config.machine_setup(args)
    os.environ["PR_EGO_SPEED"] = args.pr_ego_speed       # read by the workers (add_headway)
    global W3D, GEO, MIN_BOX_H, SCENE_OTHERS, TEMPORAL, HEADING, TWO_SIDED, REFINE, TRACK_AGE, ORDER, ST_ORDER, EGO_KIN, EGO_YAW
    TWO_SIDED = args.pr_two_sided == "True"
    os.environ["PR_TWO_SIDED"] = args.pr_two_sided           # the workers (GEO at import)
    TRACK_AGE = args.pr_track_age == "True"
    os.environ["PR_TRACK_AGE"] = args.pr_track_age           # the workers (GEO at import)
    EGO_KIN = args.pr_ego_kin == "True"
    os.environ["PR_EGO_KIN"] = args.pr_ego_kin               # the workers (names / columns)
    EGO_YAW = args.pr_ego_yaw == "True"
    os.environ["PR_EGO_YAW"] = args.pr_ego_yaw
    GEO = build_geo()
    HEADING = args.pr_heading == "True"
    os.environ["PR_HEADING"] = args.pr_heading               # the workers (GEO at import)
    if HEADING and not args.pr_wod3d:
        print("[Prim] --pr_heading True needs --pr_wod3d (the lidar boxes): no orientation states", flush=True)
    TEMPORAL = args.pr_temporal == "True"
    os.environ["PR_TEMPORAL"] = args.pr_temporal             # the workers
    global PAST_POSE, PAST_FAMS, PAST_WINS
    if args.pr_past_pose == "True" and not PAST_POSE:
        if not TEMPORAL:
            raise SystemExit("[Prim] --pr_past_pose needs --pr_temporal True (the was[a-b): atoms)")
        PAST_POSE = True
        PAST_FAMS = PAST_FAMS + POSE_FAMS
        PAST_WINS = PAST_WINS + ((40, 80),)
    os.environ["PR_PAST_POSE"] = args.pr_past_pose           # the workers (at import)
    global FULL_CACHE_GB
    FULL_CACHE_GB = args.pr_full_cache_gb
    ORDER = args.pr_order == "True"
    ST_ORDER = args.pr_st_order == "True" and bool(args.pr_states)
    os.environ["PR_ST_ORDER"] = str(ST_ORDER)
    os.environ["PR_ORDER"] = args.pr_order                   # the workers
    SCENE_OTHERS = args.pr_scene_others == "True"
    os.environ["PR_SCENE_OTHERS"] = args.pr_scene_others     # the workers
    if args.pr_min_box_h > 0:        # the workers read it at import
        MIN_BOX_H = args.pr_min_box_h
        os.environ["PR_MIN_BOX_H"] = str(args.pr_min_box_h)
    if args.pr_wod3d:                # (2026-12-15) before the workers start: they build GEO / the names at import
        W3D = os.environ["PR_WOD3D"] = args.pr_wod3d
        GEO = build_geo()
    global MAX_EARLY, MIN_LEAD, LEAD0, NEG_AFTER, WINDOW, MIN_HISTORY, BK_NOISE, LABEL_DELAY
    ego_head = agent_head(args.pr_head) is None
    BK_NOISE = args.pr_bk_noise
    os.environ["PR_BK_NOISE"] = str(BK_NOISE)           # the workers (bk_cols)
    os.environ["PR_OBJ_DROP"] = args.pr_obj_drop        # the workers (_video_rows)
    os.environ["PR_TL_NOISE"] = str(args.pr_tl_noise)   # the workers (_video_rows, bk_cols)
    MIN_HISTORY = args.pr_event_lead if args.pr_min_history < 0 else args.pr_min_history
    os.environ["PR_MIN_HISTORY"] = str(MIN_HISTORY)      # the workers (process_full)
    if args.pr_complete == "auto":
        args.pr_complete = "True" if ego_head else "False"
    if args.pr_keep_event == "auto":    # the event keep test and the compression chosen on val: ego heads (one unit
        args.pr_keep_event = "True" if ego_head else "False"      # per video; agent heads: per track)
    if not ego_head and args.pr_target_select:
        args.pr_target_select = ""
    MIN_LEAD = LEAD0 = max(args.pr_min_lead, 0)
    os.environ["PR_MIN_LEAD"] = str(LEAD0)               # the workers' target window (rows_of)
    LABEL_DELAY = max(args.pr_label_delay, 0)
    if MIN_LEAD and args.pr_event_lead <= MIN_LEAD:     # (2026-12-15: the 3l / rpl runs had [o - 20, o - 20) = no
        raise SystemExit(f"[Prim] --pr_min_lead {MIN_LEAD} >= --pr_event_lead {args.pr_event_lead}: the detection "
                         f"window [o - lead, o - min lead) is empty (recall 0 by construction); e.g. --pr_event_lead "
                         f"{MIN_LEAD + 20} for alarms 2-4 s ahead")
    os.environ["PR_LABEL_DELAY"] = str(LABEL_DELAY)      # the workers (_video_rows)
    NEG_AFTER = max(20, WINDOW + LEAD0)
    MAX_EARLY = args.pr_max_early if args.pr_max_early >= 0 else (50 if agent_head(args.pr_head) else 0)
    if args.pr_window <= 0:             # the training target = the detection window (the user, 2026-12-07)
        args.pr_window = max(5, args.pr_event_lead - LEAD0)
    if args.pr_window > 0:              # this process and the (forked or spawned) workers
        os.environ["PR_WINDOW"] = str(args.pr_window)
        WINDOW, NEG_AFTER = args.pr_window, max(20, args.pr_window + LEAD0)
    if args.pr_hyp and not Path(args.pr_hyp).exists():     # a repo-relative path inside the container
        args.pr_hyp = str(Path(__file__).resolve().parents[2] / args.pr_hyp)
    from threadpoolctl import threadpool_limits
    _limit = threadpool_limits(args.pr_threads)
    t0 = time.time()
    dataset = Path(args.dataset_path)
    labels_json = json.loads((dataset / "gt" / "label.json").read_text())
    if args.pr_calib_exclude:            # (2026-12-15) the workers read it
        os.environ["PR_CALIB_EXCLUDE"] = args.pr_calib_exclude
        print(f"[Prim] tubes *-{args.pr_calib_exclude} excluded from the horizon / ego speed estimates", flush=True)
    if args.pr_split_file:              # (2026-12-15) e.g. a city split (scripts/city_split.py)
        split = json.loads(Path(args.pr_split_file).read_text())["splits"]
        print(f"[Prim] split: {args.pr_split_file}: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()),
              flush=True)
    else:
        split = load_split(args.output_dir, dataset)
    paths = {s: [str(dataset / "gt" / f"{v}_gt.json") for v in sorted(split[s])[:args.pr_videos or None]
                 if (dataset / "gt" / f"{v}_gt.json").exists()] for s in ("train", "val", "test")}
    if args.pr_calib_frac > 0:      # (2026-12-18) a calibration split held out of val: only the budget thresholds
        calib_ = [p_ for p_ in paths["val"]        # (R + timing, list, GBM) are chosen on it - every rule choice
                  if zlib.crc32(Path(p_).name.encode()) % 1000 < args.pr_calib_frac * 1000]   # (keep test, R, list)
        paths["val"] = [p_ for p_ in paths["val"] if p_ not in set(calib_)]                  # used val, which then
        paths["calib"] = calib_                                                              # under-estimated test FA
        print(f"[Prim] --pr_calib_frac {args.pr_calib_frac}: {len(calib_)} val videos held out for the budget "
              f"thresholds, {len(paths['val'])} left for rule selection", flush=True)
    if args.pr_label_gate:          # (2026-12-18) simulated annotator bias on the head's label (SUMO: truth known)
        os.environ["PR_LABEL_GATE"] = args.pr_label_gate
        os.environ["PR_LABEL_GATE_TRUE"] = ",".join(Path(p_).name[:-len("_gt.json")] for p_ in paths["test"]) \
            if args.pr_label_gate_test == "true" else ""
        print(f"[Prim] --pr_label_gate {args.pr_label_gate}: train / val labels gated by a simulated annotator; test "
              f"labels {'TRUE (ungated)' if args.pr_label_gate_test == 'true' else 'gated'}", flush=True)
    cx_info = None
    if args.pr_counterex >= 0:      # (2026-12-11) the counterexample curve: thin out the decorrelated videos
        def _conf(p_):
            r_ = dataset / "meta" / "results" / (Path(p_).name[:-len("_gt.json")] + ".json")
            c_ = json.loads(r_.read_text()).get("confound") if r_.exists() else None
            return c_
        pool_, n_conf = [], 0
        for s_ in ("train", "val"):
            for p_ in paths[s_]:
                c_ = _conf(p_)
                if c_ is not None:
                    n_conf += 1
                    if bool(c_["cause"]) != bool(c_["distractor"]):
                        pool_.append(p_)
        if not n_conf:
            raise SystemExit("--pr_counterex: no confound records in meta/results (not a confounding benchmark)")
        keep_ = set(random.Random(args.pr_counterex_seed).sample(pool_, min(args.pr_counterex, len(pool_))))
        drop_ = set(pool_) - keep_
        cx_info = {"available": len(pool_), "kept": len(keep_), "seed": args.pr_counterex_seed,
                   "kept_train": sum(p_ in keep_ for p_ in paths["train"]),
                   "kept_val": sum(p_ in keep_ for p_ in paths["val"])}
        for s_ in ("train", "val"):
            paths[s_] = [p_ for p_ in paths[s_] if p_ not in drop_]
        cd_ = Counter()                     # the effective rho of the thinned train split: P(D | C), P(not D | not C)
        for p_ in paths["train"]:
            c_ = _conf(p_)
            if c_ is not None:
                cd_[(bool(c_["cause"]), bool(c_["distractor"]))] += 1
        pdc = cd_[(True, True)] / max(cd_[(True, True)] + cd_[(True, False)], 1)
        pnn = cd_[(False, False)] / max(cd_[(False, False)] + cd_[(False, True)], 1)
        cx_info.update(rho_eff=round((pdc + pnn) / 2, 4), p_d_given_c=round(pdc, 4), p_nd_given_nc=round(pnn, 4))
        print(f"[Prim] --pr_counterex {args.pr_counterex}: {len(keep_)} of {len(pool_)} counterexample videos kept "
              f"(train {cx_info['kept_train']}, val {cx_info['kept_val']}); train {len(paths['train'])}, val "
              f"{len(paths['val'])} videos; effective train rho {cx_info['rho_eff']:.3f} (P(D|C) {pdc:.3f}, "
              f"P(not D|not C) {pnn:.3f})", flush=True)
    ego_labels = [a for a in labels_json["av_action_labels"] if a != args.pr_head]
    viz_spec = viz_spec_path = None
    if args.pr_viz_spec:        # (2026-12-16) failure clips of a finished run: its vocabulary, cuts and R (no search)
        viz_spec_path = find_viz_spec(args)
        viz_spec = json.loads(viz_spec_path.read_text())
        if viz_spec["head"] != args.pr_head:
            raise SystemExit(f"[Prim] --pr_viz_spec {viz_spec_path}: head {viz_spec['head']} != {args.pr_head}")
        print(f"[Prim] --pr_viz_spec: {viz_spec_path} ({len(viz_spec['rules'])} rules of R)", flush=True)
    # the label vocabulary per group (labels seen on a group in >= MIN_LABEL_FRAMES frames of 300 train videos)
    _init(labels_json, {}, ego_labels, args.pr_head, args.pr_neg_keep, [])
    if viz_spec is not None:
        vocab = {g: list(v) for g, v in viz_spec["vocab"].items()}
    else:
        with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                 initargs=(labels_json, {}, ego_labels, args.pr_head, args.pr_neg_keep, [])) as ex:
            cnt = sum(ex.map(label_counts, paths["train"][:300], chunksize=8), Counter())
        vocab = {g: sorted(n for (gg, n), c in cnt.items() if gg == g and c >= MIN_LABEL_FRAMES) for g in GROUPS}
    ac = json.loads(Path(args.pr_agent_concepts).read_text()) if args.pr_agent_concepts else None
    if ac:              # the learned agent concepts join their group's label vocabulary
        for it in ac["labels"]:
            vocab.setdefault(it["group"], [])
            if it["label"] not in vocab[it["group"]]:
                vocab[it["group"]] = vocab[it["group"]] + [it["label"]]
    if args.pr_states:          # (2026-12-17) the detected states join their group's label vocabulary
        sp_ = json.loads(Path(args.pr_states).read_text())
        own_ = args.pr_head.split(":", 1)[1] if ":" in args.pr_head else ""
        excl_ = [f"st_{own_}"] if own_ else []
        n_st = 0
        grp_ = set(args.pr_states_groups.split(",")) if args.pr_states_groups else None
        for it in sp_["states"]:
            if it["name"] in excl_ or (grp_ is not None and it["group"] not in grp_):
                continue
            vocab.setdefault(it["group"], [])
            if it["name"] not in vocab[it["group"]]:
                vocab[it["group"]] = vocab[it["group"]] + [it["name"]]
                n_st += 1
        os.environ["PR_STATES"] = args.pr_states
        os.environ["PR_STATES_EXCL"] = ",".join(excl_)
        print(f"[Prim] states (--pr_states {args.pr_states}): {n_st} detected agent states as labels st_*"
              + (f" (own label excluded: {excl_[0]})" if excl_ else "") + "; order atoms over them: "
              + args.pr_st_order, flush=True)
    cascade = json.loads(Path(args.pr_cascade).read_text()) if args.pr_cascade else None
    if cascade is not None and not cascade.get("rules"):
        print(f"[Prim] cascade: the agent run kept no rules ({cascade['head']}): no p: label", flush=True)
        cascade = None
    if cascade:                 # the predicted agent label joins its group's vocabulary
        g_c = head_group(agent_head(cascade["head"]))
        lab_c = "p:" + cascade["head"].split(":", 1)[1]
        vocab[g_c] = vocab.get(g_c, []) + [lab_c]
        print(f"[Prim] cascade: {len(cascade['rules'])} agent rules of {cascade['head']} (test R: "
              f"{cascade.get('R_test')}) -> label {g_c}:{lab_c}", flush=True)
    if viz_spec is not None and viz_spec.get("geo_cuts"):      # the run's cuts
        set_geo_cuts(viz_spec["geo_cuts"])
        os.environ["PR_GEO_CUTS"] = json.dumps(viz_spec["geo_cuts"])
    elif args.pr_geo_cuts_from:             # (2026-12-22, real to sim G2) another run's cuts: the same atom names
        gcuts = load_geo_cuts(args.pr_geo_cuts_from)
        set_geo_cuts(gcuts)
        os.environ["PR_GEO_CUTS"] = json.dumps(gcuts)
        print(f"[Prim] GEO cuts from {args.pr_geo_cuts_from} (--pr_geo_cuts_from): "
              + "; ".join(f"{k} {v}" for k, v in gcuts.items()), flush=True)
    elif args.pr_geo_cuts == "quantile":       # the metric GEO cuts from the train agents (before any atom name)
        from src.exp_roadpp import concept_loop as _cl
        bk0 = args.pr_bk == "True" or (args.pr_bk == "auto" and (dataset / "meta" / "world").exists()
                                        and (dataset / "meta" / "maps.json").exists())
        tr0 = None
        if bk0:
            tr0 = {"world_dir": str(dataset / "meta" / "world"), "dataset": str(dataset), "cands": [],
                   "cache_dir": str(args.output_dir.parent / "concept_truth_cache" / _cl.VERSION / args.exp)}
            Path(tr0["cache_dir"]).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                 initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, [], (),
                                           None, None, None, tr0, bk0)) as ex:
            smp = {}
            for d_ in ex.map(geo_sample, paths["train"][:300], chunksize=8):
                for k, v in d_.items():
                    smp.setdefault(k, []).append(v)
        smp = {k: np.concatenate(v) for k, v in smp.items()}
        gcuts = geo_cuts(smp)
        set_geo_cuts(gcuts)
        os.environ["PR_GEO_CUTS"] = json.dumps(gcuts)     # the workers (spawned or forked later) build the same GEO
        print("[Prim] GEO cuts (train quantiles): " + "; ".join(f"{k} {v}" for k, v in gcuts.items()), flush=True)
    REFINE = args.pr_refine == "True"
    fine_only = set()
    if REFINE:                  # (2026-12-16) the coarse ladders are the search's; the fine ones the refinement's
        coarse_states = set(ladder_states())
        refine_ladders()
        if args.pr_geo_cuts == "quantile" and not args.pr_geo_cuts_from and viz_spec is None:
            gfine = geo_cuts(smp, FINE_LEVELS)
            set_geo_cuts(gfine)
            os.environ["PR_GEO_CUTS"] = json.dumps(gfine)
        os.environ["PR_REFINE"] = "True"              # the workers: refine_ladders at import, then PR_GEO_CUTS
        fine_only = set(ladder_states()) - coarse_states
        print(f"[Prim] --pr_refine: {len(coarse_states)} coarse ladder states -> {len(ladder_states())} with the fine "
              f"cuts ({len(fine_only)} fine-only: forbidden in the search, used by the refinement), e.g. "
              f"{', '.join(sorted(fine_only)[:8])}", flush=True)
    names, neg_of = atom_names(vocab, ego_labels, args.pr_neg_states == "True")
    extra = json.loads(Path(args.pr_extra).read_text()) if args.pr_extra else None
    inv = json.loads(Path(args.pr_inv).read_text())["preds"] if args.pr_inv else None
    names_prim = names[:len(names) - len(neg_of)]
    if inv:         # invented predicates after the primitives (no negations)
        names = names_prim + [pd["name"] for pd in inv] + names[len(names) - len(neg_of):]
    truth = None
    bk = args.pr_bk == "True" or (args.pr_bk == "auto" and (dataset / "meta" / "world").exists()
                                   and (dataset / "meta" / "maps.json").exists())
    print(f"[Prim] background knowledge bk: {'on' if bk else 'off'} (--pr_bk {args.pr_bk})", flush=True)
    if args.pr_truth == "True" or bk or ((args.pr_ego_speed == "odom" or args.pr_intent == "True")
                                         and (dataset / "meta" / "world").exists()):
        # the truth concepts' cuts from the deciles of 300 train videos (odom: only the ego's speed is read)
        from src.exp_roadpp import concept_loop
        truth = {"world_dir": str(dataset / "meta" / "world"), "dataset": str(dataset),
                 "cache_dir": str(args.output_dir.parent / "concept_truth_cache" / concept_loop.VERSION / args.exp)}
        Path(truth["cache_dir"]).mkdir(parents=True, exist_ok=True)
        print(f"[Prim] truth: meta/maps.json {'found' if (dataset / 'meta' / 'maps.json').exists() else 'MISSING'} "
              f"(junction control / right of way)", flush=True)
        with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                 initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, [], (),
                                           None, None, None, truth)) as ex:
            Qs = np.concatenate(list(ex.map(truth_quantities, paths["train"][:300], chunksize=8)))
        truth["cands"] = [(f"wq:{n}", j, op, c) for n, j, op, c in concept_loop.candidates(Qs)] \
            if args.pr_truth == "True" else []
        if args.pr_hyp:     # the cuts the hypotheses name
            have = {c[0] for c in truth["cands"]}
            for h in json.loads(Path(args.pr_hyp).read_text())["hypotheses"]:
                for a in [a for t in hyp_terms(h) for a in t]:
                    m = re.match(r"^!?wq:([a-z_0-9]+)(<|>)(-?[0-9.]+)$", a)
                    if m and a.lstrip("!") not in have:
                        truth["cands"].append((a.lstrip("!"), concept_loop.QUANT.index(m.group(1)), m.group(2),
                                               float(m.group(3))))
                        have.add(a.lstrip("!"))
    if cascade:
        if truth is None:       # no world (ROAD++): the cascade needs only the cache folder (tier A agent atoms)
            from src.exp_roadpp import concept_loop
            truth = {"cands": [], "dataset": str(dataset),
                     "cache_dir": str(args.output_dir.parent / "concept_truth_cache" / concept_loop.VERSION / args.exp)}
            Path(truth["cache_dir"]).mkdir(parents=True, exist_ok=True)
        import hashlib
        truth["cascade"] = dict(cascade, cache_dir=str(Path(truth["cache_dir"]) / (
            "cascade_" + hashlib.md5(Path(args.pr_cascade).read_bytes()).hexdigest()[:10])))
        Path(truth["cascade"]["cache_dir"]).mkdir(parents=True, exist_ok=True)
    if extra:       # the extra atoms after the positive atoms (no negations: both sides are in the spec)
        names = names[:len(names) - len(neg_of)] + [a["name"] for a in extra["atoms"]] + names[len(names) - len(neg_of):]
    if truth:
        names = names[:len(names) - len(neg_of)] + [c[0] for c in truth["cands"]] + names[len(names) - len(neg_of):]
    if bk:
        truth["bk_cuts"] = bk_cuts(Qs, concept_loop.QUANT)
        BKN = bk_names(truth["bk_cuts"])
        names = names[:len(names) - len(neg_of)] + BKN + names[len(names) - len(neg_of):]
    ah = agent_head(args.pr_head)
    abk_on = False
    if ah is not None:          # agent mode: the target agent's own atoms, its abk: (after every scene atom)
        sn, sneg = self_names(vocab, ah)
        add = list(sn)
        abk_on = truth is not None and (args.pr_abk == "True" or (args.pr_abk == "auto" and bk))
        if abk_on:
            with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                     initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, [], (),
                                               None, None, None, truth)) as ex:
                Qa = np.concatenate(list(ex.map(abk_quantities, paths["train"][:300], chunksize=8)))
            truth["abk_cuts"] = abk_cuts(Qa)
            add += abk_names(truth["abk_cuts"])
            print(f"[Prim] agent bk abk: on, {len(Qa)} target-agent frames for the cuts; "
                  + ", ".join(f"{q} {len(c)}" for q, c in truth["abk_cuts"].items()), flush=True)
        if args.pr_intent == "True":
            if truth is None:
                raise SystemExit("[Prim] --pr_intent needs the SUMO world (meta/world)")
            truth["intent"] = True
            add += INT_STATE
            print(f"[Prim] --pr_intent: the target's route turn as ORACLE states {INT_STATE}", flush=True)
        names = names[:len(names) - len(neg_of)] + add + ["!" + n for n in neg_of + sneg]
        neg_of = neg_of + sneg
        print(f"[Prim] agent head {args.pr_head}: target {ah[0]} (group {head_group(ah)}), label {ah[1]}; "
              f"{len(sn)} self: atoms; abk {'on' if abk_on else 'off'} (--pr_abk {args.pr_abk})", flush=True)
    K0 = len(names) - len(neg_of)
    pos_of = {n: i for i, n in enumerate(names)}
    neg_src = np.array([pos_of[n] for n in neg_of], dtype=np.int64)
    print(f"[Prim] vocabulary {vocab}; {len(names)} atoms ({len(neg_of)} negations); {time.time() - t0:.0f} s")
    if viz_spec is not None:
        viz_main(args, viz_spec, viz_spec_path, paths["test"], names,
                 (labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, (), extra, inv, names_prim,
                  truth, bk, ac))
        return
    envs = [args.exp]          # environments: the main exp, then --pr_envs (train / val only)
    env_paths = {}
    if args.pr_envs:
        tenv = {}
        if truth is not None and truth.get("world_dir"):
            tenv[str(dataset)] = {k: truth[k] for k in ("world_dir", "dataset", "cache_dir")}
        for e in [x.strip() for x in args.pr_envs.split(",") if x.strip()]:
            dn = json.loads((Path(__file__).resolve().parent / "exp_config" / f"{e}.json").read_text()).get("dataset_name", e)
            ds_e = Path(config.synthetic_dataset_path(args.machine, dn))
            sp_e = load_split(args.output_dir.parent / e, ds_e)
            env_paths[e] = {s: [str(ds_e / "gt" / f"{v}_gt.json") for v in sorted(sp_e[s])[:args.pr_videos or None]
                                if (ds_e / "gt" / f"{v}_gt.json").exists()] for s in ("train", "val")}
            envs.append(e)
            if tenv:
                cd_ = Path(truth["cache_dir"]).parent / e
                cd_.mkdir(parents=True, exist_ok=True)
                tenv[str(ds_e)] = {"world_dir": str(ds_e / "meta" / "world"), "dataset": str(ds_e), "cache_dir": str(cd_)}
            print(f"[Prim] environment {e}: {ds_e}; train {len(env_paths[e]['train'])}, val {len(env_paths[e]['val'])} "
                  f"videos", flush=True)
        os.environ["PR_TRUTH_ENVS"] = json.dumps(tenv)       # the workers read each video's world from its dataset
    data = {}
    with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                             initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, (), extra, inv,
                                       names_prim, truth, bk, ac)) as ex:
        for s in ("train", "val", "test"):
            Xs, keys, rowinfo, n_on, env_of = [], [], [], 0, []
            srcs = [(0, paths[s])] + [(k + 1, env_paths[e][s]) for k, e in enumerate(envs[1:]) if s in env_paths[e]]
            for ei, ps in srcs:
                pre_ = "" if ei == 0 else envs[ei] + ":"     # the video names of the environments may collide
                for vid, X, t, o, onsets in fmap(ex, process_units, ps):
                    Xs.append(X)
                    keys += [(pre_ + vid, int(x)) if x >= 0 else None for x in o]
                    rowinfo += [(pre_ + vid, int(x)) for x in t]
                    env_of += [ei] * len(X)
                    n_on += len(onsets)
            X = np.concatenate(Xs) if Xs else np.zeros((0, K0), bool)
            X = np.concatenate([X, ~X[:, neg_src]], axis=1)
            data[s] = {"X": X, "keys": keys, "rows": rowinfo, "onsets_all": n_on, "env": np.array(env_of, np.int64)}
            print(f"[Prim] {s}: {sum(len(ps) for _e, ps in srcs)} videos, {len(X)} rows "
                  f"({sum(k is not None for k in keys)} positive), {n_on} onsets; {time.time() - t0:.0f} s")
    inv_envs = list(envs)
    if args.pr_env_map:         # (2026-12-17, the user: find shortcuts on ROAD++) environments inside the exp: a
        # video -> group map (e.g. the Waymo city sf / phx / other); a rule precise only in some groups rests on a
        # group-specific cue (a shortcut candidate) and fails the invariance keep test below
        if len(envs) > 1:
            raise SystemExit("[Prim] --pr_env_map and --pr_envs exclude each other")
        em_ = json.loads(Path(args.pr_env_map).read_text())
        em_ = em_.get("videos", em_)
        g_of = {}
        for v_, r_ in em_.items():
            g_ = r_.get(args.pr_env_key) if isinstance(r_, dict) else r_
            g_of[str(v_).removesuffix("_gt")] = str(g_) if g_ is not None else "unknown"
        inv_envs = sorted(set(g_of.values()) | {"unknown"})
        for s_, d_ in data.items():
            ix_ = {e: i for i, e in enumerate(inv_envs)}
            d_["env"] = np.array([ix_[g_of.get(str(v_).removesuffix("_gt"), "unknown")] for v_, _f in d_["rows"]],
                                 np.int64)
            print(f"[Prim] {s_} rows per environment ({args.pr_env_key}): "
                  + ", ".join(f"{e} {int((d_['env'] == i).sum())}" for i, e in enumerate(inv_envs)), flush=True)
    w = NEG_STRIDE / args.pr_neg_keep
    for s_, d_ in data.items():     # (2026-12-10) a split without positive rows: say why instead of an IndexError
        if not any(k is not None for k in d_["keys"]):
            raise SystemExit(f"[Prim] {s_}: no positive rows ({len(d_['X'])} rows, {d_['onsets_all']} onsets of "
                             f"{args.pr_head}); check the split's videos (paths) and the head")
    bits = {s: Bits(d["X"], d["keys"], w) for s, d in data.items()}
    t_ex = time.time() - t0
    trace_t, tr_rows = None, None
    if args.pr_trace:           # --pr_trace: where do the given rules drop out?
        tp_ = Path(args.pr_trace) if Path(args.pr_trace).exists() else \
            Path(__file__).resolve().parents[2] / args.pr_trace
        trace_spec = json.loads(tp_.read_text())["rules"]
        trace_t = {}
        for h in trace_spec:
            miss_ = [a for a in h["rule"] if a not in pos_of]
            h["missing"] = miss_
            if not miss_:
                trace_t.setdefault(tuple(sorted(pos_of[a] for a in h["rule"])), {})
    fam_ids = None
    if args.pr_child_family > 0:
        fk_ = {}
        fam_ids = np.array([fk_.setdefault(atom_parts(n.lstrip("!"))[0] + ("!" if n.startswith("!") else ""),
                                           len(fk_)) for n in names[:bits["train"].K]], dtype=np.int64)
        print(f"[Prim] children: at most {args.pr_child_family} of one atom family ({len(fk_)} families) among the "
              f"{args.pr_children} per parent", flush=True)
    # (2026-12-10) search cache: the candidates depend only on the train bits, the atom names and the search flags.
    # Sweeps that change only downstream flags (interventions, audit, hp, compression) reuse them (~1/3 of a run).
    # Keyed by a hash of the data itself, so any change of rows / atoms / noise gives a new key. Not with --pr_trace
    # (the trace records the search as it runs). forbid (2026-12-12, the re-search after an intervention ban): the
    # banned atoms are part of the key.
    refine_rep = []             # (--pr_refine) one report per search

    def _search_cached(forbid, trace):
        ban_ = set(int(x) for x in forbid)
        if fine_only:           # (--pr_refine) the search runs on the coarse atoms; the fine ones only refine
            forbid = tuple(sorted(ban_ | {i for i, n_ in enumerate(names[:bits["train"].K])
                                          if atom_state(n_) in fine_only}))
        s_cache = None
        if args.pr_search_cache == "True" and not trace:
            import hashlib
            tb_ = bits["train"]
            h_ = hashlib.sha1()
            h_.update(np.packbits(tb_.P, axis=1).tobytes())
            h_.update(np.ascontiguousarray(tb_.Nb).tobytes())
            h_.update(repr((tb_.P.shape, tb_.Nb.shape, float(tb_.w), names)).encode())
            h_.update(repr({k: v for k, v in sorted(vars(args).items())
                            if k in ("pr_beam", "pr_children", "pr_max_len", "pr_min_onsets", "pr_child_dominate",
                                     "pr_child_dom_mode", "pr_child_seeds", "pr_child_seed_t", "pr_child_seed_gain",
                                     "pr_child_family", "pr_child_cover", "pr_child_floor")}).encode())
            h_.update(repr(None if fam_ids is None else fam_ids.tolist()).encode())
            if len(forbid):
                h_.update(repr(("forbid", sorted(int(a) for a in forbid))).encode())
            s_dir = Path(args.output_dir).parent / "_search_cache"     # shared: the key is the data (an exp and its
            # _flip variant have the same train split, so they share the search)
            s_dir.mkdir(parents=True, exist_ok=True)
            s_cache = s_dir / f"{h_.hexdigest()}.pkl"
        rules = _cache_get(s_cache) if s_cache is not None else None
        if rules is not None:
            print(f"[Prim] search: {len(rules)} candidates from the cache {s_cache.name} (--pr_search_cache)", flush=True)
        else:
            rules = search(bits["train"], args, forbid=forbid, trace=trace, fam=fam_ids)
            if s_cache is not None:
                _cache_put(s_cache, rules)
        if fine_only and rules:     # (2026-12-16) the thresholds of the candidates tuned on train
            sib_ = {a_: s_[~np.isin(s_, list(ban_))] for a_, s_ in
                    refine_siblings(names, bits["train"].K).items() if a_ not in ban_}
            n_in_ = len(rules)
            rules, rr_ = refine_rules(bits["train"], rules, sib_, args.pr_min_onsets, args.pr_refine_top,
                                      args.pr_refine_passes)
            rr_["examples"] = [{"gain": round(g_, 4), "from": " & ".join(names[x] for x in r0_),
                                "to": " & ".join(names[x] for x in r1_), "lb_from": round(l0_, 4),
                                "lb_to": round(l1_, 4)} for g_, r0_, r1_, l0_, l1_ in rr_["examples"]]
            rr_.update(candidates=n_in_, ladder_atoms=len(sib_))
            refine_rep.append(rr_)
            print(f"[Prim] --pr_refine: {rr_['refined']} of {n_in_} candidates refined (the best by the train "
                  f"bound), {rr_['changed']} changed ({rr_['moves']} cut moves, {rr_['merged']} merged into "
                  f"duplicates); {rr_['time_s']:.0f} s; e.g. "
                  + "; ".join(f"{e_['from']} -> {e_['to']} (LB {e_['lb_from']:.3f} -> {e_['lb_to']:.3f})"
                              for e_ in rr_["examples"][:3]), flush=True)
        return rules
    # ---- same-agent bound atoms (--pr_bind, p7, 2026-12-13, the user): the language has only "any" atoms; a first
    # search over them, then the literals of one group that its candidates combine ("veh.any:Brake & veh.any:z<43":
    # possibly two vehicles) are bound to one agent (veh.v:{Brake & z<43}), the best of them also with one more state
    # of the same agent (in_lane, left_of_me, IncomLane, ...); the search runs again with the bound atoms. The workers
    # read the bound atoms from PR_BIND, so every later pass over videos (val events, interventions, do arms, timing)
    # computes them too.
    bind_rep = None
    apply_src = load_apply_rules(args.pr_apply_from) if args.pr_apply_from else None
    diag_ix = []                # (bound atoms of the hypotheses only: forbidden in the search, never GBM features)
    own_rx = own_label_rx(args, ah, vocab, labels_json, ego_labels)
    if own_rx:                  # (2026-12-15) the target's own action labels (detection: they state the label itself)
        args.pr_drop_atoms = "|".join(f"(?:{x})" for x in (args.pr_drop_atoms, own_rx) if x)
        print(f"[Prim] own action labels dropped (--pr_own_labels {args.pr_own_labels}, --pr_label_delay "
              f"{LABEL_DELAY}): {own_rx}", flush=True)
    if args.pr_no_labels == "True":     # (2026-12-16) perception-only inputs: every annotated label atom dropped
        keep_ = [x.strip() for x in args.pr_keep_labels.split(",") if x.strip()]
        rx_nl_ = label_atom_rx(vocab, ego_labels, keep_)
        if keep_:
            print(f"[Prim] --pr_keep_labels: kept despite --pr_no_labels: {', '.join(keep_)}", flush=True)
        args.pr_drop_atoms = "|".join(f"(?:{x})" for x in (args.pr_drop_atoms, rx_nl_) if x)
        print(f"[Prim] --pr_no_labels: every label atom dropped (actions, locations, traffic-light colours, the ego's "
              f"labels; also inside bound atoms): {rx_nl_[:300]}", flush=True)
    if args.pr_gate_only == "True":     # (2026-12-18) annotation-gating control: only the target's size / distance /
        rx_g_ = r"^(?!!?self:(?:h[<>]|z[<>]|age[<>]))"     # track age (when it gets close / large / appears)
        args.pr_drop_atoms = "|".join(f"(?:{x})" for x in (args.pr_drop_atoms, rx_g_) if x)
        print(f"[Prim] --pr_gate_only: rules and baseline see only the target's box height, distance and track age "
              f"({rx_g_})", flush=True)
    rx_drop_ = re.compile(args.pr_drop_atoms) if args.pr_drop_atoms else None

    def _drop_ix():             # (2026-12-15) --pr_drop_atoms: e.g. the agent's own motion (a precursor, not a cause)
        return [i for i, n_ in enumerate(names) if rx_drop_.search(n_)] if rx_drop_ else []
    drop_ix = _drop_ix()
    if args.pr_bind == "True" and ah is None:
        t_b = time.time()
        rules0 = _search_cached(tuple(drop_ix), None)
        t_s0 = time.time() - t_b
        R0 = pad(rules0, max([args.pr_max_len] + [len(r) for r in rules0]), len(names))
        pc0, nc0, _c0 = bits["train"].stats(R0)
        ext_ = {g: list(group_states(vocab.get(g, []))) for g in BIND_GROUPS}
        reqs = bind_requests(rules0, names, wilson(pc0, pc0 + w * nc0), args.pr_bind_max, args.pr_bind_ext, ext_,
                             args.pr_bind_size)
        have_ = {bind_name(b["g"], b["lits"]) for b in reqs}
        diag_req = []               # bound atoms the hand-written hypotheses / trace / audit name: computed for the
        for f_ in (args.pr_hyp, args.pr_trace, args.pr_audit_ref, "<apply>" if apply_src else ""):
            if not f_:          # (diagnosis, never in the search / GBM; <apply>: the --pr_apply_from rules' atoms)
                continue
            p_ = Path(f_) if Path(f_).exists() else Path(__file__).resolve().parents[2] / f_
            txt_ = json.dumps(apply_src["atoms"]) if f_ == "<apply>" else p_.read_text()
            for m_ in re.finditer(r'"!?((veh|ped|cyc|tl)\.v:\{([^"}]*)\})"', txt_):
                g_, lits_ = m_.group(2), [x.strip() for x in m_.group(3).split("&")]
                try:
                    [bind_parse(l_, vocab.get(g_, [])) for l_ in lits_]
                except ValueError:
                    print(f"[Prim] bind: {m_.group(1)} in {f_} names a state outside the vocabulary; skipped",
                          flush=True)
                    continue
                if bind_name(g_, lits_) not in have_:
                    have_.add(bind_name(g_, lits_))
                    diag_req.append({"g": g_, "lits": sorted(lits_)})
        reqs = reqs + diag_req
        bind_rep = {"pass1_candidates": len(rules0), "pass1_search_s": round(t_s0, 1), "atoms_before": len(names),
                    "diagnosis_only": len(diag_req),
                    "requested": len(reqs), "pairs": sum(len(b["lits"]) == 2 for b in reqs),
                    "max_size": args.pr_bind_size, "ext": args.pr_bind_ext}
        if reqs:
            os.environ["PR_BIND"] = json.dumps(reqs)
            bn_ = [bind_name(b["g"], b["lits"]) for b in reqs]
            with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                     initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names,
                                               (), extra, inv, names_prim, truth, bk, ac)) as ex:
                for s in ("train", "val", "test"):
                    srcs = [(0, paths[s])] + [(k + 1, env_paths[e][s]) for k, e in enumerate(envs[1:])
                                              if s in env_paths[e]]
                    Bs = [Bu for _ei, ps in srcs for Bu in fmap(ex, process_bind_units, ps)]
                    B_ = np.concatenate(Bs) if Bs else np.zeros((0, len(bn_)), bool)
                    X_ = data[s]["X"]
                    if len(B_) != len(X_):
                        raise SystemExit(f"[Prim] --pr_bind: {s} has {len(X_)} rows, the bound pass {len(B_)}")
                    data[s]["X"] = np.concatenate([X_[:, :K0], B_, X_[:, K0:]], axis=1)
            names = names[:K0] + bn_ + names[K0:]
            K0 += len(bn_)
            pos_of = {n: i for i, n in enumerate(names)}
            diag_ix = [pos_of[bind_name(b["g"], b["lits"])] for b in diag_req]
            bits = {s: Bits(d["X"], d["keys"], w) for s, d in data.items()}
            if args.pr_child_family > 0:
                fk_ = {}
                fam_ids = np.array([fk_.setdefault(atom_parts(n.lstrip("!"))[0] + ("!" if n.startswith("!") else ""),
                                                   len(fk_)) for n in names[:bits["train"].K]], dtype=np.int64)
            if args.pr_trace:
                trace_t = {}
                for h in trace_spec:
                    miss_ = [a for a in h["rule"] if a not in pos_of]
                    h["missing"] = miss_
                    if not miss_:
                        trace_t.setdefault(tuple(sorted(pos_of[a] for a in h["rule"])), {})
            n_hold = data["train"]["X"][:, K0 - len(bn_):K0].any(0).sum()
            bind_rep.update(atoms_added=len(bn_), atoms_after=len(names), holding_train=int(n_hold),
                            extract_s=round(time.time() - t_b - t_s0, 1),
                            examples=bn_[:12])
        print(f"[Prim] bind (--pr_bind): pass 1 {len(rules0)} candidates ({t_s0:.0f} s); {len(reqs)} bound atoms "
              f"({bind_rep['pairs']} pairs, the rest with a descriptor or 3 literals); atoms {bind_rep['atoms_before']}"
              f" -> {len(names)}; {time.time() - t_b:.0f} s", flush=True)
    atom_rates = None
    if args.pr_atom_rates == "True":    # (2026-12-22, real to sim) method-free: how often each atom holds per split in
        atom_rates = {}                 # the positive rows (head window) and the negative rows (subsampled, weight w)
        for s_, d_ in data.items():
            X_ = d_["X"]
            if X_.shape[1] != len(names):
                print(f"[Prim] --pr_atom_rates: {s_} has {X_.shape[1]} columns for {len(names)} atoms, skipped",
                      flush=True)
                continue
            y_ = np.array([k is not None for k in d_["keys"]], bool)
            sp_ = X_[y_].sum(0)                         # (no copy of the negative rows: the totals minus the
            sn_ = X_.sum(0) - sp_                       # positive rows; bool sums are buffered)
            rp_ = sp_ / max(int(y_.sum()), 1)
            rn_ = sn_ / max(int((~y_).sum()), 1)
            atom_rates[s_] = {"pos_rows": int(y_.sum()), "neg_rows": int((~y_).sum()),
                              "rates": {names[j]: [round(float(rp_[j]), 5), round(float(rn_[j]), 5)]
                                        for j in range(len(names)) if not names[j].startswith("!")
                                        and (rp_[j] > 0 or rn_[j] > 0)}}
        print("[Prim] --pr_atom_rates: " + ", ".join(f"{k} {len(v['rates'])} atoms" for k, v in atom_rates.items()),
              flush=True)
    drop_ix = _drop_ix()        # (names grew by the bound atoms)
    if apply_src is not None:   # (2026-12-22, real to sim G5) evaluate another run's rules here, learn nothing
        apply_main(args, apply_src, names, neg_src, paths,
                   (labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, (), extra, inv, names_prim,
                    truth, bk, ac))
        return
    if drop_ix:
        diag_ix = sorted(set(diag_ix) | set(drop_ix))   # forbidden in every search, never features (int_ban below)
        print(f"[Prim] --pr_drop_atoms {args.pr_drop_atoms!r}: {len(drop_ix)} atoms dropped, e.g. "
              f"{', '.join(names[i] for i in drop_ix[:6])}", flush=True)
    t_s2 = time.time()
    rules = _search_cached(tuple(diag_ix), trace_t)
    if bind_rep is not None:
        bind_rep["pass2_search_s"] = round(time.time() - t_s2, 1)
        bind_rep["pass2_candidates"] = len(rules)
        bind_rep["pass2_bound_candidates"] = sum(any(".v:{" in names[a] for a in r) for r in rules)
    # (2026-12-12) the candidate pool: keep test, invariance, val events, near-copy pruning, trace. A function so the
    # re-search after an intervention ban (--pr_int_research) runs the same chain on the new candidates.
    POOL_KEYS = ("rules", "exc_rep", "n_cn", "t_se", "L", "K", "R", "Rcand", "vb", "vpc", "vnc", "vcov", "vprec", "tpc",
                 "tnc", "tcov_train", "von", "vlb", "P0", "vpv", "sig_ok", "ok", "env_rep", "vev", "vprec_k", "idx",
                 "vp", "vn", "rank_lb", "rix_", "why_", "kept", "tr_rows", "pos_idx", "learned", "text")

    def _pool(rules, trace_t, del_fn=None, del_out=None):
        tr_rows = None
        exc_rep = None
        if args.pr_exceptions == "True":
            t_x = time.time()
            neg_ix = [i for i, n in enumerate(names) if n.startswith("!")]
            exc, exc_rep = add_exceptions(bits["train"], rules, args, neg_ix)
            rules = rules + exc
            print(f"[Prim] exceptions: {exc_rep['defaults']} default rules, {len(exc)} rules with exceptions; "
                  f"{time.time() - t_x:.0f} s", flush=True)
        # a learned (concept model) literal only extends the language: a rule needs another literal besides them
        learned = lambda a: names[a].lstrip("!").startswith("cn:") or ":c:" in names[a]
        n_cn = len(rules)
        rules = [r for r in rules if not all(learned(a) for a in r)]
        n_cn -= len(rules)
        t_se = time.time() - t0 - t_ex
        print(f"[Prim] {len(rules)} candidates ({n_cn} of concept-model atoms only dropped); search {t_se:.0f} s")
        L, K = max([args.pr_max_len] + [len(r) for r in rules]), len(names)
        R = pad(rules, L, K)
        Rcand = R                               # every candidate (the missed-onset diagnosis: which ones held, why dropped)
        vb = bits["val"]
        vpc, vnc, vcov = vb.stats(R)
        vprec = vpc / np.maximum(vpc + w * vnc, 1e-9)
        tpc, tnc, tcov_train = bits["train"].stats(R)
        von = vcov.sum(1)
        vlb = wilson(von, von / np.maximum(vprec, 1e-9))
        P0 = vb.P.shape[1] / max(vb.P.shape[1] + w * vb.N, 1e-9)          # the val base rate (weighted rows)
        if args.pr_keep_test == "binom":
            vpv = enrich_p(von, vprec, P0)
            sig_ok = bh_mask(np.where(von > 0, vpv, 1.0), args.pr_fdr)
        else:
            vpv = None
            sig_ok = vlb >= args.pr_min_lb
        ok = (vprec >= args.pr_min_prec) & (von >= args.pr_min_val_onsets) & sig_ok
        print(f"[Prim] keep test {args.pr_keep_test}: base rate {P0:.3f}; {int(sig_ok.sum())} significant, "
              f"{int(ok.sum())} pass precision / onsets too", flush=True)
        env_rep = None
        if len(inv_envs) > 1:       # rule-level invariance: the precision must hold in every environment where it fires
            # (2026-12-17) --pr_env_on pool: per environment its train + val rows (R is selected on the pooled data)
            src_ = ["val"] if args.pr_env_on == "val" else ["train", "val"]
            ev_ = np.concatenate([data[s_]["env"] for s_ in src_])
            Xe_ = np.concatenate([data[s_]["X"] for s_ in src_])
            ke_ = [k for s_ in src_ for k in data[s_]["keys"]]
            env_rep = {"envs": inv_envs, "prec": [], "on": [], "rows": [], "n_on": [], "on_split": src_}
            env_bad = np.zeros(len(rules), bool)
            env_sup = np.zeros(len(rules), np.int64)
            for ei in range(len(inv_envs)):
                m_ = ev_ == ei
                if not m_.any():
                    for k_ in ("prec", "on", "rows"):
                        env_rep[k_].append(np.zeros(len(rules)))
                    env_rep["n_on"].append(0)
                    continue
                be = Bits(Xe_[m_], [k for k, f in zip(ke_, m_) if f], w)
                epc, enc, ecov = be.stats(R)
                erows = epc + w * enc
                eprec = epc / np.maximum(erows, 1e-9)
                eub = 1.0 - wilson(w * enc, erows)          # the upper bound of the precision
                tested = erows >= args.pr_env_min_rows
                env_bad |= tested & (eub < args.pr_min_prec)
                env_sup += ecov.sum(1) > 0
                for k_, v_ in (("prec", eprec), ("on", ecov.sum(1)), ("rows", erows)):
                    env_rep[k_].append(v_)
                env_rep["n_on"].append(len(be.onsets))
            n_before = int(ok.sum())
            ok &= ~env_bad
            env_rep.update(sup=env_sup, bad=env_bad, rejected=n_before - int(ok.sum()))
            print(f"[Prim] invariance over {inv_envs} ({'+'.join(src_)}): {n_before - int(ok.sum())} of {n_before} passing candidates fail in "
                  f"an environment; {int(ok.sum())} pass", flush=True)
        vev = None
        if args.pr_keep_event == "True":      # val events of the candidates with some frame evidence
            t_ev = time.time()
            pre = np.nonzero((vprec >= 0.2) & (von >= args.pr_min_val_onsets))[0]
            etp, efp, edet = np.zeros(len(pre), np.int64), np.zeros(len(pre), np.int64), np.zeros(len(pre), np.int64)
            n_von = 0
            vframes = []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                     initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, (),
                                               extra, inv, names_prim, truth, bk, ac)) as ex:
                for _vid, Xf, _Bf, onsets, active in fmap(ex, process_full, paths["val"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src], np.ones((len(Xf), 1), bool)], axis=1)
                    a_, b_, c_ = rule_events(Xf, R[pre], onsets, active, args.pr_episode_gap, args.pr_event_lead)
                    vframes.append((Xf[:, :-1], onsets, active))
                    etp += a_; efp += b_; edet += c_; n_von += len(onsets)
            eprec = etp / np.maximum(etp + efp, 1)
            elb = wilson(etp, etp + efp)
            ok = np.zeros(len(rules), bool)
            ok[pre] = (eprec >= args.pr_min_prec) & (edet >= args.pr_min_val_onsets) & (elb >= args.pr_min_lb)
            vev = {"pre": pre, "prec": eprec, "det": edet, "n_on": n_von, "frames": vframes}
            vlb = vlb.copy()
            vlb[pre] = elb                       # rank by the event lower bound
            vprec_k = vprec.copy()
            vprec_k[pre] = eprec
            print(f"[Prim] val events of {len(pre)} candidates: {int(ok.sum())} pass; {time.time() - t_ev:.0f} s",
                  flush=True)
        del_sh = None
        if del_fn is not None:              # (2026-12-13) the rule-level deletion check, before the pruning
            cand_ = np.nonzero(ok)[0]
            sh_ = np.array([del_fn(rules[i]) for i in cand_]) if len(cand_) else np.zeros(0)
            del_sh = np.zeros(len(rules))
            del_sh[cand_] = sh_
            rej_ = sh_ >= args.pr_int_rule_frac
            ok = ok.copy()
            ok[cand_[rej_]] = False
            if del_out is not None:
                o_ = np.argsort(-sh_, kind="stable")
                del_out.update(checked=int(len(cand_)), rejected=int(rej_.sum()), frac=args.pr_int_rule_frac,
                               hist=np.histogram(sh_, bins=[0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001])[0].tolist(),
                               rejected_rules=[{"rule": " & ".join(names[a] for a in sorted(rules[cand_[j]],
                                                                                         key=lambda a: names[a])),
                                                "share": round(float(sh_[j]), 3)} for j in o_[:int(rej_.sum())][:25]],
                               passed_max=[{"rule": " & ".join(names[a] for a in sorted(rules[cand_[j]],
                                                                                     key=lambda a: names[a])),
                                            "share": round(float(sh_[j]), 3)} for j in o_[int(rej_.sum()):][:10]])
            print(f"[Prim] rule deletion check (--pr_int_rule_check): {int(rej_.sum())} of {len(cand_)} passing "
                  f"candidates change with the distractor deleted (share >= {args.pr_int_rule_frac:g}); rejected "
                  f"before the pruning", flush=True)
        idx = np.nonzero(ok)[0]
        vp, vn = vb.masks(R[idx]) if len(idx) else (np.zeros((0, vb.P.shape[1]), bool), np.zeros((0, vb.Nb.shape[1]), np.uint8))
        rank_lb = vlb if vev is not None else wilson(vpc, vpc + w * vnc)
        if del_sh is not None:      # (2026-12-13) among near copies the one that depends least on the distractor
            rank_lb = rank_lb - del_sh      # (g100: {Brake & h<0.16 & z<43} share ~0.1 beat {Brake & in_lane & z<43})
        if env_rep is not None and args.pr_env_rank == "True":
            rank_lb = rank_lb + env_rep["sup"]          # more environments first, then the bound
        rix_ = {tuple(sorted(r)): i for i, r in enumerate(rules)}
        text = lambda r: " & ".join(names[a] for a in sorted(r, key=lambda a: names[a]))
        why_ = None
        if trace_t:
            pos_idx = {int(i): k for k, i in enumerate(idx)}
            why_ = {pos_idx[rix_[tg]]: None for tg in trace_t if tg in rix_ and rix_[tg] in pos_idx}
        kept = idx[prune([rules[i] for i in idx], (vprec_k if vev is not None else vprec)[idx], rank_lb[idx], vp, vn,
                         args.pr_jaccard, why=why_)] if len(idx) else np.zeros(0, int)
        if del_sh is not None and del_out is not None:
            del_out["kept_share"] = [{"rule": " & ".join(names[a] for a in sorted(rules[i], key=lambda a: names[a])),
                                      "share": round(float(del_sh[i]), 3)} for i in kept[:30]]
        if trace_t:                 # the trace: candidate, keep test, pruning, kept
            kset = set(int(i) for i in kept)
            tr_rows = []
            for h in trace_spec:
                row = {"name": h["name"], "rule": " & ".join(h["rule"]), "missing": h["missing"]}
                if h["missing"]:
                    tr_rows.append(row)
                    continue
                tg = tuple(sorted(pos_of[a] for a in h["rule"]))
                rec = trace_t[tg]
                Rt = pad([tg], max(R.shape[1], len(tg)), K)
                st_ = {}
                for s_ in ("train", "val"):
                    a_, b_, c_ = bits[s_].stats(Rt)
                    st_[s_] = (float(a_[0] / max(a_[0] + w * b_[0], 1e-9)), int(c_[0].sum()))
                row.update(train=st_["train"], val=st_["val"], search=rec)
                i = rix_.get(tg)
                row["candidate"] = i is not None
                if i is not None:
                    row["keep"] = {"val_prec_ok": bool(vprec[i] >= args.pr_min_prec),
                                   "val_onsets_ok": bool(von[i] >= args.pr_min_val_onsets),
                                   "significant": bool(sig_ok[i]), "env_ok": bool(env_rep is None or not env_rep["bad"][i]),
                                   "pass": bool(ok[i])}
                    row["kept"] = i in kset
                    if ok[i] and i not in kset:
                        rs_ = why_.get(pos_idx[i]) if why_ else None
                        if rs_:
                            row["pruned_by"] = {"reason": rs_[0], "rule": text(rules[idx[rs_[1]]]),
                                                "jaccard": rs_[2], "its_val_prec": float(vprec[idx[rs_[1]]]),
                                                "its_bound": float(rank_lb[idx[rs_[1]]]),
                                                "own_bound": float(rank_lb[i])}
                tr_rows.append(row)
            print(f"[Prim] trace: {sum(r.get('kept', False) for r in tr_rows)} of {len(tr_rows)} traced rules kept, "
                  f"{sum(r.get('candidate', False) for r in tr_rows)} candidates", flush=True)
        print(f"[Prim] val: {int(ok.sum())} rules pass, {len(kept)} kept after near copies")
        loc_ = locals()
        return {k_: loc_.get(k_) for k_ in POOL_KEYS}
    pool_ = _pool(rules, trace_t)
    (rules, exc_rep, n_cn, t_se, L, K, R, Rcand, vb, vpc, vnc, vcov, vprec, tpc, tnc, tcov_train, von, vlb, P0, vpv, sig_ok, ok, env_rep, vev, vprec_k, idx, vp, vn, rank_lb, rix_, why_, kept, tr_rows, pos_idx, learned, text) = \
        (pool_[k_] for k_ in POOL_KEYS)
    text = lambda r: " & ".join(names[a] for a in sorted(r, key=lambda a: names[a]))
    # ---- candidate-pool audit (--pr_audit, 2026-12-09; direction 1, the user): diagnosis only, changes nothing.
    # (1) is the true rule in the pool, and how large must a top-k pool be to hold it (per ordering, per train fold);
    # (2) the kept rules grouped into competing explanations (the same train onsets); (3) per group the Rashomon set:
    # the members a paired bootstrap over val videos cannot tell from the group's best (val recall x event precision);
    # (4) screening off: per member vs the group's anchors, the val events of "A and not B" / "B and not A" - decided
    # observationally if both have support, else "needs an intervention".
    audit_rep = None
    if args.pr_audit == "True" or (args.pr_int and args.pr_int_on_request == "True"):   # (2026-12-10) before the
        # interventions: the disagreement analysis of the observational pool decides whether they are needed
        def _audit():
            t_a = time.time()
            refs = []
            if args.pr_audit_ref:
                rp_ = Path(args.pr_audit_ref) if Path(args.pr_audit_ref).exists() else \
                    Path(__file__).resolve().parents[2] / args.pr_audit_ref
                for kind_, lst_ in json.loads(rp_.read_text()).items():
                    if kind_ not in ("true", "shortcut", "other"):
                        continue
                    for h in lst_:
                        miss_ = [a for a in h["rule"] if a not in pos_of]
                        refs.append({"kind": kind_, "name": h["name"], "rule": " & ".join(h["rule"]), "missing": miss_,
                                     "t": None if miss_ else tuple(sorted(pos_of[a] for a in h["rule"]))})
            rix = {tuple(sorted(r)): i for i, r in enumerate(rules)}
            kpos = {int(i): k for k, i in enumerate(kept)}
            orders = {"val bound": np.argsort(-vlb, kind="stable"), "val precision": np.argsort(-vprec, kind="stable"),
                      "val onsets": np.argsort(-von, kind="stable")}
            rank_of = {nm: np.empty(len(rules), np.int64) for nm in orders}
            for nm, o_ in orders.items():
                rank_of[nm][o_] = np.arange(len(rules))
            # train folds (by video): the rank of each reference rule among all candidates by the fold's bound
            tr = data["train"]
            vids_ = sorted({v for v, _t in tr["rows"]})
            np.random.default_rng(1).shuffle(vids_)         # (ids may cycle through scene types: shuffle first)
            fold_of = {v: k % args.pr_audit_folds for k, v in enumerate(vids_)}
            fold_rows = np.array([fold_of[v] for v, _t in tr["rows"]])
            fold_lb = []
            for f_ in range(args.pr_audit_folds):
                m_ = fold_rows == f_
                bf = Bits(tr["X"][m_], [k for k, keep_ in zip(tr["keys"], m_) if keep_], w)
                pc_, nc_, cv_ = bf.stats(R)
                fold_lb.append((wilson(pc_, pc_ + w * nc_), pc_ / np.maximum(pc_ + w * nc_, 1e-9), cv_.sum(1)))
            for r_ in refs:
                if r_["t"] is None:
                    continue
                i = rix.get(r_["t"])
                r_["candidate"] = i is not None
                r_["kept"] = i is not None and int(i) in kpos
                if i is not None:
                    r_["val_precision"], r_["val_onsets"] = float(vprec[i]), int(von[i])
                    r_["rank"] = {nm: int(rank_of[nm][i]) + 1 for nm in orders}
                    r_["fold"] = [{"rank": int((lb_ > lb_[i]).sum()) + 1, "precision": float(p_[i]), "onsets": int(o_[i])}
                                  for lb_, p_, o_ in fold_lb]
            # competing explanations among the kept rules
            Rk_ = R[kept]
            _pc, _nc, covk = bits["train"].stats(Rk_)
            groups = cluster_rules(covk, args.pr_audit_overlap) if len(kept) else []
            # val events per kept rule and val video
            if vev is not None and vev.get("frames"):
                vfr = vev["frames"]
            else:
                vfr = []
                with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                         initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names,
                                                   (), extra, inv, names_prim, truth, bk, ac)) as ex_a:
                    for _v, Xf, _Bf, o_, a_ in fmap(ex_a, process_full, paths["val"]):
                        vfr.append((np.concatenate([Xf, ~Xf[:, neg_src]], axis=1), o_, a_))
            nk, nv = len(kept), len(vfr)
            E_ = np.zeros((nk, nv, 4), np.int64)          # tp episodes, fp episodes, detected, onsets
            masks = []
            for vi, (Xv, o_, a_) in enumerate(vfr):
                mv = []
                for k in range(nk):
                    m_ = Xv[:, list(rules[kept[k]])].all(1)
                    c_ = event_counts(m_, o_, a_, args.pr_episode_gap, args.pr_event_lead)
                    E_[k, vi] = (c_[0], c_[1], c_[2], c_[3])
                    mv.append(m_)
                masks.append(mv)

            def score(tot):              # recall x event precision of summed counts (..., 4)
                rec = tot[..., 2] / np.maximum(tot[..., 3], 1)
                prc = tot[..., 0] / np.maximum(tot[..., 0] + tot[..., 1], 1)
                return rec * prc, rec, prc
            rng_a = np.random.default_rng(0)
            boot = rng_a.integers(0, max(nv, 1), size=(args.pr_audit_boot, nv)) if nv else np.zeros((0, 0), np.int64)
            ref_k = {kpos[rix[r_["t"]]]: r_ for r_ in refs if r_.get("kept")}
            grp_rep, n_rash, n_out, n_scr, n_amb = [], 0, 0, 0, 0
            for gi, g in enumerate(groups):
                tot = E_[g].sum(1)
                sc, rec, prc = score(tot)
                best = g[int(np.argmax(sc))]
                bs = np.stack([score(E_[g][:, b_].sum(1))[0] for b_ in boot], 1) if len(boot) else np.zeros((len(g), 0))
                jb = g.index(best)
                worse = (bs < bs[jb][None, :]).mean(1) if bs.shape[1] else np.zeros(len(g))
                rash = [g[j] for j in range(len(g)) if worse[j] < 1 - args.pr_audit_alpha]
                out_ = [g[j] for j in range(len(g)) if g[j] not in rash]
                anchors = [best] + [k for k in ref_k if k in g and ref_k[k]["kind"] == "true" and k != best]
                decided, ambiguous = [], []
                for k in rash:
                    if k in anchors:
                        continue
                    res_ = []
                    for a in anchors:
                        ab, ba = np.zeros(4, np.int64), np.zeros(4, np.int64)
                        for vi, (Xv, o_, a_) in enumerate(vfr):
                            ab += event_counts(masks[vi][k] & ~masks[vi][a], o_, a_, args.pr_episode_gap,
                                               args.pr_event_lead)[:4]
                            ba += event_counts(masks[vi][a] & ~masks[vi][k], o_, a_, args.pr_episode_gap,
                                               args.pr_event_lead)[:4]
                        sup_ab, sup_ba = ab[0] + ab[1], ba[0] + ba[1]
                        p_ab, p_ba = ab[0] / max(sup_ab, 1), ba[0] / max(sup_ba, 1)
                        if sup_ab >= args.pr_audit_support and sup_ba >= args.pr_audit_support:
                            verdict = ("member screened off" if p_ab < args.pr_min_prec <= p_ba else
                                       "anchor screened off" if p_ba < args.pr_min_prec <= p_ab else "both hold")
                        elif sup_ab >= args.pr_audit_support and p_ab < args.pr_min_prec:
                            verdict = "member screened off"
                        else:
                            verdict = "indistinguishable"
                        res_.append({"anchor": int(a), "ab": [int(x) for x in ab], "ba": [int(x) for x in ba],
                                     "verdict": verdict})
                    if any(r["verdict"] == "member screened off" for r in res_):
                        decided.append((k, res_))
                    elif all(r["verdict"] == "indistinguishable" for r in res_):
                        ambiguous.append((k, res_))
                    else:
                        decided.append((k, res_))
                n_rash += len(rash); n_out += len(out_)
                n_scr += sum(any(r["verdict"] == "member screened off" for r in res_) for _k, res_ in decided)
                n_amb += len(ambiguous)
                txt = lambda k: text(rules[kept[k]])
                grp_rep.append({
                    "group": gi, "size": len(g), "best": txt(best), "best_score": [float(sc[jb]), float(rec[jb]), float(prc[jb])],
                    "rashomon": len(rash), "out": len(out_), "ambiguous": len(ambiguous),
                    "screened": sum(any(r["verdict"] == "member screened off" for r in res_) for _k, res_ in decided),
                    "refs": [{"name": ref_k[k]["name"], "kind": ref_k[k]["kind"],
                              "where": ("anchor" if k in anchors else "outside the Rashomon set" if k in out_ else
                                        "ambiguous: needs an intervention" if any(k == a for a, _r in ambiguous) else
                                        "screened off" if any(k == a and any(r["verdict"] == "member screened off" for r in rr)
                                                              for a, rr in decided) else "decided, kept")}
                             for k in g if k in ref_k],
                    "ambiguous_rules": [txt(k) for k, _r in ambiguous[:8]],
                    "out_rules": [txt(k) for k in out_[:5]]})
            # (2026-12-10, the user) disagreement diagnosis: competing explanations with similar data but different
            # meaning. Per pair (A, B): the val episodes where only A alarms / only B alarms (event counts), their
            # precision; the same on the train rows (frames); the stability of the verdict over a video bootstrap.
            # Cases: 1 indistinguishable (no exclusive alarms), 1b nested (one never alarms alone: the other is not
            # refuted), 2 one refuted (alone it is imprecise, the other alone is precise), 3 complementary (both
            # precise alone), 0 neither alone; 4 unstable (train or bootstrap disagree with val). Needs an
            # intervention: 1 / 1b / 4 unless both sides describe one group (synonyms). R refinement: one rule's stems
            # contain the other's (it only adds conditions): not competing explanations, no intervention.
            def stem_(a):
                n_ = names[a]
                try:
                    st_ = atom_parts(n_.lstrip("!"))[0]
                except Exception:
                    st_ = n_.lstrip("!").split("@")[0]
                return ("!" if n_.startswith("!") else "") + st_

            def grp_(st):
                b_ = st.lstrip("!")
                return b_.split(":", 1)[0].split(".", 1)[0]

            def is_agent(g_):
                return g_ in GROUPS or g_ == "tl"
            ytr_ = np.array([k is not None for k in data["train"]["keys"]], dtype=bool)
            Xtr_ = data["train"]["X"]

            from scipy.stats import binom as _binom

            def side(c, sup_min):        # c: (tp, fp) -> None / "holds" / "fails" / "unclear" (2026-12-10: binomial)
                n_, tp_ = int(c[0] + c[1]), int(c[0])
                if n_ == 0:
                    return None
                if _binom.cdf(tp_, n_, args.pr_min_prec) < args.pr_audit_alpha:
                    return "fails"               # significantly below --pr_min_prec (0 of 4: 0.3^4 = 0.008)
                if n_ < sup_min:
                    return None                  # a few exclusive alarms, not refuting: negligible
                return "holds" if tp_ / n_ >= args.pr_min_prec else "unclear"

            def verdict(ca, cb, sup_min, both_tp=0):
                sa, sb = side(ca, sup_min), side(cb, sup_min)
                if sa == "fails" and sb == "fails":
                    return "0 neither alone"
                if sa == "fails" or sb == "fails":
                    return "2 refuted: " + ("A" if sa == "fails" else "B")
                if "unclear" in (sa, sb):
                    return "4 unstable (" + ("A" if sa == "unclear" else "B") + " alone is unclear)"
                if sa is None and sb is None:
                    return "1 indistinguishable"
                if sa is None or sb is None:
                    return "1b nested: " + ("B" if sa is None else "A") + " covers the other"
                dep_a = ca[0] < args.pr_audit_indep * (ca[0] + both_tp)     # both hold: each needs its own evidence
                dep_b = cb[0] < args.pr_audit_indep * (cb[0] + both_tp)
                if dep_a or dep_b:
                    return "5 co-occurrence: " + ("A and B rest" if dep_a and dep_b else
                                                  "B rests" if dep_b else "A rests") + " on the other"
                return "3 complementary"

            def pair_diag(ta, tb_, na, nb):
                ma = [Xv[:, list(ta)].all(1) for Xv, _o, _a in vfr]
                mb = [Xv[:, list(tb_)].all(1) for Xv, _o, _a in vfr]
                pv = np.zeros((len(vfr), 3, 2), np.int64)    # per video: A only, B only, both (onsets, false episodes)
                for vi, (_X, o_, a_) in enumerate(vfr):
                    pv[vi] = pair_events(ma[vi], mb[vi], o_, a_, args.pr_episode_gap, args.pr_event_lead)
                tot = pv.sum(0)
                v_val = verdict(tot[0], tot[1], args.pr_audit_support, tot[2][0])
                bv = []
                for b_ in boot:
                    t_ = pv[b_].sum(0)
                    bv.append(verdict(t_[0], t_[1], args.pr_audit_support, t_[2][0]))
                agree = float(np.mean([x == v_val for x in bv])) if bv else float("nan")
                fa_, fb_ = Xtr_[:, list(ta)].all(1), Xtr_[:, list(tb_)].all(1)
                trc = []
                for m_ in (fa_ & ~fb_, fb_ & ~fa_):
                    pos_, neg_ = int((m_ & ytr_).sum()), int((m_ & ~ytr_).sum())
                    trc.append((pos_, neg_, pos_ / max(pos_ + w * neg_, 1e-9)))
                tr_side = lambda c: None if c[0] + c[1] < args.pr_audit_train_support else (
                    "holds" if c[2] >= args.pr_min_prec else "fails")
                sa_t, sb_t = tr_side(trc[0]), tr_side(trc[1])
                v_tr = verdict((1, 0) if sa_t == "holds" else (0, 1) if sa_t == "fails" else (0, 0),
                               (1, 0) if sb_t == "holds" else (0, 1) if sb_t == "fails" else (0, 0), 1)
                case = v_val
                # (2026-12-10) the train rows (per frame, subsampled negatives) are reported, no veto; the bootstrap
                # checks only "complementary" (a refutation is a binomial test already)
                if v_val[0] == "3" and agree == agree and agree < 1 - args.pr_audit_alpha:
                    case = f"4 unstable (bootstrap {agree:.2f})"
                sa_, sb_ = {stem_(a) for a in ta}, {stem_(a) for a in tb_}
                da, db = sorted(sa_ - sb_), sorted(sb_ - sa_)
                ga, gb = {grp_(x) for x in da}, {grp_(x) for x in db}
                synonyms = len(ga | gb) == 1 and ga == gb
                refine = not da or not db       # one adds conditions to the other: one explanation, two specificities
                if refine:
                    case = "R refinement (" + ("B adds " + ", ".join(db) if not da else "A adds " + ", ".join(da)) \
                        + "; " + v_val + ")"
                targets = sorted(g_ for g_ in ga | gb if is_agent(g_))
                need = case[0] in "145" and not synonyms
                action = ("same explanation at another specificity: no intervention" if refine else
                          "synonyms (one group: merge, no intervention)" if synonyms and case[0] in "145" else
                          ("intervene: do(" + ", ".join(targets) + ")" if targets else
                           "intervene: no agent differs (needs another kind of intervention)") if need else
                          "keep both (OR)" if case[0] == "3" else
                          "eliminate " + case.split(": ")[1] + " without an intervention" if case[0] == "2" else
                          "nested: keep the wider; not a refutation" if case.startswith("1b") else "no decision")
                prc_ = lambda c: c[0] / max(c[0] + c[1], 1)
                return {"A": na, "B": nb, "A_only_stems": da, "B_only_stems": db,
                        "val": {"A_only": [int(x) for x in tot[0]], "B_only": [int(x) for x in tot[1]],
                                "both": [int(x) for x in tot[2]], "p_A_only": prc_(tot[0]), "p_B_only": prc_(tot[1])},
                        "train": {"A_only": list(trc[0]), "B_only": list(trc[1])}, "verdict_val": v_val,
                        "verdict_train": v_tr, "boot_agree": agree, "case": case, "needs_intervention": need,
                        "targets": targets, "action": action}
            dis_rep = []
            sc_all = score(E_.sum(1))[0] if nk else np.zeros(0)
            # (2026-12-10, the user: the true rule is unknown in practice) every competing explanation against every
            # other, not only against the group's best (which may be the shortcut). Explanation = class signature:
            # the rule's stems with every agent stem replaced by its agent class (all pedestrian variants are one
            # explanation "pedestrian"; interventions act on classes). Per signature its best rule by val score;
            # the --pr_audit_reps best signatures of the group, all pairs (A = the higher score).
            def csig(r):
                out = set()
                for a in r:
                    st = stem_(a)
                    g_ = grp_(st)
                    out.add(("!" if st.startswith("!") else "") + "class:" + g_ if is_agent(g_) else st)
                return frozenset(out)
            for gi, g in enumerate(groups):
                by_sig = {}
                for k in sorted(g, key=lambda k: -sc_all[k]):
                    by_sig.setdefault(csig(rules[kept[k]]), k)
                reps = list(by_sig.values())[:args.pr_audit_reps]
                # (2026-12-10) competitors only: explanations with a similar amount of data (the user's criterion).
                # Narrow explanations nested in a wide one (7-60 of 177 onsets) cannot change R; pairs among them
                # requested interventions at rho 0.9, eps 0 although the pedestrian explanation was refuted.
                det_ = {k: int(E_[k].sum(0)[2]) for k in reps}
                top_ = max(det_.values()) if det_ else 0
                n_rep_all = len(reps)
                reps = [k for k in reps if det_[k] >= args.pr_audit_min_share * top_]
                for x_ in range(len(reps)):
                    for y_ in range(x_ + 1, len(reps)):
                        ka, kb = reps[x_], reps[y_]
                        d_ = pair_diag(rules[kept[ka]], rules[kept[kb]], text(rules[kept[ka]]), text(rules[kept[kb]]))
                        d_.update(group=gi, kind="explanations", score_A=float(sc_all[ka]), score_B=float(sc_all[kb]),
                                  signatures=len(by_sig), competitors=len(reps), reps_before_share=n_rep_all)
                        dis_rep.append(d_)
            rt_ = [r_ for r_ in refs if r_.get("t") is not None]
            for ra in [r_ for r_ in rt_ if r_["kind"] == "true"][:3]:
                for rb in [r_ for r_ in rt_ if r_["kind"] != "true"]:
                    d_ = pair_diag(ra["t"], rb["t"], ra["name"] + ": " + ra["rule"], rb["name"] + ": " + rb["rule"])
                    d_.update(group=None, kind="reference: true vs " + rb["kind"])
                    dis_rep.append(d_)
            # (2026-12-11, the user) confounding strength, method-free: from the reference pairs true vs shortcut
            # only (the learned rules play no part). c = the share of the cause's detected val onsets the shortcut
            # detects too (co-detection at the event's time); q = the shortcut's detected onsets / the cause's;
            # p = P(X <= tp | n, 0.7) for the shortcut alone (small: the data refute it). CS = c * min(q, 1) * p:
            # 1 = the shortcut fires at every cause event and the observational data never refute it.
            from scipy.stats import binom as _bn
            conf_rows = []
            for d_ in dis_rep:
                if not d_["kind"].startswith("reference: true vs shortcut"):
                    continue
                v_ = d_["val"]
                det_t = v_["A_only"][0] + v_["both"][0]
                c_ = v_["both"][0] / max(det_t, 1)
                q_ = (v_["B_only"][0] + v_["both"][0]) / max(det_t, 1)
                nS = v_["B_only"][0] + v_["B_only"][1]
                p_ = 1.0 if nS == 0 else float(_bn.cdf(v_["B_only"][0], nS, args.pr_min_prec))
                conf_rows.append({"true": d_["A"], "shortcut": d_["B"], "c": c_, "q": q_, "s_alone": v_["B_only"][:2],
                                  "p": p_, "cs": c_ * min(q_, 1.0) * p_})
            conf_rows.sort(key=lambda r_: -r_["cs"])
            # (2026-12-11) the STRONGEST shortcut: hand-written shortcut refs underestimate the confounding (B1b: the
            # refs gave CS 0, yet without interventions R took Wait2X conjunctions of val P 0.94). Every candidate
            # rule is evaluated on the val videos with the cause removed (--pr_cs_cause_agent: its boxes deleted and
            # the video re-read; --pr_cs_exclude: the cause's atom stems set false, e.g. bk:must_yield), so a rule
            # can only fire through the rest of the scene; its CS against the first true reference is computed and
            # the highest one reported (a lower bound of the truly strongest shortcut: the candidates are the pool).
            cs_strong = []
            t_true = next((r_ for r_ in refs if r_["kind"] == "true" and r_.get("t") is not None), None)
            if t_true is not None and (args.pr_cs_cause_agent or args.pr_cs_exclude):
                t_cs = time.time()
                excl_ = [x.strip() for x in args.pr_cs_exclude.split(",") if x.strip()]
                K0_ = len(names) - len(neg_of)
                ex_pos = np.array([any(names[j].split("@")[0] == e or names[j].split("@")[0].startswith(e)
                                       for e in excl_) for j in range(K0_)], dtype=bool) if excl_ else None
                if args.pr_cs_cause_agent:
                    dr_c = (Path(truth["cache_dir"]).parent if truth is not None and truth.get("cache_dir")
                            else args.output_dir) / f"cs_drop_{args.exp}_{args.pr_cs_cause_agent}"
                    (dr_c / "gt").mkdir(parents=True, exist_ok=True)
                    cpaths = []
                    for f_ in paths["val"]:
                        d_ = json.loads(Path(f_).read_text())
                        for fr_ in d_["data"]["frames"].values():
                            fr_["annos"] = {b_: a_ for b_, a_ in (fr_.get("annos") or {}).items()
                                            if not str(a_.get("tube_uid", "")).endswith(f"-{args.pr_cs_cause_agent}")}
                        o_ = dr_c / "gt" / Path(f_).name
                        _atomic_write(o_, json.dumps(d_))
                        cpaths.append(str(o_))
                    _atomic_write(dr_c / "gt" / "label.json", (Path(paths["val"][0]).parent / "label.json").read_text())
                    if truth is not None and truth.get("world_dir"):
                        tenv_c = json.loads(os.environ.get("PR_TRUTH_ENVS") or "{}")
                        tenv_c.setdefault(str(dataset), {k: truth[k] for k in ("world_dir", "dataset", "cache_dir")})
                        tenv_c[str(dr_c)] = tenv_c[str(dataset)]        # the same world, only the boxes differ
                        os.environ["PR_TRUTH_ENVS"] = json.dumps(tenv_c)
                    xc_ = []
                    with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                             initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep,
                                                       names, (), extra, inv, names_prim, truth, bk, ac)) as ex_c:
                        for _v, Xf, _Bf, _o, _a in fmap(ex_c, process_full, cpaths):
                            xc_.append(Xf)
                else:
                    xc_ = [Xv[:, :K0_].copy() for Xv, _o, _a in vfr]
                if len(xc_) == len(vfr):
                    xcs = []
                    for Xf in xc_:
                        Xf = Xf.copy()
                        if ex_pos is not None:
                            Xf[:, ex_pos] = False
                        xcs.append(np.concatenate([Xf, ~Xf[:, neg_src], np.ones((len(Xf), 1), bool)], axis=1))
                    tot_ = np.zeros((len(R), 3), np.int64)
                    for vi, (Xv, o_, a_) in enumerate(vfr):
                        tp_, fp_, det_ = rule_events(xcs[vi], R, o_, np.asarray(a_, bool), args.pr_episode_gap,
                                                     args.pr_event_lead)
                        tot_ += np.stack([tp_, fp_, det_], 1)
                    prc_c = tot_[:, 0] / np.maximum(tot_[:, 0] + tot_[:, 1], 1)
                    # (2026-12-11 fix) a shortcut must pass the val keep test WITHOUT the cause (precision >=
                    # --pr_min_prec, >= 2 detected onsets), else it would never be learned; ranking all rules by
                    # detections x precision filled the top with broad P~0.45 atoms (B1b: ped.any:z>=14) that all
                    # failed p, so CS read 0 although R took precise standing-pedestrian conjunctions.
                    ok_c = (prc_c >= args.pr_min_prec) & (tot_[:, 2] >= 2)
                    top_ = np.nonzero(ok_c)[0]
                    top_ = top_[np.argsort(-tot_[top_, 2], kind="stable")][:args.pr_cs_top]
                    print(f"[Prim] strongest shortcut: {int(ok_c.sum())} of {len(R)} candidates precise without the "
                          f"cause (P >= {args.pr_min_prec}, >= 2 onsets)", flush=True)
                    for ci in top_:
                        if tot_[ci, 2] == 0:
                            continue
                        rr_ = list(rules[ci])
                        pv_ = np.zeros((3, 2), np.int64)
                        for vi, (Xv, o_, a_) in enumerate(vfr):
                            mt_ = Xv[:, list(t_true["t"])].all(1)
                            mc_ = xcs[vi][:, rr_].all(1)
                            pv_ += pair_events(mt_, mc_, o_, np.asarray(a_, bool), args.pr_episode_gap,
                                               args.pr_event_lead)
                        det_t = pv_[0][0] + pv_[2][0]
                        c_ = pv_[2][0] / max(det_t, 1)
                        q_ = (pv_[1][0] + pv_[2][0]) / max(det_t, 1)
                        nS = int(pv_[1][0] + pv_[1][1])
                        p_ = 1.0 if nS == 0 else float(_bn.cdf(pv_[1][0], nS, args.pr_min_prec))
                        cs_strong.append({"shortcut": text(rules[ci]), "c": c_, "q": q_, "s_alone": [int(pv_[1][0]),
                                          int(pv_[1][1])], "p": p_, "cs": c_ * min(q_, 1.0) * p_,
                                          "val_prec_without_cause": float(prc_c[ci]), "val_det": int(tot_[ci, 2])})
                    cs_strong.sort(key=lambda r_: -r_["cs"])
                    print(f"[Prim] strongest shortcut (cause removed: {args.pr_cs_cause_agent or ''} "
                          f"{args.pr_cs_exclude}): CS {cs_strong[0]['cs'] if cs_strong else 0:.2f} "
                          f"({cs_strong[0]['shortcut'] if cs_strong else '-'}); {len(top_)} candidates scored; "
                          f"{time.time() - t_cs:.0f} s", flush=True)
            return {"refs": refs, "pool": {"candidates": len(rules), "kept": len(kept)}, "groups": grp_rep,
                    "confounding": conf_rows, "cs_strongest": cs_strong[:10],
                    "cs_true_ref": t_true["name"] if t_true else None, "disagree": dis_rep,
                    "funnel": {"groups": len(groups), "rashomon": n_rash, "out": n_out, "screened": n_scr,
                               "ambiguous": n_amb}, "folds": args.pr_audit_folds, "boot": args.pr_audit_boot,
                    "time_s": time.time() - t_a}
        audit_rep = _audit()
        f_ = audit_rep["funnel"]
        print(f"[Prim] audit: {audit_rep['pool']['candidates']} candidates, {audit_rep['pool']['kept']} kept, "
              f"{f_['groups']} competing groups; Rashomon {f_['rashomon']} (out {f_['out']}), screened off "
              f"{f_['screened']}, ambiguous {f_['ambiguous']}; disagreement pairs {len(audit_rep['disagree'])}, "
              f"intervention requests {sum(d_['needs_intervention'] for d_ in audit_rep['disagree'])}; "
              f"{audit_rep['time_s']:.0f} s", flush=True)
    # ---- interventional selection (--pr_int, 2026-12-09; direction 1): the kept rules scored on k do(distractor)
    # pairs (synth/sumo/run.py --do_from; the brakes come from the re-simulation). A rule whose event precision on
    # them is below --pr_int_prec is contradicted by the interventions and dropped before the compression: the
    # observational data cannot tell "cause" from "cause OR confounder", the interventions can. Selection only:
    # the interventional videos are never training data.
    int_rep = None
    gbm_int_rows = None                         # (--pr_gbm_int data / balance) the do-pair rows for the GBM
    int_ban = np.zeros(len(names), bool)        # atoms that follow the distractor (--pr_int_mode family)
    int_request = None
    if args.pr_int and args.pr_int_on_request == "True" and audit_rep is not None:     # (2026-12-10) step 2 -> 3
        req_ = [d_ for d_ in audit_rep["disagree"] if d_["needs_intervention"]]
        targets_ = sorted({t for d_ in req_ for t in d_["targets"]})
        run_ = args.pr_int_class in targets_
        int_request = {"pairs_requesting": len(req_), "pairs": len(audit_rep["disagree"]), "targets": targets_,
                       "class": args.pr_int_class, "run": run_,
                       "by_target": {t: sum(t in d_["targets"] for d_ in req_) for t in targets_}}
        print(f"[Prim] interventions on request (--pr_int_on_request): {len(req_)} of {len(audit_rep['disagree'])} "
              f"disagreement pairs request one, targets {targets_ or '-'}; do({args.pr_int_class}) "
              + ("runs" if run_ else "is not requested: skipped (budget 0)"), flush=True)
    if args.pr_int and args.pr_bb_discover != "none":     # (2026-12-21) the black box decides what to intervene on
        bbm_ = args.pr_baseline_model if args.pr_bb_discover == "auto" else args.pr_bb_discover
        bb_ = bb_discover(bbm_, data, names, drop_ix, w, repeats=args.pr_bb_repeats, threads=args.pr_workers,
                          former_epochs=args.pr_former_epochs)
        ag_ = [r_ for r_ in bb_["ranking"] if r_["agent"]]
        top_ = [r_["group"] for r_ in ag_[:args.pr_bb_top]]
        rank_ = next((i + 1 for i, r_ in enumerate(ag_) if r_["group"] == args.pr_int_class), None)
        run_ = args.pr_int_class in top_
        int_request = {"selector": f"black box ({bbm_}, grouped permutation importance)", "targets": top_,
                       "class": args.pr_int_class, "class_rank": rank_, "agent_groups": len(ag_), "run": run_,
                       "bb": bb_, "rules_request": int_request}     # (the audit's request, if it ran: not used)
        print(f"[Prim] black-box discovery (--pr_bb_discover {args.pr_bb_discover}: {bbm_}, val AP "
              f"{bb_['val_ap']:.3f}, {bb_['seconds']} s); groups by permutation importance: "
              + "; ".join(f"{r_['group']}{'' if r_['agent'] else '*'} {r_['perm_drop']:+.4f}"
                          + (f" (gain {r_['gain']:.3f})" if r_["gain"] is not None else "")
                          for r_ in bb_["ranking"][:10])
              + f"  (* not intervenable); requests do({', '.join(top_) or '-'}); the do-pair class "
                f"{args.pr_int_class} ranks {rank_} of {len(ag_)} agent groups: "
              + ("the interventions run" if run_ else "NOT requested - the budget goes to another class, which "
                 "has no do-pairs here: counted as spent without a ban"), flush=True)
    if args.pr_int and (int_request is None or int_request["run"]):
        ds_i = Path(config.synthetic_dataset_path(args.machine, args.pr_int))
        if truth is not None and truth.get("world_dir") and not (ds_i / "meta" / "maps.json").exists():
            raise SystemExit(f"--pr_int {args.pr_int}: {ds_i}/meta/maps.json missing (the junction control of the "
                             f"arms; regenerate with the current synth/sumo/run.py --do_from)")
        order_i = json.loads((ds_i / "meta" / "do_split.json").read_text())["splits"]["int"]
        pairs_i = list(dict.fromkeys(re.sub(r"__ped[01]$", "", v) for v in order_i))
        try:                # (2026-12-14) do(cause) pairs (run.py --do_target cause): __ped1 = cause on, __ped0 = off
            tgt_i = json.loads((ds_i / "meta" / "do_pairs.json").read_text()).get("target", "distractor")
        except (OSError, ValueError):
            tgt_i = "distractor"
        if tgt_i == "cause" and args.pr_int_mode != "cause":
            print(f"[Prim] --pr_int {args.pr_int} intervenes on the cause: --pr_int_mode cause (was "
                  f"{args.pr_int_mode})", flush=True)
            args.pr_int_mode = "cause"
        if args.pr_int_random_ban >= 0 and args.pr_int_mode != "entity":
            print(f"[Prim] WARNING --pr_int_random_ban {args.pr_int_random_ban}: the random-ban control needs "
                  f"--pr_int_mode entity (here {args.pr_int_mode}); skipped, the true verdict is used", flush=True)
        if args.pr_int_seed >= 0:
            random.Random(args.pr_int_seed).shuffle(pairs_i)
        n_brk = {}
        if args.pr_int_brakes_first == "True":     # (2026-12-10) pairs with a brake first: a pair without one says
            lab_i = json.loads((ds_i / "gt" / "label.json").read_text())["av_action_labels"]   # nothing about causes
            hix = lab_i.index(args.pr_head) if args.pr_head in lab_i else None
            for p_ in pairs_i:
                c_ = 0
                # (2026-12-14) do(cause): every on arm brakes, so count the brakes of the SOURCE video - turn the
                # cause off where the effect happened (tl100: k = 2 drew one source without a brake, only one pair
                # could show the shortcut alarming without the cause)
                arms_ = ([dataset / "gt" / f"{p_}_gt.json"] if args.pr_int_mode == "cause" else
                         [ds_i / "gt" / f"{p_}__ped{a_}_gt.json" for a_ in (1, 0)])
                for f_ in arms_:
                    if hix is None or not f_.exists():
                        continue
                    fr_ = json.loads(f_.read_text())["data"]["frames"]
                    on_ = [hix in fr_[str(t + 1)].get("av_action_ids", []) for t in range(len(fr_))]
                    c_ += sum(1 for t in range(1, len(on_)) if on_[t] and not on_[t - 1])
                n_brk[p_] = c_
            pairs_i = sorted(pairs_i, key=lambda p_: n_brk.get(p_, 0) == 0)          # stable: the seed order inside
        desc_pairs = (pairs_i if args.pr_int_desc_n == 0 else
                      pairs_i[:args.pr_int_k or None] if args.pr_int_desc_n < 0 else
                      pairs_i[:max(args.pr_int_desc_n, args.pr_int_k)])   # (the k pairs come first: the same order)
        pairs_i = pairs_i[:args.pr_int_k or None]
        paths_i = [str(ds_i / "gt" / f"{p_}__ped{a_}_gt.json") for p_ in pairs_i for a_ in (1, 0)
                   if (ds_i / "gt" / f"{p_}__ped{a_}_gt.json").exists()]
        if truth is not None and truth.get("world_dir"):       # the workers read each video's world from its dataset
            tenv_ = json.loads(os.environ.get("PR_TRUTH_ENVS") or "{}")
            tenv_.setdefault(str(dataset), {k: truth[k] for k in ("world_dir", "dataset", "cache_dir")})
            cd_ = Path(truth["cache_dir"]).parent / f"int_{args.pr_int}"
            cd_.mkdir(parents=True, exist_ok=True)
            tenv_[str(ds_i)] = {"world_dir": str(ds_i / "meta" / "world"), "dataset": str(ds_i), "cache_dir": str(cd_)}
        drop_paths = []
        if args.pr_int_mode == "entity":   # (2026-12-10) the ped1 arm again with the distractor's boxes deleted: the
            dr_ = (Path(truth["cache_dir"]).parent if truth is not None and truth.get("cache_dir")   # atoms that change
                   else args.output_dir) / f"int_drop_{args.pr_int}"          # describe it (frame-aligned, exact)
            (dr_ / "gt").mkdir(parents=True, exist_ok=True)
            for p_ in desc_pairs:                   # (2026-12-12) all describe pairs, not only the k pairs
                f_ = ds_i / "gt" / f"{p_}__ped1_gt.json"
                if not f_.exists():
                    continue
                d_ = json.loads(f_.read_text())
                for fr_ in d_["data"]["frames"].values():
                    fr_["annos"] = {b: a for b, a in (fr_.get("annos") or {}).items()
                                    if not str(a.get("tube_uid", "")).endswith(f"-{args.pr_int_agent}")}
                for k_ in list(d_["data"].get("agent_tubes") or {}):
                    if f"-{args.pr_int_agent}-" in k_ or k_.endswith(f"-{args.pr_int_agent}"):
                        d_["data"]["agent_tubes"].pop(k_)
                o_ = dr_ / "gt" / f"{p_}__ped1_gt.json"
                _atomic_write(o_, json.dumps(d_))       # (2026-12-13) parallel runs share this folder
                drop_paths.append((str(f_), str(o_)))
            shutil_lab = ds_i / "gt" / "label.json"
            _atomic_write(dr_ / "gt" / "label.json", shutil_lab.read_text())
            if truth is not None and truth.get("world_dir"):
                tenv_[str(dr_)] = tenv_[str(ds_i)]          # the same world (the boxes only differ)
        if truth is not None and truth.get("world_dir"):
            os.environ["PR_TRUTH_ENVS"] = json.dumps(tenv_)
        Rk_ = [list(rules[i]) for i in kept]
        hyps_i = []
        if args.pr_hyp:
            for h in expand_hyps(json.loads(Path(args.pr_hyp).read_text())["hypotheses"], names):
                t_ = hyp_terms(h)
                if all(a.lstrip("!") in pos_of for t in t_ for a in t):
                    hyps_i.append((h["name"], hyp_text(t_), t_))
        acc_r = np.zeros((len(Rk_), 5), np.int64)
        acc_h = np.zeros((len(hyps_i), 5), np.int64)
        per_r, per_h, on_v, per_a = {}, {}, {}, {}   # per video: counts per rule / hypothesis, its onsets, atom frames
        desc = np.zeros(len(names), np.int64)        # entity mode: per atom, the ped1 arms where deleting the
        n_desc = 0                                   # distractor's boxes changes it (frame-aligned)
        desc_chg = np.zeros(len(names), np.int64)    # (2026-12-13) frames where it changes /
        desc_on = np.zeros(len(names), np.int64)     # frames where it holds in either version
        dpk1, dpk0 = [], []                          # (--pr_int_rule_check) every atom's frames, bit-packed
        xs_i = {}
        n_on_i = 0
        with ProcessPoolExecutor(args.pr_workers, initializer=_init,
                                 initargs=(labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, (),
                                           extra, inv, names_prim, truth, bk, ac)) as ex_i:
            for _v, Xf, _Bf, o_, a_ in fmap(ex_i, process_full, paths_i):
                Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                n_on_i += len(o_)
                cr_ = np.array([event_counts(Xf[:, r_].all(1), o_, a_, args.pr_episode_gap, args.pr_event_lead)
                                for r_ in Rk_], np.int64).reshape(len(Rk_), 5)
                ch_ = np.array([event_counts(hyp_mask(Xf, t_, pos_of), o_, a_, args.pr_episode_gap,
                                             args.pr_event_lead) for (_n, _t, t_) in hyps_i],
                               np.int64).reshape(len(hyps_i), 5)
                acc_r += cr_
                acc_h += ch_
                per_r[_v], per_h[_v], on_v[_v] = cr_, ch_, len(o_)
                per_a[_v] = Xf.sum(0).astype(np.int64)      # frames each atom holds (the atom-level contrast)
                xs_i[_v] = (Xf, o_, a_)                     # (--pr_int_research) the contrast of the new pool
            for c0_ in range(0, len(drop_paths), 16):   # (2026-12-12) in chunks: 200 arms x 13k atoms x 2 is too
                ch_ = drop_paths[c0_:c0_ + 16]             # much memory at once
                fx_ = {_v: Xf for _v, Xf, _Bf, _o, _a in fmap(ex_i, process_full, [a for a, _b in ch_])}
                for _v, Xf, _Bf, _o, _a in fmap(ex_i, process_full, [b for _a2, b in ch_]):
                    X1 = fx_.get(_v)
                    if X1 is None or len(X1) != len(Xf):
                        continue
                    X1 = np.concatenate([X1, ~X1[:, neg_src]], axis=1)[:, :len(names)]
                    X0 = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)[:, :len(names)]
                    chg_ = X1 != X0
                    desc += chg_.any(0)
                    if args.pr_int_rule_check == "True":
                        dpk1.append(np.packbits(X1.T, axis=1))
                        dpk0.append(np.packbits(X0.T, axis=1))
                    desc_chg += chg_.sum(0)
                    desc_on += (X1 | X0).sum(0)
                    n_desc += 1
            if args.pr_gbm_int in ("data", "balance"):  # (2026-12-11) the do-pair arms as GBM training rows (the
                gx_, gy_ = [], []                       # same row sampling and target window as the train videos)
                for _v, X_, _t, o_r, _ons in fmap(ex_i, process_units, paths_i):
                    gx_.append(np.concatenate([X_, ~X_[:, neg_src]], axis=1))
                    gy_.append(np.asarray(o_r) >= 0)
                if gx_:
                    gbm_int_rows = (np.concatenate(gx_), np.concatenate(gy_))

        # paired contrast (2026-12-09): do(distractor) leaves the brakes alone, so a rule whose alarms (detected onsets
        # + false episodes) differ between the two arms of a pair follows the distractor, not the cause. The arms are
        # not frame-aligned (SUMO's random streams shift), hence counts per arm; the perception noise is drawn per
        # source video, the same in both arms. Only the pairs whose arms have the same number of onsets count.
        def pair_signs(per, m_):
            up, dn = np.zeros(m_, np.int64), np.zeros(m_, np.int64)
            n_ = 0
            for p_ in pairs_i:
                v1, v0 = f"{p_}__ped1", f"{p_}__ped0"
                if v1 not in per or v0 not in per or on_v[v1] != on_v[v0]:
                    continue
                n_ += 1
                s_ = (per[v1][:, 2] + per[v1][:, 1]) - (per[v0][:, 2] + per[v0][:, 1])
                up, dn = up + (s_ > 0), dn + (s_ < 0)
            return up, dn, n_
        def cause_signs(per, m_):
            """(2026-12-14) do(cause) pairs: the cause-on arm has more brakes than the cause-off arm. A rule that
            follows the cause alarms only in the on arm; one that alarms in the off arm (a false episode there) holds
            without the cause - it rests on something the intervention left alone (the distractor, its state)."""
            fol, stay = np.zeros(m_, np.int64), np.zeros(m_, np.int64)
            n_ = 0
            for p_ in pairs_i:
                v1, v0 = f"{p_}__ped1", f"{p_}__ped0"
                if v1 not in per or v0 not in per or on_v[v1] <= on_v[v0]:
                    continue
                n_ += 1
                st_ = per[v0][:, 1] > 0
                stay += st_
                fol += (per[v1][:, 0] > 0) & ~st_
            return fol, stay, n_
        sig_fn = cause_signs if args.pr_int_mode == "cause" else pair_signs
        up_r, dn_r, n_pairs_ok = sig_fn(per_r, len(Rk_))
        up_h, dn_h, _n = sig_fn(per_h, len(hyps_i))
        ep_ = acc_r[:, 0] + acc_r[:, 1]
        prec_i = np.where(ep_ > 0, acc_r[:, 0] / np.maximum(ep_, 1), np.nan)
        fam_rep = None
        if args.pr_int_mode == "cause":
            bad_i = dn_r >= args.pr_int_cause_pairs
        elif args.pr_int_mode in ("pair", "family", "entity"):
            bad_i = (np.abs(up_r - dn_r) >= args.pr_int_pairs) if n_pairs_ok else np.zeros(len(Rk_), bool)
        else:
            bad_i = (ep_ > 0) & (prec_i < args.pr_int_prec)
        if args.pr_int_mode == "cause" and args.pr_int_cause_family == "True" and len(Rk_):
            # (2026-12-14) the cause-side verdict generalised to atom families, as the distractor side does (a
            # rule-level test only refutes the rules that fire on the k pairs: tlc100 kept oncoming-brake variants that
            # were silent on its 2 pairs, flip FA 1.29 / 1.46). A family (agent group + primitive, selector, cut and
            # window ignored; a bound atom has one per literal: veh.v:{Brake & hw<7.1} -> veh:Brake, veh:hw) is
            # implicated when a dropped rule uses it, and acquitted when a rule that follows the cause (alarms in an
            # on arm, never in an off arm) needs it: without that family's atoms the rest of the rule no longer
            # follows (it alarms in an off arm, or is empty). Implicated and not acquitted -> banned; every kept rule
            # with a banned atom is dropped and the search runs again without them (--pr_int_research).
            fam_cache_ = {}

            def fams_of(j_):
                if j_ not in fam_cache_:
                    b_ = names[j_].lstrip("!")
                    g_, _s, rest_ = b_.partition(".")
                    out_ = set()
                    if (g_ in GROUPS or g_ == "tl") and ":" in rest_:
                        body_ = rest_.split(":", 1)[1]
                        lits_ = body_[1:-1].split(" & ") if body_.startswith("{") and body_.endswith("}") else [body_]
                        for l_ in lits_:
                            st_ = re.sub(r"(>=|<|>)$", "", atom_parts(l_.strip())[0])
                            out_.add(f"{g_}:{st_}")
                    fam_cache_[j_] = frozenset(out_)
                return fam_cache_[j_]

            def follows_(r_):
                """(follows in >= 1 pair, alarms in no off arm) of the conjunction r_ on the pairs."""
                if not r_:
                    return False
                fo_ = st_ = 0
                for p_ in pairs_i:
                    v1, v0 = f"{p_}__ped1", f"{p_}__ped0"
                    if v1 not in xs_i or v0 not in xs_i or on_v[v1] <= on_v[v0]:
                        continue
                    c1_ = event_counts(xs_i[v1][0][:, r_].all(1), xs_i[v1][1], xs_i[v1][2], args.pr_episode_gap,
                                       args.pr_event_lead)
                    c0_ = event_counts(xs_i[v0][0][:, r_].all(1), xs_i[v0][1], xs_i[v0][2], args.pr_episode_gap,
                                       args.pr_event_lead)
                    st_ += c0_[1] > 0
                    fo_ += (c1_[0] > 0) and not c0_[1] > 0
                return fo_ > 0 and st_ == 0
            def cause_fams(Rk, bad, up, dn, kept_, rules_, text_, acquitted_before=()):
                """(implicated families with counts, acquitted {family: rule}, banned families, followers) of a pool."""
                imp_ = {}
                for j in np.nonzero(bad)[0]:
                    for a_ in Rk[j]:
                        for f_ in fams_of(a_):
                            imp_[f_] = imp_.get(f_, 0) + 1
                fol_ = np.nonzero((up > 0) & (dn == 0))[0]
                acq_ = {}
                for j in fol_:
                    fs_ = set().union(*(fams_of(a_) for a_ in Rk[j])) & set(imp_)
                    for f_ in fs_:
                        rest_ = [a_ for a_ in Rk[j] if f_ not in fams_of(a_)]
                        if not follows_(rest_):
                            acq_.setdefault(f_, text_(rules_[kept_[j]]))
                ban_ = sorted(f_ for f_ in imp_ if f_ not in acq_ and f_ not in acquitted_before)
                return imp_, acq_, ban_, fol_
            implicated_, acquit_, ban_f_, followers_ = cause_fams(Rk_, bad_i, up_r, dn_r, kept, rules, text)
            int_ban = np.array([bool(fams_of(j) & set(ban_f_)) for j in range(len(names))], bool)
            uses_ban = np.array([bool(int_ban[np.asarray(r_)].any()) for r_ in Rk_]) if len(Rk_) else np.zeros(0, bool)
            bad_i = bad_i | uses_ban
            fam_rep = {"mode": "cause_family", "stems": ban_f_, "banned_atoms": int(int_ban.sum()),
                       "rules_with_banned": int(uses_ban.sum()), "followers": int(len(followers_)),
                       "implicated": dict(sorted(implicated_.items(), key=lambda kv: -kv[1])),
                       "acquitted": acquit_}
        if args.pr_int_mode == "entity":    # (2026-12-10) which atoms describe the distractor is exact (they change
            base_of = lambda n_: n_.lstrip("!")      # when its boxes are deleted, frame-aligned); whether it is a cause
            agent_atom = np.array([base_of(n_).split(".", 1)[0] in GROUPS or base_of(n_).startswith("tl.")  # is
                                   for n_ in names])                                 # counted on the pairs with a brake
            desc_share = desc_chg / np.maximum(desc_on, 1)
            described = (desc > 0) & (desc_share >= args.pr_int_desc_frac)
            sel_share = {}                  # (2026-12-13) per selector: atoms that change at all, banned, share
            for j in np.nonzero((desc > 0) & agent_atom)[0]:
                b_ = base_of(names[j])
                if names[j].startswith("!"):
                    continue
                sel_share.setdefault(b_.split(":", 1)[0], []).append(float(desc_share[j]))
            sel_share = {k: {"changed": len(v), "described": int(sum(x >= args.pr_int_desc_frac for x in v)),
                             "median_share": float(np.median(v)), "max_share": float(np.max(v))}
                         for k, v in sorted(sel_share.items())}
            n_inf = n_chg = 0
            for p_ in pairs_i:
                v1, v0 = f"{p_}__ped1", f"{p_}__ped0"
                if v1 in on_v and v0 in on_v and (on_v[v1] > 0 or on_v[v0] > 0):
                    n_inf += 1
                    n_chg += on_v[v1] != on_v[v0]
            no_cause = n_inf >= args.pr_int_min_inf and n_chg <= args.pr_int_max_changed
            flag_a = described & agent_atom
            if no_cause:
                if args.pr_int_ban_scope == "group":
                    grp_ = {base_of(names[j]).split(".", 1)[0] for j in np.nonzero(flag_a)[0]}
                    int_ban = np.array([agent_atom[i] and base_of(n_).split(".", 1)[0] in grp_
                                        for i, n_ in enumerate(names)])
                elif args.pr_int_ban_scope == "stem":
                    stems_ = {atom_parts(base_of(names[j]))[0] for j in np.nonzero(flag_a)[0]}
                    int_ban = np.array([atom_parts(base_of(n_))[0] in stems_ for n_ in names]) & agent_atom
                else:
                    fl_ = {base_of(names[j]) for j in np.nonzero(flag_a)[0]}
                    int_ban = np.array([base_of(n_) in fl_ for n_ in names]) & agent_atom
            rnd_ban = None                  # (2026-12-15, R1 control) --pr_int_random_ban: a random ban of the same
            if args.pr_int_random_ban >= 0:     # size replaces the true one; no information about the distractor
                if not no_cause or not int_ban.any():       # (no contrast, no rule deletion check) is used
                    print(f"[Prim] random-ban control (--pr_int_random_ban {args.pr_int_random_ban}): no true ban "
                          f"(no_cause {bool(no_cause)}, {int(int_ban.sum())} atoms) - nothing to replace", flush=True)
                elif args.pr_int_ban_scope == "group":
                    print(f"[Prim] WARNING random-ban control: --pr_int_ban_scope group bans whole agent groups, no "
                          f"stem of the same groups is left to draw from; skipped, the true ban is used", flush=True)
                else:
                    Xtr_rb = data["train"]["X"]         # live: the GBM's columns (>= 5 positive train frames)
                    ytr_rb = np.array([k_ is not None for k_ in data["train"]["keys"]], bool)
                    int_ban, rnd_ban = random_ban(names, int_ban, desc, args.pr_int_random_ban,
                                                  scope=args.pr_int_ban_scope,
                                                  live=(Xtr_rb[ytr_rb].sum(0) >= 5)
                                                  if Xtr_rb.shape[1] == len(names) else None)
                    rnd_ban.update(contrast="off", rule_check="off")
                    print(f"[Prim] random-ban control (--pr_int_random_ban {rnd_ban['seed']}): the true ban "
                          f"({rnd_ban['true_banned_atoms']} atoms, {rnd_ban['true_live_atoms']} live, "
                          f"{len(rnd_ban['true_stems'])} stems) replaced by {rnd_ban['banned_atoms']} atoms "
                          f"({rnd_ban['banned_live_atoms']} live) of {len(rnd_ban['stems'])} random stems "
                          f"({rnd_ban['candidate_stems']} candidates: same groups, not describing the distractor"
                          + ("; TOO FEW candidates" if rnd_ban["short"] else "") + "); e.g. "
                          + ", ".join(rnd_ban["stems"][:6]) + "; paired contrast and rule check off", flush=True)
            uses_ban = np.array([bool(int_ban[np.asarray(r_)].any()) for r_ in Rk_]) if len(Rk_) else np.zeros(0, bool)
            bad_i = (bad_i | uses_ban) if rnd_ban is None else uses_ban     # (random ban: no paired contrast)
            fam_rep = {"mode": "entity", "flagged_atoms": int(flag_a.sum()), "banned_atoms": int(int_ban.sum()),
                       "scope": args.pr_int_ban_scope, "p": float("nan"),
                       "informative_pairs": n_inf, "changed_pairs": n_chg, "no_cause": bool(no_cause),
                       "stems": sorted({atom_parts(base_of(names[j]))[0] for j in np.nonzero(flag_a)[0]}),
                       "flagged_not_agent": sorted({atom_parts(base_of(names[j]))[0]
                                                    for j in np.nonzero(described & ~agent_atom)[0]}),
                       "top": [], "rules_with_banned": int(uses_ban.sum()), "drop_videos": n_desc,
                       "desc_pairs": len(desc_pairs), "desc_frac": args.pr_int_desc_frac, "by_selector": sel_share,
                       "stem_share": dict(sorted(
                           ((st_, max(float(desc_share[j]) for j in js_)) for st_, js_ in _group_stems(
                               [j for j in np.nonzero((desc > 0) & agent_atom)[0] if not names[j].startswith("!")],
                               names, atom_parts)), key=lambda kv: -kv[1])[:300]),
                       # (2026-12-15) the final ban per stem (the ban audit by atom family) and the R1 control
                       "banned_per_stem": dict(Counter(atom_parts(base_of(names[j]))[0]
                                                       for j in np.nonzero(int_ban)[0]).most_common()),
                       "random_ban": rnd_ban}
        if args.pr_int_mode == "family":    # (2026-12-09) the atoms themselves: those that hold on more frames with
            from scipy.stats import binomtest              # the distractor than without it (or fewer), consistently
            ua = np.zeros(len(names), np.int64)            # over the pairs, describe the distractor; with their family
            da = np.zeros(len(names), np.int64)            # they are banned: the rules that use them are dropped and
            chg_o = np.zeros(len(names), np.int64)         # the compression, the residual rules and the timing
            for p_ in pairs_i:                             # corrector never use them (a rule-level test alone let
                v1, v0 = f"{p_}__ped1", f"{p_}__ped0"      # them back in through the m-of-n options)
                if v1 in per_a and v0 in per_a:
                    d_ = per_a[v1][:len(names)] - per_a[v0][:len(names)]
                    if on_v[v1] == on_v[v0]:               # the brakes did not change: the atom describes a non-cause
                        ua += d_ > 0
                        da += d_ < 0
                    else:                                  # they did: the distractor is a cause here - an atom that
                        chg_o += d_ != 0                   # changes in such pairs is not banned (below)
            nt_ = ua + da
            cand_a = np.nonzero(nt_ >= 3)[0]
            pv_a = np.ones(len(names))
            for j in cand_a:
                pv_a[j] = binomtest(int(ua[j]), int(nt_[j]), 0.5).pvalue
            base_of = lambda n_: n_.lstrip("!")
            agent_atom = np.array([base_of(n_).split(".", 1)[0] in GROUPS or base_of(n_).startswith("tl.")
                                   for n_ in names])
            flag_all = (pv_a < args.pr_int_atom_p) & (chg_o <= np.maximum(1, 0.1 * nt_))   # the brakes (almost)
            # never change when it does
            flag_a = flag_all & agent_atom
            if args.pr_int_ban_scope == "group":
                grp_ = {base_of(names[j]).split(".", 1)[0] for j in np.nonzero(flag_a)[0]}
                int_ban = np.array([agent_atom[i] and base_of(n_).split(".", 1)[0] in grp_ for i, n_ in enumerate(names)])
            elif args.pr_int_ban_scope == "stem":
                stems_ = {atom_parts(base_of(names[j]))[0] for j in np.nonzero(flag_a)[0]}
                int_ban = np.array([atom_parts(base_of(n_))[0] in stems_ for n_ in names]) & agent_atom
            else:
                fl_ = {base_of(names[j]) for j in np.nonzero(flag_a)[0]}
                int_ban = np.array([base_of(n_) in fl_ for n_ in names]) & agent_atom
            uses_ban = np.array([bool(int_ban[np.asarray(r_)].any()) for r_ in Rk_]) if len(Rk_) else np.zeros(0, bool)
            bad_i = bad_i | uses_ban
            top_ = sorted(np.nonzero(flag_a)[0], key=lambda j: pv_a[j])[:30]
            fam_rep = {"flagged_atoms": int(flag_a.sum()), "banned_atoms": int(int_ban.sum()),
                       "flagged_not_agent": sorted({atom_parts(base_of(names[j]))[0]
                                                    for j in np.nonzero(flag_all & ~agent_atom)[0]}),
                       "scope": args.pr_int_ban_scope, "p": args.pr_int_atom_p,
                       "stems": sorted({atom_parts(base_of(names[j]))[0] for j in np.nonzero(flag_a)[0]}),
                       "top": [{"atom": names[j], "more_with": int(ua[j]), "more_without": int(da[j]),
                                "p": float(pv_a[j])} for j in top_],
                       "rules_with_banned": int(uses_ban.sum())}
        risk_min = max(int(acc_r[:, 4].max()) if len(acc_r) else 0, int(acc_h[:, 4].max()) if len(acc_h) else 0,
                       1) / FPS / 60
        int_rep = {"family": fam_rep, "dataset": args.pr_int, "pairs": len(pairs_i), "videos": len(paths_i), "onsets": n_on_i,
                   "prec": args.pr_int_prec, "seed": args.pr_int_seed, "kept_before": len(kept),
                   "mode": args.pr_int_mode, "min_pairs": (args.pr_int_cause_pairs if args.pr_int_mode == "cause" else args.pr_int_pairs), "pairs_same_onsets": n_pairs_ok,
                   "dropped": int(bad_i.sum()), "silent": int((ep_ == 0).sum()),
                   "dropped_rules": sorted(({"rule": text(rules[kept[j]]), "int_true": int(acc_r[j, 0]),
                                             "int_false": int(acc_r[j, 1]), "val_precision": float(vprec[kept[j]]),
                                             "more_with": int(up_r[j]), "more_without": int(dn_r[j])}
                                            for j in np.nonzero(bad_i)[0]),
                                           key=lambda d: (-abs(d["more_with"] - d["more_without"]), -d["int_false"])),
                   "hyp": [{"name": n_, "rule": t_, "event": (int(c[0]) / max(int(c[0] + c[1]), 1),
                                                             int(c[2]) / max(int(c[3]), 1), int(c[1]) / risk_min),
                            "more_with": int(u_), "more_without": int(d_)}
                           for (n_, t_, _t), c, u_, d_ in zip(hyps_i, acc_h, up_h, dn_h)]}
        kept = kept[~bad_i]
        print(f"[Prim] interventions (--pr_int {args.pr_int}): {len(pairs_i)} pairs, {len(paths_i)} videos, {n_on_i} "
              f"onsets; {int_rep['dropped']} of {int_rep['kept_before']} kept rules contradicted ("
              + (f"alarm in the cause-off arm of >= {args.pr_int_cause_pairs} of {n_pairs_ok} pairs"
                 if args.pr_int_mode == "cause" else
                 f"paired contrast >= {args.pr_int_pairs} over {n_pairs_ok} pairs" if args.pr_int_mode in ("pair", "family", "entity")
                 else f"event precision < {args.pr_int_prec}")
              + (f"; cause families: banned {', '.join(fam_rep['stems']) or 'none'} ({fam_rep['banned_atoms']} atoms), "
                 f"{fam_rep['rules_with_banned']} kept rules use them; acquitted {', '.join(fam_rep['acquitted']) or 'none'}"
                 if fam_rep and fam_rep.get("mode") == "cause_family" else
                 f"; family: {fam_rep['flagged_atoms']} atoms follow the distractor, {fam_rep['banned_atoms']} banned "
                 f"({len(fam_rep['stems'])} families), {fam_rep['rules_with_banned']} kept rules use them"
                 if fam_rep else "")
              + f"), {int_rep['silent']} never fire; {len(kept)} kept", flush=True)
        # (2026-12-12, the user) re-search after the ban: dropping the rules that use a banned atom leaves the pool
        # the first search built around them (a near copy of the true rule was pruned in favour of the any-vehicle
        # version, which uses a banned atom - g100 on 02: R fell back to bk:dist_junction). Search again with the
        # banned atoms forbidden and rebuild the pool with the same chain; the paired contrast is checked again on
        # the new kept rules (the same pairs, no new intervention).
        del_fn_, del_rep_ = None, {}
        rnd_on_ = bool(fam_rep is not None and fam_rep.get("random_ban"))    # (2026-12-15) the R1 random-ban control:
        if (args.pr_int_rule_check == "True" and fam_rep is not None and fam_rep.get("no_cause")   # no rule check
                and args.pr_int_mode == "entity" and dpk1 and not rnd_on_):
            D1_, D0_ = np.concatenate(dpk1, axis=1), np.concatenate(dpk0, axis=1)

            def del_fn_(r_, D1_=D1_, D0_=D0_):
                """Share of the rule's frames (with or without the distractor) that change when it is deleted."""
                r_ = list(r_)
                f1 = np.bitwise_and.reduce(D1_[r_], axis=0)
                f0 = np.bitwise_and.reduce(D0_[r_], axis=0)
                on_ = int(LUT[f1 | f0].sum())
                return int(LUT[f1 ^ f0].sum()) / on_ if on_ else 0.0
            hyp_sh_ = []                    # the hypotheses' shares (diagnosis: is the threshold between them?)
            for (n_, t_, terms_) in hyps_i:
                if len(terms_) == 1 and all(a in pos_of for a in terms_[0]):
                    hyp_sh_.append({"name": n_, "share": round(del_fn_([pos_of[a] for a in terms_[0]]), 3)})
            del_rep_["hyp"] = hyp_sh_
            del_rep_["videos"] = len(dpk1)
        cause_iter_ = (args.pr_int_mode == "cause" and fam_rep is not None and fam_rep.get("mode") == "cause_family")
        rounds_ = []                        # (2026-12-14) cause families: one entry per extra round
        if args.pr_int_research == "True" and fam_rep is not None and (int_ban.any() or del_fn_ is not None):
          t_rs = time.time()
          kept_txt1 = [text(rules[i]) for i in kept]
          tr1_ = tr_rows
          for round_ in range(max(1, args.pr_int_cause_rounds if cause_iter_ else 1)):
            # (2026-12-14) cause mode: iterate implicate -> ban -> re-search -> contrast on the same pairs until a
            # round bans no new family (tlc100: round 1 left oncoming-car STATE families that no dropped rule of the
            # first pool used - veh:IncomLane, veh:Jun - so they were never implicated; flip FA 0.30 / 0.66)
            forbid_ = np.union1d(np.nonzero(int_ban[:bits["train"].K])[0], np.asarray(diag_ix, np.int64))
            trace2_ = {tg: {} for tg in trace_t} if trace_t else None
            rules2_ = _search_cached(forbid_, trace2_)
            pool_ = _pool(rules2_, trace2_, del_fn=del_fn_, del_out=del_rep_)
            (rules, exc_rep, n_cn, t_se, L, K, R, Rcand, vb, vpc, vnc, vcov, vprec, tpc, tnc, tcov_train, von, vlb, P0,
             vpv, sig_ok, ok, env_rep, vev, vprec_k, idx, vp, vn, rank_lb, rix_, why_, kept, tr_rows, pos_idx, learned,
             text) = (pool_[k_] for k_ in POOL_KEYS)
            trace_t = trace2_
            Rk2_ = [list(rules[i]) for i in kept]
            per2_ = {v_: np.array([event_counts(Xf_[:, r_].all(1), o_, a_, args.pr_episode_gap, args.pr_event_lead)
                                   for r_ in Rk2_], np.int64).reshape(len(Rk2_), 5)
                     for v_, (Xf_, o_, a_) in xs_i.items()}
            up2_, dn2_, _n = sig_fn(per2_, len(Rk2_))
            if args.pr_int_mode == "cause":         # (2026-12-14) the cause-side test on the new pool
                bad2_ = dn2_ >= args.pr_int_cause_pairs
            else:                                   # (random-ban control: no paired contrast either)
                bad2_ = (np.abs(up2_ - dn2_) >= args.pr_int_pairs) if n_pairs_ok and not rnd_on_ \
                    else np.zeros(len(Rk2_), bool)
            ban2_ = np.array([bool(int_ban[np.asarray(r_)].any()) for r_ in Rk2_], bool) if len(Rk2_) \
                else np.zeros(0, bool)               # (an exception literal can still name a banned atom)
            n_new_, kept_pre_ = len(kept), kept
            kept = kept[~(bad2_ | ban2_)]
            int_rep["research"] = {
                "forbidden_atoms": int(len(forbid_)), "candidates": len(rules), "passed": int(ok.sum()),
                "kept_new_search": n_new_, "dropped_contrast": int((bad2_ & ~ban2_).sum()),
                "dropped_banned": int(ban2_.sum()), "kept": len(kept), "seconds": round(time.time() - t_rs, 1),
                "kept_first": kept_txt1, "kept_rules": [text(rules[i]) for i in kept],
                "dropped_rules": [{"rule": text(rules[i_]), "more_with": int(u_), "more_without": int(d_),
                                   "banned": bool(b_)}
                                  for i_, u_, d_, c_, b_ in zip(kept_pre_, up2_, dn2_, bad2_, ban2_) if c_ or b_],
                "rule_check": del_rep_ or None,
                "trace_first": ([{"name": r_["name"], "kept": r_.get("kept", False)} for r_ in tr1_] if tr1_ else None),
                "trace": ([{"name": r_["name"], "kept": r_.get("kept", False)} for r_ in tr_rows] if tr_rows else None)}
            rr_ = int_rep["research"]
            print(f"[Prim] re-search without the {rr_['forbidden_atoms']} banned atoms (--pr_int_research): "
                  f"{rr_['candidates']} candidates, {rr_['passed']} pass, {rr_['kept_new_search']} kept after near "
                  f"copies, {rr_['dropped_contrast']} contradicted by the pairs, {rr_['dropped_banned']} use a banned "
                  f"atom; {len(kept)} kept (first pass {len(kept_txt1)}); {rr_['seconds']:.0f} s", flush=True)
            if rr_["trace"]:
                print(f"[Prim] trace after the re-search: "
                      + ", ".join(f"{r_['name']} {'kept' if r_['kept'] else '-'}" for r_ in rr_["trace"]), flush=True)
            if not cause_iter_:
                break
            # (2026-12-14) next round: the families of this pool's contradicted rules (a family once acquitted
            # stays acquitted: it is needed by a rule that follows the cause)
            imp2_, acq2_, ban2f_, _fol2 = cause_fams(Rk2_, bad2_, up2_, dn2_, kept_pre_, rules, text,
                                                      acquitted_before=set(fam_rep["acquitted"]))
            for k_, v_ in acq2_.items():
                fam_rep["acquitted"].setdefault(k_, v_)
            new_f_ = [f_ for f_ in ban2f_ if f_ not in fam_rep["stems"]]
            rounds_.append({"round": round_ + 2, "dropped_contrast": int(bad2_.sum()), "kept": len(kept),
                            "implicated": dict(sorted(imp2_.items(), key=lambda kv: -kv[1])), "new_banned": new_f_,
                            "kept_rules": [text(rules[i]) for i in kept][:40]})
            fam_rep["rounds"] = rounds_
            print(f"[Prim] cause families, round {round_ + 2}: {int(bad2_.sum())} rules contradicted; new banned "
                  f"families: {', '.join(new_f_) or 'none'}", flush=True)
            if not new_f_:
                break
            fam_rep["stems"] = sorted(set(fam_rep["stems"]) | set(new_f_))
            int_ban = np.array([bool(fams_of(j) & set(fam_rep["stems"])) for j in range(len(names))], bool)
            fam_rep["banned_atoms"] = int(int_ban.sum())
            uses2_ = np.array([bool(int_ban[np.asarray(rules[i])].any()) for i in kept], bool) if len(kept) \
                else np.zeros(0, bool)
            kept = kept[~uses2_]             # (the last round: no re-search left, but no banned atom stays in R)
    if diag_ix:                 # the hypotheses' bound atoms: never features of the GBM / residual / timing
        int_ban = int_ban.copy()
        int_ban[diag_ix] = True
    # test
    tb = bits["test"]
    Rk = R[kept]
    xpc, xnc, xcov = tb.stats(Rk)
    conf = vprec[kept]
    causes = {}
    bc = sorted(glob.glob(str(args.output_dir / "sync" / "*_brake_causes" / "brake_causes.json")))
    if bc:
        for r in json.loads(Path(bc[-1]).read_text())["rows"]:
            causes[(r["vid"], int(r["onset"]) - 1)] = r["category"]

    def cause(key):
        vid, o = key
        for d in (0, -1, 1, -2, 2):
            if (vid, o + d) in causes:
                return causes[(vid, o + d)]
        return "unknown"
    tcause = [cause(k) for k in tb.onsets]
    covered = xcov.any(0) if len(kept) else np.zeros(len(tb.onsets), bool)
    by_cause = defaultdict(lambda: [0, 0])
    for c, v in zip(tcause, covered):
        by_cause[c][0] += 1
        by_cause[c][1] += int(v)
    # rule score AP on the test rows (positives, then negatives; weights)
    p_all, n_all = tb.masks(Rk) if len(kept) else (np.zeros((0, tb.P.shape[1]), bool), np.zeros((0, tb.Nb.shape[1]), np.uint8))
    n_unp = np.unpackbits(n_all, axis=1)[:, :tb.N].astype(bool) if len(kept) else np.zeros((0, tb.N), bool)
    score = np.concatenate([(p_all * conf[:, None]).max(0) if len(kept) else np.zeros(tb.P.shape[1]),
                            (n_unp * conf[:, None]).max(0) if len(kept) else np.zeros(tb.N)])
    y_t = np.r_[np.ones(tb.P.shape[1]), np.zeros(tb.N)]
    sw = np.r_[np.ones(tb.P.shape[1]), np.full(tb.N, w)]
    ap_rules = float(average_precision_score(y_t, score, sample_weight=sw)) if tb.N and tb.P.shape[1] else float("nan")
    prec_rules = float((score[y_t == 1] > 0).sum() / max((score[y_t == 1] > 0).sum() + w * (score[y_t == 0] > 0).sum(), 1e-9))
    ap_gbm = float("nan")
    gbm, gbm_cols, gbm_top = None, None, None
    gbm_export = None
    mined_all_ = []                 # (--pr_cov_diag) set where the mined rules become the val-kept set p1
    gbm_int_info = {"variant": args.pr_gbm_int, "int_rows": 0, "int_pos": 0, "int_weight": 0.0, "banned": 0}
    if args.pr_baseline == "True":
        from sklearn.ensemble import HistGradientBoostingClassifier
        tr = data["train"]
        ytr = np.array([k is not None for k in tr["keys"]])
        Xg_, sw_ = tr["X"], np.where(ytr, 1.0, w)
        if args.pr_gbm_int in ("data", "balance") and gbm_int_rows is not None:   # (2026-12-11) fair baselines
            xi_, yi_ = gbm_int_rows
            swi_ = np.where(yi_, 1.0, w)
            if args.pr_gbm_int == "balance":            # the do-pairs weigh as much as all observational rows
                swi_ = swi_ * (sw_.sum() / max(swi_.sum(), 1e-9))
            Xg_, ytr, sw_ = np.concatenate([Xg_, xi_]), np.r_[ytr, yi_], np.r_[sw_, swi_]
            gbm_int_info.update(int_rows=int(len(yi_)), int_pos=int(yi_.sum()), int_weight=float(swi_.sum() / sw_.sum()))
        keep_cols = np.nonzero(Xg_[ytr].sum(0) >= 5)[0]
        if drop_ix:                                     # (2026-12-15) --pr_drop_atoms: the baseline sees the same
            keep_cols = np.setdiff1d(keep_cols, drop_ix)    # language as the rules
        if args.pr_gbm_int == "ban":                    # our no-effect verdict applied to the GBM's features
            gbm_int_info["banned"] = int(int_ban[keep_cols].sum())
            keep_cols = keep_cols[~int_ban[keep_cols]]
        if args.pr_gbm_int != "none":
            print(f"[Prim] GBM baseline --pr_gbm_int {args.pr_gbm_int}: {gbm_int_info['int_rows']} do-pair rows "
                  f"({gbm_int_info['int_pos']} positive, {gbm_int_info['int_weight']:.3f} of the weight), "
                  f"{gbm_int_info['banned']} banned atoms removed"
                  + ("" if args.pr_int and (gbm_int_rows is not None or args.pr_gbm_int == "ban") else
                     " (the interventions did not run: the plain GBM)"), flush=True)
        if args.pr_baseline_model == "former":          # (2026-12-11) a Transformer in the GBM's place
            from src.exp_roadpp.baselines.prim_former import PrimFormer
            m = PrimFormer([names[c] for c in keep_cols], epochs=args.pr_former_epochs, threads=args.pr_workers)
            t_f = time.time()
            m.fit(Xg_[:, keep_cols].astype(np.uint8), ytr, sample_weight=sw_)
            print(f"[Prim] baseline former: {len(keep_cols)} atoms -> {len(m.wins)} window tokens x {len(m.bases)} "
                  f"bases; {time.time() - t_f:.0f} s", flush=True)
        else:
            m = HistGradientBoostingClassifier(max_iter=200, random_state=0)
            m.fit(Xg_[:, keep_cols].astype(np.uint8), ytr, sample_weight=sw_)
        gbm, gbm_cols = m, keep_cols
        if args.pr_gbm_export == "True" and args.pr_baseline_model == "hgb":    # (2026-12-23, real to sim)
            import pickle
            md_ = Path(args.output_dir) / "models"
            md_.mkdir(parents=True, exist_ok=True)
            pk_ = md_ / f"gbm_{args.pr_tag or args.pr_head.replace(':', '_')}_{time.strftime('%Y%m%d-%H%M%S')}.pkl"
            with open(pk_, "wb") as fh:
                pickle.dump(m, fh)
            gbm_export = {"pkl": str(pk_), "features": [names[c] for c in keep_cols]}
            print(f"[Prim] GBM exported (--pr_gbm_export): {pk_}, {len(keep_cols)} feature atoms", flush=True)
        gbm_top = gbm_atoms(m, keep_cols, names, Xg_, ytr, sw_)
        if gbm_top:
            print("[Prim] GBM atoms by split gain: " + "; ".join(
                f"{a['atom']} {a['gain']:.3f} (on {a['prec_on']:.2f} / off {a['prec_off']:.2f})" for a in gbm_top[:15]),
                flush=True)
        te = data["test"]
        yte = np.array([k is not None for k in te["keys"]])
        ap_gbm = float(average_precision_score(yte, m.predict_proba(te["X"][:, keep_cols].astype(np.uint8))[:, 1],
                                               sample_weight=np.where(yte, 1.0, w)))
    # self-check: the injected rules in the primitives
    canon = []
    for nm, variants in CANONICAL.items():
        cidx = [i for i, c in enumerate(tcause) if c == CAUSE_OF[nm]]
        for v in variants:
            # a family exists only if the data show its variants: else the plain label (Xing* -> Xing)
            v = tuple(a if a in pos_of else a.replace("*", "") for a in v)
            if not all(a in pos_of for a in v):
                canon.append({"rule": nm, "form": " & ".join(v), "missing": [a for a in v if a not in pos_of]})
                continue
            r = tuple(pos_of[a] for a in v)
            Rc = pad([r], L, K)
            res = {"rule": nm, "form": " & ".join(v)}
            for s in ("train", "val", "test"):
                pc_, nc_, cv_ = bits[s].stats(Rc)
                res[s] = {"precision": float(pc_[0] / max(pc_[0] + w * nc_[0], 1e-9)), "onsets": int(cv_[0].sum())}
            res["cause_onsets_covered"] = (int(tb.stats(Rc)[2][0][cidx].sum()), len(cidx))
            res["kept"] = any(set(rules[i]) == set(r) for i in kept)
            canon.append(res)
        if cidx and len(kept):
            best = int(np.argmax(xcov[:, cidx].sum(1)))
            canon.append({"rule": nm, "best kept rule": text(rules[kept[best]]),
                          "its cause onsets": (int(xcov[best, cidx].sum()), len(cidx)),
                          "all kept rules": (int(covered[cidx].sum()), len(cidx))})
    # ---- hypothesis rules (--pr_hyp; diagnosis only, like the canonical self-check)
    hyp_rep = []
    if args.pr_hyp:
        for h in expand_hyps(json.loads(Path(args.pr_hyp).read_text())["hypotheses"], names):
            terms_ = hyp_terms(h)
            miss_ = [a for t in terms_ for a in t if a.lstrip("!") not in pos_of]
            if miss_:
                hyp_rep.append({"name": h["name"], "rule": hyp_text(terms_), "missing": miss_})
                continue
            res = {"name": h["name"], "rule": hyp_text(terms_), "terms": terms_}
            for s_ in ("train", "val", "test"):
                X_ = data[s_]["X"]
                m = hyp_mask(X_, terms_, pos_of)
                yk = np.array([k is not None for k in data[s_]["keys"]])
                pc_, nc_ = int((m & yk).sum()), int((m & ~yk).sum())
                ons = {data[s_]["keys"][i] for i in np.nonzero(m & yk)[0]}
                res[s_] = {"precision": pc_ / max(pc_ + w * nc_, 1e-9), "onsets": len(ons),
                           "of": len(bits[s_].onsets)}
                if s_ == "val" and len(inv_envs) > 1:
                    res["val_env"] = {}
                    for ei, e in enumerate(inv_envs):
                        me = data[s_]["env"] == ei
                        pe, ne = int((m & yk & me).sum()), int((m & ~yk & me).sum())
                        oe = {data[s_]["keys"][i] for i in np.nonzero(m & yk & me)[0]}
                        res["val_env"][e] = (pe / max(pe + w * ne, 1e-9), len(oe), pe + w * ne)
                if s_ == "test":
                    bc_ = Counter(cause(k) for k in ons)
                    res["by_cause"] = {c: (bc_.get(c, 0), n) for c, (n, _k) in by_cause.items()}
            hyp_rep.append(res)
    # ---- predicate invention (p3): merge atom families -> clusters -> core & invented predicate; events on test
    t_inv = time.time()
    inv_rep = {}
    if args.pr_invent == "True":       # also with no kept rule: the residual step starts from every onset
        yv, oix = {}, {}
        for s in ("train", "val", "test"):
            ix = {k: j for j, k in enumerate(bits[s].onsets)}
            oix[s] = np.array([ix[k] if k is not None else -1 for k in data[s]["keys"]], dtype=np.int64)
            yv[s] = oix[s] >= 0
        Bd = {s: np.zeros((len(data[s]["X"]), 0), bool) for s in data}
        bname = []

        def lit_col(s, lit, X=None, B=None):
            X = data[s]["X"] if X is None else X
            B = Bd[s] if B is None else B
            src, j = lit
            if src == "x":
                return X[:, j]
            if src == "m":
                return X[:, list(j)].any(1)
            return B[:, j]

        def lit_name(lit):
            src, j = lit
            return names[j] if src == "x" else merged_name([names[a] for a in j]) if src == "m" else bname[j]

        def fires(r, s, X=None, B=None):
            cm = lit_col(s, r["core"], X, B)
            if not r["ev"]:
                return cm
            E = np.stack([lit_col(s, l, X, B) for l in r["ev"]], 1)
            sc = E.sum(1) if r["form"] == "A" else E.astype(float) @ np.asarray(r["w"])
            return cm & (sc >= r["theta"])

        def stats(m, s):
            pc, nc = int((m & yv[s]).sum()), int((m & ~yv[s]).sum())
            on = np.zeros(len(bits[s].onsets), bool)
            on[np.unique(oix[s][m & yv[s]])] = True
            return pc / max(pc + w * nc, 1e-9), on

        def conj(lits):
            lits = list(lits)
            return {"form": "A", "core": lits[0], "ev": lits[1:], "theta": len(lits) - 1}

        def reliable(r, min_prec=None):
            min_prec = args.pr_min_prec if min_prec is None else min_prec
            lits_ = [r["core"]] + list(r["ev"])
            if vev is not None and all(l[0] != "b" for l in lits_):      # event precision on every val frame
                min_prec = max(min_prec, args.pr_min_prec)  # (frame targets are a pre-filter only: the bar on events)
                tp_ = fp_ = det_ = 0
                for Xv, ons_, act_ in vev["frames"]:
                    c_ = event_counts(fires(r, "val", Xv, np.zeros((len(Xv), 0), bool)), ons_, act_,
                                      args.pr_episode_gap, args.pr_event_lead)
                    tp_ += c_[0]; fp_ += c_[1]; det_ += c_[2]
                p = tp_ / max(tp_ + fp_, 1)
                lb = float(wilson(tp_, tp_ + fp_)) if tp_ + fp_ else 0.0
                return p >= min_prec and det_ >= args.pr_min_val_onsets and lb >= min(args.pr_min_lb, min_prec - 0.2), p
            p, on = stats(fires(r, "val"), "val")
            k = int(on.sum())
            if args.pr_keep_test == "binom":
                sig = bool(k) and float(enrich_p(k, max(p, 1e-9), P0)) < args.pr_alpha1
            else:
                sig = bool(k) and float(wilson(k, k / max(p, 1e-9))) >= min(args.pr_min_lb, min_prec - 0.2)
            return p >= min_prec and k >= args.pr_min_val_onsets and sig, p

        def rule_text(r):
            core = lit_name(r["core"])
            ev = [lit_name(l) for l in r["ev"]]
            if not ev:
                return core
            if r["form"] == "A":
                if r["theta"] >= len(ev):
                    return " & ".join([core] + ev)
                return f"{core} & at least {int(r['theta'])} of {{{', '.join(ev)}}}"
            return f"{core} & [" + " + ".join(f"{wt:+.2f} {n}" for wt, n in zip(r["w"], ev)) + f" >= {r['theta']:.2f}]"

        # the compression (2026-12-08, the user: choose its precision targets on val): --pr_target_select
        # "t:r,..." runs the steps 1-2b once per pair (m-of-n / weighted target t, residual target r) and keeps the
        # rule set R with the most val onsets detected at val FA/min <= --pr_select_budget (R's rules added by val
        # precision); one pair (default): --pr_target_prec / --pr_res_prec as before
        tsel = ([tuple(float(v) for v in x.split(":")) for x in args.pr_target_select.split(",") if x]
                if args.pr_target_select else [(args.pr_target_prec, args.pr_res_prec)])
        sel_log, sel_best = [], None

        def sel_score(Rset, budget):
            """(val onsets detected, rules used, val FA/min) of the best prefix of Rset (by val precision) at val
            FA/min <= budget, then (the lowest val FA/min of a prefix, its val onsets) for the fallback when no
            target meets the budget; the val frames with this compression's bound atoms."""
            if not Rset:
                return 0, 0, 0.0, float("inf"), 0, 0, [], (0.0, 0, 0, 0.0, 0.0, 0.0)
            order_ = sorted(range(len(Rset)), key=lambda i: -Rset[i].get("val_precision", 0.0))
            cum = []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, paths["val"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    u_ = np.zeros(len(Xf), bool)
                    per = []
                    for i in order_:
                        u_ = u_ | fires(Rset[i], "val", Xf, Bf)
                        per.append(event_counts(u_, o_, a_, args.pr_episode_gap, args.pr_event_lead))
                    cum.append(per)
            best_, low_ = (0, 0, 0.0), (float("inf"), 0, 0)
            rp_in, rp_all = None, None      # (recall x event precision, prefix, onsets, recall, precision, FA/min)
            for k in range(len(order_)):
                acc = [sum(c[k][j] for c in cum) for j in range(5)]
                fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                if fa <= budget and acc[2] > best_[0]:
                    best_ = (int(acc[2]), k + 1, float(fa))
                if (fa, -acc[2]) < (low_[0], -low_[1]):
                    low_ = (float(fa), int(acc[2]), k + 1)
                rec_ = acc[2] / max(acc[3], 1)
                prc_ = acc[0] / max(acc[0] + acc[1], 1)
                t_ = (rec_ * prc_, k + 1, int(acc[2]), rec_, prc_, float(fa))
                if rp_all is None or t_[0] > rp_all[0]:
                    rp_all = t_
                if fa <= budget and (rp_in is None or t_[0] > rp_in[0]):
                    rp_in = t_
            return best_ + low_ + (order_,) + (rp_in or rp_all or (0.0, 0, 0, 0.0, 0.0, 0.0),)

        for tp_sel, rp_sel in tsel:
            args.pr_target_prec, args.pr_res_prec = tp_sel, rp_sel
            Bd = {s: np.zeros((len(data[s]["X"]), 0), bool) for s in data}      # this compression's bound atoms
            bname = []
            # 1. merge the atom families: kept rules whose literals differ only in cuts / windows -> one rule over ORs
            stem_of = lambda a: atom_parts(names[a])[0]
            sig_groups = defaultdict(list)
            for i in kept:
                stems = [stem_of(a) for a in rules[i]]
                key = tuple(sorted(stems)) if len(set(stems)) == len(stems) else ("#single", int(i))
                sig_groups[key].append(int(i))

            def build(sets):
                return [("x", next(iter(v))) if len(v) == 1 else ("m", tuple(sorted(v))) for _st, v in sorted(sets.items())]
            base, seen = [], set()
            n_merged = 0
            for key, members in sig_groups.items():
                cand_lists = []
                if len(members) > 1:
                    sets = defaultdict(set)
                    for i in members:
                        for a in rules[i]:
                            sets[stem_of(a)].add(a)
                    p, _on = stats(fires(conj(build(sets)), "train"), "train")
                    while p < args.pr_target_prec:
                        best = None
                        for st, v in sets.items():
                            if len(v) < 2:
                                continue
                            for a in v:
                                t2 = {k: (vv - {a} if k == st else vv) for k, vv in sets.items()}
                                p2, on2 = stats(fires(conj(build(t2)), "train"), "train")
                                if best is None or (p2, int(on2.sum())) > (best[0], best[1]):
                                    best = (p2, int(on2.sum()), t2)
                        if best is None:
                            break
                        p, sets = best[0], best[2]
                    if p >= args.pr_target_prec:
                        cand_lists.append(build(sets))
                        n_merged += 1
                if not cand_lists:
                    cand_lists = [[("x", a) for a in sorted(rules[i])] for i in members]
                for lits in cand_lists:
                    kk = tuple(lits)
                    if kk not in seen:
                        seen.add(kk)
                        base.append(lits)
            base = [b for b in base if reliable(conj(b))[0]]
            cov_b = np.stack([stats(fires(conj(b), "train"), "train")[1] for b in base]) if base else \
                np.zeros((0, len(bits["train"].onsets)), bool)
            prec_b = np.array([stats(fires(conj(b), "train"), "train")[0] for b in base])
            print(f"[Prim] families: {len(kept)} kept -> {len(base)} rules ({n_merged} merged groups); "
                  f"{time.time() - t_inv:.0f} s")
            # 2. clusters and cores; the bound atoms of the cores on "any" agent
            clusters = cluster_rules(cov_b) if len(base) else []
            big = [c for c in clusters if cov_b[c].any(0).sum() >= 2 * args.pr_min_onsets]
            small = [c for c in clusters if cov_b[c].any(0).sum() < 2 * args.pr_min_onsets]
            bound_req = []
            for c in big:
                freq = Counter(l for j in c for l in base[j])
                for l in [l for l, _n in freq.most_common() if l[0] == "x" and CORE_RE.match(names[l[1]])][:args.pr_bound_cores]:
                    mt = CORE_RE.match(names[l[1]])
                    req = (mt.group(1), mt.group(2), mt.group(3))
                    if req not in bound_req:
                        bound_req.append(req)
            initargs = (labels_json, vocab, ego_labels, args.pr_head, args.pr_neg_keep, names, bound_req, extra, inv,
                        names_prim, truth, bk, ac)
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
                for s in ("train", "val", "test"):
                    ps_ = paths[s] + [q for e in envs[1:] for q in env_paths[e].get(s, [])]   # the rows' order
                    parts = [x for _vid, x in ex.map(process_bound, ps_, chunksize=4)]
                    Bd[s] = np.concatenate(parts) if parts else np.zeros((0, len(bound_req) * len(GEO)), bool)
                    assert len(Bd[s]) == len(data[s]["X"]), (s, len(Bd[s]), len(data[s]["X"]))
            bname = [f"{g}.bound[{st}{'@' + rg if rg else ''}]:{n}" for g, st, rg in bound_req for n in GEO]
            n_tr = len(bits["train"].onsets)
            cov_cache = {}

            def lit_cov(l):
                if l not in cov_cache:
                    cov_cache[l] = stats(lit_col("train", l), "train")[1]
                return cov_cache[l]

            def try_core(core, pool, residual, form):
                ev = [l for l in pool if l != core]
                if core[0] == "x":
                    mt = CORE_RE.match(names[core[1]])
                    if mt and (mt.group(1), mt.group(2), mt.group(3)) in bound_req:
                        b0 = bound_req.index((mt.group(1), mt.group(2), mt.group(3))) * len(GEO)
                        ev += [("b", b0 + j) for j in range(len(GEO))]
                cm = lit_col("train", core)
                E = np.stack([lit_col("train", l) for l in ev], 1) if ev else np.zeros((len(cm), 0), bool)
                pm = cm & yv["train"] & np.isin(oix["train"], np.nonzero(residual)[0])
                nm = cm & ~yv["train"]
                Ep, En, oid = E[pm], E[nm], oix["train"][pm]
                if form == "A":
                    res = invent_mofn(Ep.astype(np.int16), oid, En.astype(np.int16), w, args.pr_target_prec,
                                      args.pr_min_onsets, n_tr, args.pr_evidence)
                    if res is None:
                        return None, 0, 0.0
                    r = {"form": "A", "core": core, "ev": [ev[j] for j in res[0]], "theta": res[1]}
                else:
                    res = invent_linear(Ep, oid, En, w, args.pr_target_prec, args.pr_min_onsets, n_tr, args.pr_evidence)
                    if res is None:
                        return None, 0, 0.0
                    r = {"form": "B", "core": core, "ev": [ev[j] for j in res[0]], "w": [float(x) for x in res[1]],
                         "theta": res[2]}
                p_, on_ = stats(fires(r, "train"), "train")
                return (r, int((on_ & residual).sum()), p_) if p_ >= args.pr_target_prec else (None, 0, 0.0)

            invented = {"A": [], "B": []}
            for ci, c in enumerate(big):
                target = cov_b[c].any(0)
                freq = Counter(l for j in c for l in base[j])
                pool = [l for l, _n in freq.most_common(args.pr_pool)]
                for form in ("A", "B"):
                    residual = target.copy()
                    for _step in range(args.pr_rules_per_cluster):
                        if residual.sum() < args.pr_min_onsets:
                            break
                        best, best_on, best_p = None, 0, 0.0
                        for j in c:
                            on_j = int((cov_b[j] & residual).sum())
                            if prec_b[j] >= args.pr_target_prec and (on_j, prec_b[j]) > (best_on, best_p):
                                best, best_on, best_p = {**conj(base[j]), "carried": True}, on_j, float(prec_b[j])
                        by_cov = sorted(pool, key=lambda l: -(lit_cov(l) & residual).sum())
                        cores = list(dict.fromkeys([l for l, _n in freq.most_common(args.pr_cores)] + by_cov[:3]))
                        for core in cores:
                            r, on_r, p_r = try_core(core, pool, residual, form)
                            # an invented rule replaces the best so far if it covers more onsets, or as many at a
                            # precision as high (2026-12-09: on a tie it used to win against any carried rule - the
                            # confounding benchmark lost its precise true rule to a less precise m-of-n with the
                            # distractor as one of its options)
                            if r is not None and (on_r > best_on or (on_r == best_on and p_r >= best_p)):
                                # (--pr_comp_prec_drop, 2026-12-09) a few more onsets do not buy a clearly lower
                                # precision: a precise carried rule stays unless the invented one covers
                                # --pr_comp_cov_gain more of the residual onsets (the confounding benchmark with a
                                # noisy cause: "near & >= 1 of {must yield, >= 28 m away}" replaced the precise
                                # must-yield rule to cover the onsets the noise hides)
                                if (args.pr_comp_prec_drop > 0 and best is not None and best.get("carried")
                                        and p_r < best_p - args.pr_comp_prec_drop
                                        and on_r < best_on * (1.0 + args.pr_comp_cov_gain)):
                                    continue
                                # (--pr_comp_marginal, 2026-12-09) the invented rule replaces a carried one only if
                                # what it adds is itself precise: its train rows beyond the carried rule's reach
                                # --pr_min_prec (a fixed coverage gain was no criterion: the onsets a noisy cause
                                # hides are ~10%, and the generic option that "recovers" them adds mostly false rows)
                                if args.pr_comp_marginal == "True" and best is not None and best.get("carried"):
                                    inc_ = fires(r, "train") & ~fires(best, "train")
                                    if inc_.any() and stats(inc_, "train")[0] < args.pr_min_prec:
                                        continue
                                best, best_on, best_p = r, on_r, float(p_r)
                        if best is None or best_on < args.pr_min_onsets:
                            break
                        best["cluster"] = ci
                        residual &= ~stats(fires(best, "train"), "train")[1]
                        invented[form].append(best)
            for c in small:
                j = max(c, key=lambda j: prec_b[j])
                for form in ("A", "B"):
                    invented[form].append({**conj(base[j]), "carried": True, "cluster": -1})
            # (2026-12-18, --pr_cov_diag) every mined rule (before the val keep), with its val precision
            mined_all_ = [(conj([("x", a) for a in sorted(r_)]), float(vprec[i_])) for i_, r_ in enumerate(rules)]
            sets = {"p1": [{**conj([("x", a) for a in sorted(rules[i])]), "val_precision": float(vprec[i])} for i in kept],
                    "M": [conj(b) for b in base]}
            for form in ("A", "B"):
                rs = []
                for r in invented[form]:
                    ok_, pv = reliable(r)
                    if ok_:
                        r["val_precision"] = pv
                        rs.append(r)
                sets[form] = rs
                inv_rep[form] = {"dropped": len(invented[form]) - len(rs)}
            # 2b. residual invention (p5): the train onsets A misses; atoms enriched before them (weak cues) -> a core
            # (not a concept-model atom) & at least m of <= pr_res_evidence enriched atoms, or a weighted sum
            res_rules, res_log = [], []
            if args.pr_residual == "True":
                t_res = time.time()
                Xtr = data["train"]["X"]
                covA = np.zeros(n_tr, bool)
                for r in sets["A"]:
                    covA |= stats(fires(r, "train"), "train")[1]
                residual = ~covA
                negm = ~yv["train"]
                nshare = Xtr[negm].mean(0)
                rng_res = np.random.default_rng(0)
                for _round in range(args.pr_res_rounds):
                    if residual.sum() < args.pr_min_onsets:
                        break
                    pm_all = yv["train"] & np.isin(oix["train"], np.nonzero(residual)[0])
                    pshare = Xtr[pm_all].mean(0)
                    score = np.where((pshare >= 0.15) & (pshare > nshare) & ~int_ban[:len(pshare)],
                                     pshare * np.log((pshare + 1e-3) / (nshare + 1e-3)), -np.inf)
                    # the pool: by enrichment, no near copy (Jaccard >= 0.8 of the flagged rows: positives of the residual
                    # onsets + a sample of negatives) of a picked atom ("a vehicle is there" has many names)
                    samp = np.r_[np.nonzero(pm_all)[0], rng_res.choice(np.nonzero(negm)[0],
                                                                        min(20000, int(negm.sum())), replace=False)]
                    Xs_ = Xtr[samp]
                    pool, per_stem, picked_cols = [], Counter(), []
                    for j in np.argsort(-score):
                        if not np.isfinite(score[j]) or len(pool) >= args.pr_res_pool:
                            break
                        st = atom_parts(names[j])[0]
                        if per_stem[st] >= 2:
                            continue
                        cj = Xs_[:, j]
                        if picked_cols:
                            P_ = np.stack(picked_cols, 1)
                            inter = (P_ & cj[:, None]).sum(0)
                            union = (P_ | cj[:, None]).sum(0)
                            if (inter >= 0.8 * np.maximum(union, 1)).any():
                                continue
                        per_stem[st] += 1
                        picked_cols.append(cj)
                        pool.append(("x", int(j)))
                    cores = [l for l in sorted(pool, key=lambda l: -(lit_cov(l) & residual).sum())
                             if not names[l[1]].lstrip("!").startswith("cn:")][:args.pr_res_cores]
                    best, best_on = None, 0
                    for core in cores:
                        ev = [l for l in pool if l != core]
                        cm = lit_col("train", core)
                        E = np.stack([lit_col("train", l) for l in ev], 1)
                        pm = cm & pm_all
                        nm = cm & negm
                        Ep, En, oid = E[pm], E[nm], oix["train"][pm]
                        for form in ("A", "B"):
                            if form == "A":
                                res = invent_mofn(Ep.astype(np.int16), oid, En.astype(np.int16), w, args.pr_res_prec,
                                                  args.pr_min_onsets, n_tr, args.pr_res_evidence, explore=True)
                                r = None if res is None else {"form": "A", "core": core, "ev": [ev[j] for j in res[0]],
                                                              "theta": res[1]}
                            else:
                                res = invent_linear(Ep, oid, En, w, args.pr_res_prec, args.pr_min_onsets, n_tr,
                                                    args.pr_res_evidence)
                                r = None if res is None else {"form": "B", "core": core, "ev": [ev[j] for j in res[0]],
                                                              "w": [float(x) for x in res[1]], "theta": res[2]}
                            if r is None:
                                continue
                            p_, on_ = stats(fires(r, "train"), "train")
                            k_ = int((on_ & residual).sum())
                            if p_ >= args.pr_res_prec and k_ > best_on:
                                ok_, pv = reliable(r, args.pr_res_prec)
                                if ok_:
                                    best, best_on = {**r, "val_precision": pv, "residual": True}, k_
                    if best is None or best_on < args.pr_min_onsets:
                        break
                    residual &= ~stats(fires(best, "train"), "train")[1]
                    res_rules.append(best)
                    res_log.append((best_on, int(residual.sum())))
                print(f"[Prim] residual: {len(res_rules)} rules over {int((~covA).sum())} train onsets A misses "
                      f"({int(residual.sum())} left); {time.time() - t_res:.0f} s")
            sets["R"] = sets["A"] + res_rules
            inv_rep["R"] = {"dropped": 0, "residual": len(res_rules), "res_log": res_log}
            covR = np.zeros(n_tr, bool)          # the train onsets R misses (agent_concepts: relevance on the residual)
            for r in sets["R"]:
                covR |= stats(fires(r, "train"), "train")[1]
            inv_rep["missed_train"] = [list(bits["train"].onsets[i]) for i in np.nonzero(~covR)[0]]
            if len(tsel) > 1:
                sc_ = sel_score(sets["R"], args.pr_select_budget)
                rp_ = sc_[7]
                sel_log.append({"target": tp_sel, "res_target": rp_sel, "val_det": sc_[0], "rules_used": sc_[1],
                                "val_fa": sc_[2], "R": len(sets["R"]), "A": len(sets["A"]),
                                "min_val_fa": sc_[3], "det_at_min_fa": sc_[4],
                                "rp": rp_[0], "rp_rules": rp_[1], "rp_recall": rp_[3], "rp_precision": rp_[4],
                                "rp_fa": rp_[5]})
                print(f"[Prim] compression targets {tp_sel} / {rp_sel}: R {len(sets['R'])} rules (A {len(sets['A'])}); "
                      f"val onsets at FA/min <= {args.pr_select_budget}: {sc_[0]} ({sc_[1]} rules, {sc_[2]:.2f})",
                      flush=True)
                # the most val onsets at the budget; if no target meets it (2026-12-09: the first target used to win
                # silently on a tie at 0), the lowest val FA/min of a prefix, then its onsets
                key_ = (1, sc_[0], 0.0) if sc_[0] > 0 else (0, -sc_[3], sc_[4])
                # the prefix this score was measured on (2026-12-09: R used to keep every rule, so a rule the
                # selection had left out, e.g. near-only after the cause, came back into the final model)
                n_use_ = sc_[1] if sc_[0] > 0 else sc_[5]
                if args.pr_select_metric == "rp":   # (2026-12-09, the user) val recall x event precision: a few
                    key_ = (1, rp_[0], -rp_[5])     # more onsets bought with many false alarms do not win
                    n_use_ = rp_[1]
                print(f"[Prim]   recall x precision (val): {rp_[0]:.3f} = {rp_[3]:.3f} x {rp_[4]:.3f} with {rp_[1]} "
                      f"rules, FA/min {rp_[5]:.2f}", flush=True)
                if sel_best is None or key_ > sel_best[2]:
                    sel_best = (sc_[0], dict(n_use=n_use_, order=list(sc_[6]),
                        base=base, n_merged=n_merged, clusters=clusters, big=big, small=small, bound_req=bound_req,
                        initargs=initargs, Bd=Bd, bname=bname, n_tr=n_tr, invented=invented, sets=sets,
                        res_rules=res_rules, res_log=res_log, covR=covR, cov_b=cov_b, prec_b=prec_b,
                        inv={k: inv_rep.get(k) for k in ("A", "B", "R", "missed_train")}, tp=tp_sel, rp=rp_sel), key_)
        if sel_best is not None:            # restore the chosen compression
            S_ = sel_best[1]
            base, n_merged, clusters, big, small = S_["base"], S_["n_merged"], S_["clusters"], S_["big"], S_["small"]
            bound_req, initargs, Bd, bname, n_tr = S_["bound_req"], S_["initargs"], S_["Bd"], S_["bname"], S_["n_tr"]
            invented, sets, res_rules, res_log, covR = S_["invented"], S_["sets"], S_["res_rules"], S_["res_log"], S_["covR"]
            cov_b, prec_b = S_["cov_b"], S_["prec_b"]
            inv_rep.update(S_["inv"])
            args.pr_target_prec, args.pr_res_prec = S_["tp"], S_["rp"]
            met_ = sel_best[2][0] == 1
            n_R0 = len(sets["R"])
            if 0 < S_["n_use"] < n_R0:      # cut R to the scored prefix (by val precision)
                keep_ = sorted(S_["order"][:S_["n_use"]])
                sets["R"] = [sets["R"][i] for i in keep_]
                covR = np.zeros(n_tr, bool)
                for r in sets["R"]:
                    covR |= stats(fires(r, "train"), "train")[1]
                inv_rep["missed_train"] = [list(bits["train"].onsets[i]) for i in np.nonzero(~covR)[0]]
                print(f"[Prim] compression: R cut to its scored prefix: {n_R0} -> {len(sets['R'])} rules", flush=True)
            inv_rep["compression_select"] = {"budget": args.pr_select_budget, "tried": sel_log,
                                             "chosen": [S_["tp"], S_["rp"]], "budget_met": met_,
                                             "R_before_cut": n_R0, "R_after_cut": len(sets["R"])}
            print(f"[Prim] compression: chosen targets {S_['tp']} / {S_['rp']} (val onsets {sel_best[0]})"
                  + ("" if met_ else f"; NO target meets val FA/min <= {args.pr_select_budget}: chosen by the lowest "
                     f"val FA/min ({-sel_best[2][1]:.2f})"), flush=True)
        # 2c'. precision-first R (--pr_r_mode precise, 2026-12-09, the user: precision comes first - rules that hold on
        # several videos at a high precision, their union's recall as the ceiling, then a greedy cover by them (each
        # increment precise too) and a merge of rules that differ only in cuts / windows when the merge stays precise;
        # a cap on the number of rules, but no precision traded for fewer rules)
        def _precise_r():               # (a function of its own: its names do not touch main's)
            t_hp = time.time()
            # (2026-12-17) new onsets a rule must add to R (--pr_hp_min_new; default: --pr_min_val_onsets)
            hp_min_new = args.pr_hp_min_new if args.pr_hp_min_new > 0 else args.pr_min_val_onsets
            hp = args.pr_hp_prec
            L_ = args.pr_event_lead
            cand_ = [r for r in sets["p1"] if all(l[0] == "x" for l in [r["core"]] + list(r["ev"]))]   # (their
            # stored val precision is per frame: the event precision is measured below)
            # (2026-12-17, --pr_r_pool) the selection's evidence: val, or train + val pooled (the val winner's curse:
            # R's val precision .97 -> test .63; one rule's few val onsets decide too much). The candidates stay the
            # val-kept rules; every "val" count below is then over train + val.
            sel_paths = paths["val"] + (paths["train"] if args.pr_r_pool == "True" else [])
            vfr = []
            fire_all = cand_firer(cand_)      # (2026-12-17) all candidates at once (= fires per rule)
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, sel_paths):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    a_ = np.asarray(a_, bool)
                    F_ = fire_all(Xf)
                    vfr.append((F_ & ~a_[:, None], list(o_), a_))
            n_on_v = sum(len(o_) for _F, o_, _a in vfr)

            def ev_of(get_f):            # val event counts of an alarm mask per video
                acc = [0, 0, 0, 0, 0]
                for k_, (F_, o_, a_) in enumerate(vfr):
                    acc = [x + y for x, y in zip(acc, event_counts(get_f(k_), o_, a_, args.pr_episode_gap, L_))]
                return acc
            det_c, vids_c, evc = [], np.zeros(len(cand_), np.int64), np.zeros((len(cand_), 5), np.int64)
            # (2026-12-17, faster runs) only the units a candidate fires in: no alarm -> (0, 0, 0, onsets, at-risk)
            zero_ev = np.zeros(5, np.int64)
            units_c = [[] for _ in cand_]
            for k_, (F_, o_, a_) in enumerate(vfr):
                zero_ev[3] += len(o_)
                zero_ev[4] += int((~a_).sum())
                for ci in np.nonzero(F_.any(0))[0]:
                    units_c[ci].append(k_)
            for ci in range(len(cand_)):
                ds_ = set()
                acc_ = zero_ev.copy()
                for k_ in units_c[ci]:
                    F_, o_, a_ = vfr[k_]
                    f_ = F_[:, ci]
                    hit_ = [j for j, o in enumerate(o_) if f_[max(0, o - L_):max(0, o - MIN_LEAD)].any()]
                    ds_.update((k_, j) for j in hit_)
                    vids_c[ci] += bool(hit_)
                    acc_[:3] += np.asarray(event_counts(f_, o_, a_, args.pr_episode_gap, L_)[:3], np.int64)
                det_c.append(ds_)
                evc[ci] = acc_
            eprec_c = evc[:, 0] / np.maximum(evc[:, 0] + evc[:, 1], 1)
            _sel_log = {}               # (2026-12-16) per hp: the greedy's choice, its failed tries and why it stopped
            def _build(hp):              # (2026-12-10) one hp: greedy cover + merge
                elig = [ci for ci in range(len(cand_)) if eprec_c[ci] >= hp and vids_c[ci] >= args.pr_hp_videos]
                if elig:
                    ceil_acc = ev_of(lambda k_: vfr[k_][0][:, elig].any(1))
                else:
                    ceil_acc = [0, 0, 0, max(n_on_v, 1), 1]
                sel_, covered = [], set()
                cur = [np.zeros(len(F_), bool) for F_, _o, _a in vfr]
                cur_acc = [0, 0, 0, n_on_v, 1]
                tried_ = set()
                fails_, stop_ = {}, f"rule cap ({args.pr_hp_max})"
                while len(sel_) < args.pr_hp_max:
                    gains = sorted(((len(det_c[ci] - covered), eprec_c[ci], ci) for ci in elig if ci not in tried_),
                                   reverse=True)
                    gains = [g for g in gains if g[0] >= hp_min_new]
                    if not gains:
                        stop_ = f"no eligible rule adds >= {hp_min_new} new val onsets"
                        break
                    took = False
                    for g_, _p, ci in gains[:20]:
                        tried_.add(ci)
                        acc = ev_of(lambda k_: cur[k_] | vfr[k_][0][:, ci])
                        if acc[0] / max(acc[0] + acc[1], 1) >= hp:      # the union stays precise
                            sel_.append(ci)
                            covered |= det_c[ci]
                            cur = [cur[k_] | vfr[k_][0][:, ci] for k_ in range(len(vfr))]
                            cur_acc = acc
                            took = True
                            break
                        fails_[ci] = round(acc[0] / max(acc[0] + acc[1], 1), 3)
                    if not took:
                        stop_ = (f"the top {min(20, len(gains))} by new val onsets all drop the union below hp "
                                 f"({len(gains) - min(20, len(gains))} eligible rules with new onsets not tried)")
                        break
                _sel_log[hp] = {"sel": list(sel_), "fails": dict(fails_), "stop": stop_}
                # merge: rules that differ only in cuts / windows -> one rule over OR literals, if it stays precise
                R_hp = [dict(cand_[ci], val_precision=float(eprec_c[ci])) for ci in sel_]
                merged_n = 0
                grp_ = defaultdict(list)
                for k_, ci in enumerate(sel_):
                    at_ = [cand_[ci]["core"][1]] + [l[1] for l in cand_[ci]["ev"]]
                    st_ = [atom_parts(names[a])[0] for a in at_]
                    key_ = tuple(sorted(st_)) if len(set(st_)) == len(st_) else ("#", k_)
                    grp_[key_].append((k_, at_))
                out_R, done_ = [], set()
                for key_, mem_ in grp_.items():
                    if len(mem_) < 2 or key_[0] == "#":
                        continue
                    ss_ = defaultdict(set)
                    for _k, at_ in mem_:
                        for a in at_:
                            ss_[atom_parts(names[a])[0]].add(a)
                    lits_ = [("x", next(iter(v))) if len(v) == 1 else ("m", tuple(sorted(v))) for _st, v in sorted(ss_.items())]
                    mr_ = conj(lits_)
                    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                        accm = [0, 0, 0, 0, 0]
                        for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, sel_paths):
                            Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                            accm = [x + y for x, y in zip(accm, event_counts(fires(mr_, "val", Xf, Bf) & ~np.asarray(a_, bool),
                                                                              o_, a_, args.pr_episode_gap, L_))]
                    pm_ = accm[0] / max(accm[0] + accm[1], 1)
                    if pm_ >= hp:
                        out_R.append(dict(mr_, val_precision=float(pm_), merged=len(mem_)))
                        done_.update(k for k, _a in mem_)
                        merged_n += len(mem_) - 1
                out_R += [r for k_, r in enumerate(R_hp) if k_ not in done_]
                ev_ = lambda a: (a[2] / max(a[3], 1), a[0] / max(a[0] + a[1], 1), a[1] / max(a[4] / FPS / 60, 1e-9))
                hp_rep = {"prec": hp, "pool": args.pr_r_pool == "True", "videos": args.pr_hp_videos, "max": args.pr_hp_max, "candidates": len(cand_),
                          "eligible": len(elig), "ceiling": ev_(ceil_acc), "selected": len(sel_), "merged": merged_n,
                          "R": len(out_R), "R_val": ev_(cur_acc),
                          "rules": [{"rule": rule_text(cand_[ci]), "val_precision": float(eprec_c[ci]),
                                     "val_onsets": len(det_c[ci]), "videos": int(vids_c[ci])} for ci in sel_]}
                print(f"[Prim] precision-first R{' (train + val pooled)' if args.pr_r_pool == 'True' else ''} "
                      f"(>= {hp}, >= {args.pr_hp_videos} videos): {len(elig)} of {len(cand_)} "
                      f"rules eligible, their union recall {hp_rep['ceiling'][0]:.3f} / precision {hp_rep['ceiling'][1]:.3f}; "
                      f"{len(sel_)} chosen ({merged_n} merged away) -> R {len(out_R)}: val recall {hp_rep['R_val'][0]:.3f}, "
                      f"precision {hp_rep['R_val'][1]:.3f}; {time.time() - t_hp:.0f} s", flush=True)
                return out_R, hp_rep

            def _sel_diag(hp, log_):     # (2026-12-16, the user) why R misses onsets: DIAGNOSIS ONLY (R unchanged;
                # test numbers are reported, never used). Per kept rule (all-atom literals, as R's candidates) that
                # detects a val onset R misses: its val event precision / videos / onsets, the reason it is not in R
                # (event precision < hp, videos < min, too few new onsets, the union's precision would drop below hp,
                # or the greedy stopped before trying it), and its test events alone.
                t_d = time.time()
                sel_ = log_["sel"]
                fails_ = log_["fails"]
                covered = set().union(*[det_c[ci] for ci in sel_]) if sel_ else set()
                all_on = {(k_, j) for k_, (_F, o_, _a) in enumerate(vfr) for j in range(len(o_))}
                missed = all_on - covered
                risk_v = max(int(evc[0, 4]) / FPS / 60, 1e-9) if len(evc) else 1e-9

                def reason(ci):
                    if ci in sel_:
                        return "in R"
                    if eprec_c[ci] < hp:
                        return "event precision < hp"
                    if vids_c[ci] < args.pr_hp_videos:
                        return f"videos < {args.pr_hp_videos}"
                    if len(det_c[ci] - covered) < hp_min_new:
                        return f"new val onsets < {hp_min_new}"
                    if ci in fails_:
                        return "union precision would drop below hp"
                    return "not tried (greedy stopped)"

                def pbin(p):
                    return ">= hp" if p >= hp else ">= 0.75" if p >= 0.75 else ">= 0.5" if p >= 0.5 else "< 0.5"
                hit = [ci for ci in range(len(cand_)) if det_c[ci] & missed]
                best_of = {}                # missed val onset -> its candidate of the highest val event precision
                for ci in hit:
                    for oj in det_c[ci] & missed:
                        if oj not in best_of or eprec_c[ci] > eprec_c[best_of[oj]]:
                            best_of[oj] = ci
                val_by = Counter()
                for oj in missed:
                    ci = best_of.get(oj)
                    val_by["no kept rule" if ci is None else f"{reason(ci)} | val event precision {pbin(eprec_c[ci])}"] += 1
                top = sorted(hit, key=lambda ci: (-len(det_c[ci] & missed) * eprec_c[ci], -eprec_c[ci]))
                top = top[:args.pr_sel_diag_top]
                use = sorted(set(sel_) | set(top))
                pos_ = {ci: i for i, ci in enumerate(use)}
                t_det = {ci: set() for ci in use}
                t_acc = {ci: [0, 0, 0, 0, 0] for ci in use}
                t_all = set()
                with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                    for vid, Xf, Bf, o_, a_ in fmap(ex_, process_full, paths["test"]):
                        t_all.update((str(vid), j) for j in range(len(o_)))
                        if not use:
                            continue
                        Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                        a_ = np.asarray(a_, bool)
                        F_ = np.stack([fires(cand_[ci], "test", Xf, Bf) for ci in use], 1) & ~a_[:, None]
                        for ci in use:
                            f_ = F_[:, pos_[ci]]
                            t_det[ci].update((str(vid), j) for j, o in enumerate(o_)
                                             if f_[max(0, o - L_):max(0, o - MIN_LEAD)].any())
                            t_acc[ci] = [x + y for x, y in zip(t_acc[ci], event_counts(f_, o_, a_, args.pr_episode_gap, L_))]
                t_cov = set().union(*[t_det[ci] for ci in sel_]) if sel_ else set()
                t_missed = t_all - t_cov
                risk_t = max((t_acc[use[0]][4] if use else 0) / FPS / 60, 1e-9)
                t_best = {}
                for ci in top:
                    for oj in t_det[ci] & t_missed:
                        if oj not in t_best or eprec_c[ci] > eprec_c[t_best[oj]]:
                            t_best[oj] = ci
                test_by = Counter()
                for oj in t_missed:
                    ci = t_best.get(oj)
                    test_by["no listed rule" if ci is None else f"{reason(ci)} | val event precision {pbin(eprec_c[ci])}"] += 1
                rows_ = [{"rule": rule_text(cand_[ci]), "reason": reason(ci),
                          "val_event_precision": round(float(eprec_c[ci]), 3), "val_videos": int(vids_c[ci]),
                          "val_onsets": len(det_c[ci]), "val_new": len(det_c[ci] & missed),
                          "val_fa_min": round(float(evc[ci, 1]) / risk_v, 3),
                          "union_precision_if_added": fails_.get(ci),
                          "test_event_precision": round(t_acc[ci][0] / max(t_acc[ci][0] + t_acc[ci][1], 1), 3),
                          "test_onsets": len(t_det[ci]), "test_new": len(t_det[ci] & t_missed),
                          "test_fa_min": round(t_acc[ci][1] / risk_t, 3)} for ci in top]
                rep_ = {"hp": hp, "R_rules": len(sel_), "R_source": "precise" if sel_ else "compression (precise R empty)",
                        "stop": log_["stop"], "candidates": len(cand_), "val_onsets": len(all_on),
                        "val_covered": len(covered), "val_missed": len(missed), "val_missed_by": dict(val_by.most_common()),
                        "candidates_hitting_missed": len(hit), "test_onsets": len(t_all), "test_covered_by_R": len(t_cov),
                        "test_missed_by": dict(test_by.most_common()), "rules": rows_, "time_s": round(time.time() - t_d)}
                print(f"[Prim] R selection diagnosis (hp {hp}, R {len(sel_)} rules, stop: {log_['stop']}): val onsets "
                      f"{len(all_on)}, R covers {len(covered)}; missed {len(missed)} by their best kept rule: "
                      + "; ".join(f"{k}: {v}" for k, v in val_by.most_common()) + f". Test: {len(t_all)} onsets, R "
                      f"covers {len(t_cov)}; missed by the listed rules: "
                      + "; ".join(f"{k}: {v}" for k, v in test_by.most_common()) + f"; {rep_['time_s']} s", flush=True)
                for r_ in rows_[:10]:
                    print(f"[Prim]   {r_['reason']:38s} val P {r_['val_event_precision']:.2f} new {r_['val_new']:2d}/"
                          f"{r_['val_onsets']:2d} vids {r_['val_videos']:2d} FA {r_['val_fa_min']:.2f} | test P "
                          f"{r_['test_event_precision']:.2f} new {r_['test_new']:2d}/{r_['test_onsets']:2d} FA "
                          f"{r_['test_fa_min']:.2f} | {r_['rule']}", flush=True)
                return rep_

            def _diag_safe(hp):
                if args.pr_sel_diag != "True" or hp not in _sel_log:
                    return
                try:
                    inv_rep["r_select_diag"] = _sel_diag(hp, _sel_log[hp])
                except Exception as e_:     # a diagnosis: never the run's end
                    print(f"[Prim] R selection diagnosis FAILED: {e_!r}", flush=True)
                    inv_rep["r_select_diag"] = {"error": repr(e_)}

            def _list_of(hp):           # (2026-12-17, --pr_rule_list) the ranked list: kept rules not in R
                if args.pr_rule_list != "True":
                    return []
                sel_ = set(_sel_log.get(hp, {}).get("sel", []))
                # (2026-12-17, the user: fill the 1 FA/min budget) --pr_list_videos (default: --pr_hp_videos) and
                # --pr_list_max 0 = no cap: d3hpsl used only 0.03-0.23 val FA/min at budget 1 (GBM 0.5-0.95)
                mv_ = args.pr_hp_videos if args.pr_list_videos < 0 else args.pr_list_videos
                ok_ = [ci for ci in range(len(cand_)) if ci not in sel_ and vids_c[ci] >= mv_
                       and det_c[ci] and eprec_c[ci] >= args.pr_list_min_prec]
                ok_.sort(key=lambda ci: (-eprec_c[ci], -len(det_c[ci])))
                sel_l = ok_[:args.pr_list_max or None]
                # (2026-12-18, --pr_list_score noisyor) near-duplicate rules (variants of one rule in cuts / windows)
                # are one piece of evidence: a rule joins the first earlier cluster whose first rule detects nearly
                # the same onsets (Jaccard >= --pr_list_dedup); the score takes the best rule per cluster
                cl_l, reps_l = [], []
                for ci in sel_l:
                    k_ = None
                    if args.pr_list_score == "noisyor":
                        d_ = det_c[ci]
                        for j_, rd_ in enumerate(reps_l):
                            u_ = len(d_ | rd_)
                            if u_ and len(d_ & rd_) / u_ >= args.pr_list_dedup:
                                k_ = j_
                                break
                    if k_ is None:
                        reps_l.append(det_c[ci])
                        k_ = len(reps_l) - 1
                    cl_l.append(k_)
                return [(cand_[ci], float(eprec_c[ci]), k_) for ci, k_ in zip(sel_l, cl_l)]

            if not args.pr_hp_select:
                out_ = _build(args.pr_hp_prec)
                _diag_safe(args.pr_hp_prec)
                out_[1]["_list"] = _list_of(args.pr_hp_prec)
                return out_
            # (2026-12-10, A2) hp chosen on val: at eps 0.3 the true rule's val event precision is 0.89 < 0.9, and the
            # fixed hp left only narrow variants (rho 0.9: test recall 0.08). Per hp of the grid the precise R is
            # built; the one with the highest val F-beta of event recall and precision wins (--pr_hp_beta; ties: the
            # higher hp).
            tried_hp = []
            for hp_ in sorted({float(x) for x in args.pr_hp_select.split(",") if x.strip()}, reverse=True):
                oR_, rep_ = _build(hp_)
                rc_, pc_ = rep_["R_val"][0], rep_["R_val"][1]
                b2_ = args.pr_hp_beta ** 2          # (2026-12-10) F-beta, beta 0.5: precision counts twice (recall x
                # precision chose hp 0.75 at rho 1, eps 0.3: +0.2 val recall for -0.1 precision, test FA/min 0.14 -> 0.53)
                sc_ = (1 + b2_) * pc_ * rc_ / max(b2_ * pc_ + rc_, 1e-9) if oR_ else -1.0
                tried_hp.append((sc_, hp_, oR_, rep_))
            best_ = max(tried_hp, key=lambda x: (x[0], x[1]))
            best_[3]["hp_select"] = [{"hp": h_, "val_recall": r_["R_val"][0], "val_precision": r_["R_val"][1],
                                      "val_fa_min": r_["R_val"][2], "R": r_["R"], "score": sc_}
                                     for sc_, h_, _o, r_ in tried_hp]
            best_[3]["hp_chosen"] = best_[1]
            _diag_safe(best_[1])
            best_[3]["_list"] = _list_of(best_[1])
            print(f"[Prim] precision-first R, hp chosen on val (--pr_hp_select {args.pr_hp_select}): {best_[1]} ("
                  + "; ".join(f"{h_}: F{args.pr_hp_beta:g} {sc_:.3f}" for sc_, h_, _o, _r in tried_hp) + ")", flush=True)
            return best_[2], best_[3]

        # 2c''. window fix (--pr_window_fix, 2026-12-16, the user: in the failure clips a rule of R often misses an
        # onset only because one literal's state holds with another duration than the rule's window). Per rule of R
        # (a conjunction) and windowed literal: the train onset rows where every other literal holds and the literal's
        # state holds now, but not in the rule's window; per other window of the same state (and cut) that covers >=
        # --pr_min_onsets of those train onsets a supplementary rule = the rule with that window (R's disjunction:
        # the literal's window widened). The supplements pass R's own test on val (event precision >= hp, >=
        # --pr_hp_videos videos, >= --pr_min_val_onsets new val onsets, R's union stays >= hp) and are added greedily
        # (<= --pr_wfix_max). Train mines them, val accepts them; test is not used.
        def _lit_test(R_, hp):
            """(2026-12-17, the user: shortcuts on ROAD++ by natural contrasts) per rule of R and literal L, the rule
            without L (rest) on the selection's videos (val, + train with --pr_r_pool): its alarms where L is false
            (rest & not L: the core without the context) - no real intervention on recorded videos, so the data's own
            contrast. Verdicts: redundant (the rest keeps event precision >= hp: L only narrows the rule -> dropped with
            --pr_lit_test apply), necessary (the new alarms' Wilson upper bound < hp: L matters - a cause or a proxy the
            data cannot tell apart), undecided (< --pr_lt_support onsets / episodes in the contrast). Also L alone where
            the rest is false (the context without the core). Rounds until no literal drops; R's union must stay >= hp
            (else the drop is undone)."""
            t_lt = time.time()
            L_ = args.pr_event_lead
            sel_ = paths["val"] + (paths["train"] if args.pr_r_pool == "True" else [])
            cur_ = [dict(r) for r in R_]
            rep_ = {"hp": hp, "mode": args.pr_lit_test, "rounds": [], "on": "val+train" if len(sel_) > len(paths["val"]) else "val"}

            def lits_of(r):
                return [r["core"]] + list(r["ev"])

            def plain(r):
                return r.get("form") == "A" and all(l[0] == "x" for l in lits_of(r)) and len(lits_of(r)) >= 2
            for rnd in range(3):
                jobs_ = []              # (rule index, literal index or -1 = the rule, rule dict)
                for i, r in enumerate(cur_):
                    jobs_.append((i, -1, -1, r))
                    if plain(r):
                        ls_ = lits_of(r)
                        for j in range(len(ls_)):
                            jobs_.append((i, j, 0, conj([l for k, l in enumerate(ls_) if k != j])))   # rest
                            jobs_.append((i, j, 1, conj([ls_[j]])))                                    # L alone
                if not any(j >= 0 for _i, j, _k, _r in jobs_):
                    break
                vfr_ = []
                with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                    for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, sel_):
                        Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                        a_ = np.asarray(a_, bool)
                        F_ = np.stack([fires(r, "val", Xf, Bf) for _i, _j, _k, r in jobs_], 1) & ~a_[:, None]
                        vfr_.append((F_, list(o_), a_))
                col = {(i, j, k): c for c, (i, j, k, _r) in enumerate(jobs_)}

                def ev_(get_f):
                    acc, det, vids = [0, 0, 0, 0, 0], 0, 0
                    for k_, (F_, o_, a_) in enumerate(vfr_):
                        f_ = get_f(F_)
                        acc = [x + y for x, y in zip(acc, event_counts(f_, o_, a_, args.pr_episode_gap, L_))]
                        h_ = sum(bool(f_[max(0, o - L_):max(0, o - MIN_LEAD)].any()) for o in o_)
                        det += h_
                        vids += bool(h_)
                    return acc, det, vids
                rows_, drops_ = [], []
                for i, r in enumerate(cur_):
                    if not plain(r):
                        continue
                    ls_ = lits_of(r)
                    full_c = col[(i, -1, -1)]
                    a_full, d_full, _v = ev_(lambda F_: F_[:, full_c])
                    p_full = a_full[0] / max(a_full[0] + a_full[1], 1)
                    best_ = None
                    for j in range(len(ls_)):
                        rc, lc = col[(i, j, 0)], col[(i, j, 1)]
                        a_r, d_r, v_r = ev_(lambda F_: F_[:, rc])
                        a_n, d_n, _vn = ev_(lambda F_: F_[:, rc] & ~F_[:, full_c])        # rest & not L
                        a_c, d_c, _vc = ev_(lambda F_: F_[:, lc] & ~F_[:, rc])            # L & not rest
                        p_r = a_r[0] / max(a_r[0] + a_r[1], 1)
                        n_n = a_n[0] + a_n[1]
                        p_n = a_n[0] / max(n_n, 1)
                        ub_n = float(1.0 - wilson(a_n[1], n_n)) if n_n else 1.0
                        p_c = a_c[0] / max(a_c[0] + a_c[1], 1)
                        if n_n == 0:
                            verdict = "no effect"          # L excludes no alarm: rest = the rule
                        elif d_n < args.pr_lt_support and n_n < args.pr_lt_support:
                            verdict = "undecided"
                        elif p_r >= hp and v_r >= args.pr_hp_videos:
                            verdict = "redundant"
                        elif ub_n < hp:
                            verdict = "necessary"
                        else:
                            verdict = "undecided"
                        row = {"rule": rule_text(r), "literal": names[ls_[j][1]], "verdict": verdict,
                               "rule_precision": round(p_full, 3), "rule_onsets": d_full,
                               "rest_precision": round(p_r, 3), "rest_onsets": d_r,
                               "new_episodes": int(n_n), "new_precision": round(p_n, 3), "new_ub": round(ub_n, 3),
                               "new_onsets": d_n, "context_only_precision": round(p_c, 3),
                               "context_only_episodes": int(a_c[0] + a_c[1])}
                        rows_.append(row)
                        if verdict == "redundant" and (best_ is None or (d_r, p_r) > best_[0]):
                            best_ = ((d_r, p_r), j)
                    if best_ is not None:
                        drops_.append((i, best_[1], best_[0][0]))
                applied_, dropped_ = [], []
                if args.pr_lit_test == "apply":     # the most onsets first; R's union must stay >= hp
                    for i, j, _d in sorted(drops_, key=lambda x: -x[2]):
                        def u_(F_, i=i, j=j):
                            d_ = dict(applied_ + [(i, j)])
                            u = np.zeros(len(F_), bool)
                            for k in range(len(cur_)):
                                u |= F_[:, col[(k, d_[k], 0)]] if k in d_ else F_[:, col[(k, -1, -1)]]
                            return u
                        a_u, _d2, _v2 = ev_(u_)
                        if a_u[0] / max(a_u[0] + a_u[1], 1) >= hp:
                            applied_.append((i, j))
                    for i, j in applied_:
                        ls_ = lits_of(cur_[i])
                        dropped_.append({"rule": rule_text(cur_[i]), "literal": names[ls_[j][1]]})
                        cur_[i] = dict(conj([l for k, l in enumerate(ls_) if k != j]), lit_dropped=names[ls_[j][1]])
                rep_["rounds"].append({"round": rnd, "tests": rows_, "redundant_rules": len(drops_), "dropped": dropped_})
                cnt_ = Counter(rw["verdict"] for rw in rows_)
                print(f"[Prim] literal test round {rnd} (hp {hp}, {rep_['on']}): {len(rows_)} literals of "
                      f"{len({rw['rule'] for rw in rows_})} rules: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt_.items()))
                      + f"; {len(applied_)} dropped", flush=True)
                for rw in rows_:
                    print(f"[Prim]   {rw['verdict']:9s} {rw['literal']:40s} in {rw['rule']}: rule P {rw['rule_precision']:.2f} "
                          f"({rw['rule_onsets']}), without it P {rw['rest_precision']:.2f} ({rw['rest_onsets']}); "
                          f"rest where L is false P {rw['new_precision']:.2f} on {rw['new_episodes']} ep. (ub "
                          f"{rw['new_ub']:.2f}, {rw['new_onsets']} new onsets); L where the rest is false P "
                          f"{rw['context_only_precision']:.2f} on {rw['context_only_episodes']} ep.", flush=True)
                if not applied_:
                    break
            seen_, out_ = set(), []
            for r in cur_:                  # duplicates after the drops
                k_ = tuple(sorted(l[1] for l in lits_of(r)))
                if k_ not in seen_:
                    seen_.add(k_)
                    out_.append(r)
            rep_.update(R_before=len(R_), R_after=len(out_), R_rules=[rule_text(r) for r in out_],
                        time_s=round(time.time() - t_lt, 1))
            print(f"[Prim] literal test: R {len(R_)} -> {len(out_)} rules; {rep_['time_s']} s", flush=True)
            return (out_ if args.pr_lit_test == "apply" else list(R_)), rep_

        def _window_fix(R_, hp):
            t_wf = time.time()
            L_ = args.pr_event_lead
            cands_ = []
            for c in window_mismatch_candidates(R_, data["train"]["X"], yv["train"], oix["train"], names,
                                                args.pr_min_onsets):
                r2_ = conj(c["lits"])
                _p, on_ = stats(fires(r2_, "train"), "train")
                cands_.append({"rule": r2_, "parent": c["parent"], "from": c["from"], "to": c["to"],
                               "train_mismatch_onsets": c["n"], "train_onsets": int(on_.sum())})
            rep_ = {"candidates": len(cands_), "added": [], "hp": hp}
            if not cands_:
                print(f"[Prim] window fix: no supplementary rule (no window mismatch on >= {args.pr_min_onsets} train "
                      f"onsets); {time.time() - t_wf:.0f} s", flush=True)
                return R_, rep_
            allr_ = list(R_) + [c["rule"] for c in cands_]
            vfr_ = []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, paths["val"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    a_ = np.asarray(a_, bool)
                    F_ = np.stack([fires(r, "val", Xf, Bf) for r in allr_], 1)
                    vfr_.append((F_ & ~a_[:, None], list(o_), a_))
            nR_ = len(R_)

            def ev_(get_f):
                acc = [0, 0, 0, 0, 0]
                for k_, (F_, o_, a_) in enumerate(vfr_):
                    acc = [x + y for x, y in zip(acc, event_counts(get_f(k_), o_, a_, args.pr_episode_gap, L_))]
                return acc

            def det_(get_f):
                out_, vids_ = set(), 0
                for k_, (F_, o_, a_) in enumerate(vfr_):
                    f_ = get_f(k_)
                    hit_ = [j for j, o in enumerate(o_) if f_[max(0, o - L_):max(0, o - MIN_LEAD)].any()]
                    out_.update((k_, j) for j in hit_)
                    vids_ += bool(hit_)
                return out_, vids_
            cur_ = [F_[:, :nR_].any(1) for F_, _o, _a in vfr_]
            covered_, _vv = det_(lambda k_: cur_[k_])
            info_ = []
            for ci_, c in enumerate(cands_):
                acc = ev_(lambda k_: vfr_[k_][0][:, nR_ + ci_])
                d_, v_ = det_(lambda k_: vfr_[k_][0][:, nR_ + ci_])
                c.update(val_precision=acc[0] / max(acc[0] + acc[1], 1), val_onsets=len(d_), val_videos=int(v_))
                info_.append(d_)
            added_ = []
            while len(added_) < args.pr_wfix_max:
                order_ = sorted(((len(info_[ci_] - covered_), c["val_precision"], ci_) for ci_, c in enumerate(cands_)
                                 if ci_ not in added_ and c["val_precision"] >= hp
                                 and c["val_videos"] >= args.pr_hp_videos), reverse=True)
                order_ = [o for o in order_ if o[0] >= args.pr_min_val_onsets]
                took_ = False
                for _g, _p, ci_ in order_:
                    acc = ev_(lambda k_: cur_[k_] | vfr_[k_][0][:, nR_ + ci_])
                    if acc[0] / max(acc[0] + acc[1], 1) >= hp:
                        added_.append(ci_)
                        cur_ = [cur_[k_] | vfr_[k_][0][:, nR_ + ci_] for k_ in range(len(vfr_))]
                        covered_ |= info_[ci_]
                        took_ = True
                        break
                if not took_:
                    break
            accR_ = ev_(lambda k_: cur_[k_])
            for ci_ in added_:
                c = cands_[ci_]
                rep_["added"].append({"rule": rule_text(c["rule"]), "parent": rule_text(R_[c["parent"]]),
                                      "from": c["from"], "to": c["to"], "train_mismatch_onsets": c["train_mismatch_onsets"],
                                      "train_onsets": c["train_onsets"], "val_precision": round(c["val_precision"], 3),
                                      "val_onsets": c["val_onsets"], "val_videos": c["val_videos"]})
            rep_.update(eligible=sum(c["val_precision"] >= hp and c["val_videos"] >= args.pr_hp_videos for c in cands_),
                        R_before=nR_, R_after=nR_ + len(added_),
                        val_after={"recall": accR_[2] / max(accR_[3], 1),
                                   "precision": accR_[0] / max(accR_[0] + accR_[1], 1),
                                   "fa_min": accR_[1] / max(accR_[4] / FPS / 60, 1e-9)},
                        time_s=round(time.time() - t_wf, 1),
                        top_candidates=[{**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()
                                            if k != "rule"}, "rule": rule_text(c["rule"])}
                                        for c in sorted(cands_, key=lambda c: -c["val_onsets"])[:30]])
            print(f"[Prim] window fix (hp {hp}): {len(cands_)} supplementary candidates from R's window mismatches on "
                  f"train, {rep_['eligible']} pass val (event precision >= {hp}, >= {args.pr_hp_videos} videos); "
                  f"{len(added_)} added -> R {nR_ + len(added_)}: val recall {rep_['val_after']['recall']:.3f}, "
                  f"precision {rep_['val_after']['precision']:.3f}, FA/min {rep_['val_after']['fa_min']:.2f}; "
                  f"{rep_['time_s']} s", flush=True)
            for a in rep_["added"]:
                print(f"[Prim]   + {a['rule']}  ({a['from']} -> {a['to']}; train mismatch onsets "
                      f"{a['train_mismatch_onsets']}, val P {a['val_precision']:.2f} on {a['val_onsets']})", flush=True)
            return list(R_) + [dict(cands_[ci_]["rule"], val_precision=float(cands_[ci_]["val_precision"]),
                                    window_fix=cands_[ci_]["from"] + " -> " + cands_[ci_]["to"]) for ci_ in added_], rep_

        hp_rep = None
        rule_list = []                  # (2026-12-17, --pr_rule_list) [(rule, pooled event precision)], ranked
        list_cl = np.zeros(0, np.int64)
        if args.pr_r_mode == "precise" and sets.get("p1"):
            out_R_, hp_rep = _precise_r()
            raw_l = hp_rep.pop("_list", []) if hp_rep else []
            rule_list = [(r_, p_) for r_, p_, _c in raw_l]
            list_cl = np.array([c_ for _r, _p, c_ in raw_l], np.int64)     # (cluster of near-duplicates per rule)
            if rule_list:
                inv_rep["rule_list"] = {"n": len(rule_list), "rules": [{"rule": rule_text(r_), "pooled_precision": p_}
                                                                       for r_, p_ in rule_list]}
                inv_rep["rule_list"]["clusters"] = int(len(set(list_cl.tolist())))
                inv_rep["rule_list"]["score"] = args.pr_list_score
                print(f"[Prim] ranked rule list ({args.pr_list_score}; {len(set(list_cl.tolist()))} clusters of "
                      f"near-duplicates): {len(rule_list)} kept rules not in R, pooled event precision "
                      f"{rule_list[0][1]:.2f} .. {rule_list[-1][1]:.2f}", flush=True)
            if out_R_:
                sets["R"] = out_R_
                if args.pr_window_fix == "True":
                    sets["R"], inv_rep["window_fix"] = _window_fix(sets["R"], float(hp_rep["prec"]))
                if args.pr_lit_test in ("diag", "apply"):     # (2026-12-17) natural-contrast literal test
                    sets["R"], inv_rep["lit_test"] = _lit_test(sets["R"], float(hp_rep["prec"]))
            inv_rep["precise"] = hp_rep
        # 2d. coverage completion (2026-12-08, the user: the kept rules that hold before a missed onset but are not in R):
        # kept rules added to R greedily by the val onsets R misses that they detect, while the increment is precise
        # on val events (marginal event precision >= pr_min_prec, >= pr_min_val_onsets new onsets)
        if args.pr_complete == "True" and sets.get("R") is not None and sets.get("p1"):
            t_cp = time.time()
            cand_ = [r for r in sets["p1"] if all(l[0] == "x" for l in [r["core"]] + list(r["ev"]))]
            Ka = len(names)
            Lc = max(1 + len(r["ev"]) for r in cand_) if cand_ else 1
            CI = np.full((len(cand_), Lc), Ka, dtype=np.int64)
            for i, r in enumerate(cand_):
                ats = [r["core"][1]] + [l[1] for l in r["ev"]]
                CI[i, :len(ats)] = ats
            vids_ = []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, paths["val"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src], np.ones((len(Xf), 1), bool)], axis=1)
                    uR = np.zeros(len(Xf), bool)
                    for r in sets["R"]:
                        uR |= fires(r, "val", Xf[:, :-1], Bf)
                    C = Xf[:, CI[:, 0]].copy()
                    for j in range(1, Lc):
                        C &= Xf[:, CI[:, j]]
                    C &= ~np.asarray(a_, bool)[:, None]
                    for o in o_ if MIN_LEAD else ():
                        C[max(0, o - MIN_LEAD):o] = False
                    vids_.append([uR, C, list(o_), np.asarray(a_, bool)])
            L_ = args.pr_event_lead

            def ev_tot(get_f):
                acc = [0, 0, 0, 0, 0]
                for k_, (uR, C, o_, a_) in enumerate(vids_):
                    acc = [x + y for x, y in zip(acc, event_counts(get_f(k_), o_, a_, args.pr_episode_gap, L_))]
                return acc
            added, tried = [], set()
            base_acc = ev_tot(lambda k_: vids_[k_][0])
            for _it in range(args.pr_complete_max):
                new_det = np.zeros(len(cand_), np.int64)
                for uR, C, o_, a_ in vids_:
                    for o in o_:
                        w_ = slice(max(0, o - L_), max(0, o - MIN_LEAD))
                        if not uR[w_].any():
                            new_det += C[w_].any(0)
                order_ = [int(i) for i in np.argsort(-new_det, kind="stable") if new_det[i] >= args.pr_min_val_onsets
                          and int(i) not in tried][:10]
                pick = None
                for i in order_:          # exact check of the increment on the val events
                    tried.add(i)
                    acc = ev_tot(lambda k_: vids_[k_][0] | vids_[k_][1][:, i])
                    d_tp, d_fp, d_det = acc[0] - base_acc[0], acc[1] - base_acc[1], acc[2] - base_acc[2]
                    if d_det >= args.pr_min_val_onsets and d_tp / max(d_tp + d_fp, 1) >= (
                            max(args.pr_min_prec, args.pr_hp_prec) if args.pr_r_mode == "precise" else args.pr_min_prec):
                        pick = (i, acc, d_det, d_fp)
                        break
                if pick is None:
                    break
                i, base_acc = pick[0], pick[1]
                for v_ in vids_:
                    v_[0] = v_[0] | v_[1][:, i]
                r_ = {**cand_[i], "complete": True}
                sets["R"].append(r_)
                added.append({"rule": rule_text(r_), "new_val_onsets": int(pick[2]), "new_false": int(pick[3]),
                              "val_precision": float(cand_[i].get("val_precision", 0.0))})
            fa_ = base_acc[1] / max(base_acc[4] / FPS / 60, 1e-9)
            inv_rep["complete"] = {"added": added, "val_det": int(base_acc[2]), "val_onsets": int(base_acc[3]),
                                   "val_fa": float(fa_), "candidates": len(cand_)}
            print(f"[Prim] completion: +{len(added)} kept rules -> R {len(sets['R'])}; val onsets "
                  f"{base_acc[2]}/{base_acc[3]}, val FA/min {fa_:.2f}; {time.time() - t_cp:.0f} s", flush=True)
        # 2e. (2026-12-22, --pr_abstract) predicate invention for readability: R + list rewritten into fewer rules
        # over invented predicates (rule_abstract.py); every later step (timing, list score, budgets) uses them
        if args.pr_abstract == "True" and sets.get("R") and args.pr_r_mode == "precise":
            from src.exp_roadpp import rule_abstract as RA
            t_ab = time.time()
            hpA = float(hp_rep["prec"]) if hp_rep else float(args.pr_hp_prec)

            def _lits(r):
                return [r["core"]] + list(r["ev"])

            def _ok(r):             # full conjunctions of atoms / ORs (m-of-n and bound literals stay as they are)
                return (r.get("form", "A") == "A" and r.get("theta", len(r["ev"])) >= len(r["ev"])
                        and all(l[0] in ("x", "m") for l in _lits(r)))

            def _slots(r):
                return [frozenset([int(l[1])]) if l[0] == "x" else frozenset(int(a) for a in l[1]) for l in _lits(r)]
            keepR_ = [r for r in sets["R"] if not _ok(r)]
            poolA = [(_slots(r), hpA, "R") for r in sets["R"] if _ok(r)]
            poolA += [(_slots(r), max(float(p_) - args.pr_abs_eps, args.pr_list_min_prec), "list")
                      for r, p_ in rule_list[:args.pr_abs_max_pool] if _ok(r)]
            keepL_ = [(r, p_) for r, p_ in rule_list if not _ok(r)]
            U_ = sorted({a for sl, _b, _o in poolA for s_ in sl for a in s_})
            before_ = {"R": len(sets["R"]), "list": len(rule_list),
                       "R_literals": sum(len(_lits(r)) for r in sets["R"]),
                       "list_literals": sum(len(_lits(r)) for r, _p in rule_list),
                       "distinct_literals": len({rule_text({"form": "A", "core": l, "ev": [], "theta": 0})
                                                 for r in list(sets["R"]) + [r for r, _p in rule_list] for l in _lits(r)})}
            sel_paths_ = paths["val"] + (paths["train"] if args.pr_r_pool == "True" else [])
            unitsA = []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_:
                for _v, Xf, Bf, o_, a_ in fmap(ex_, process_full, sel_paths_):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    unitsA.append((Xf[:, U_], list(o_), np.asarray(a_, bool)))
            evA = RA.Evidence(unitsA, U_, args.pr_episode_gap, args.pr_event_lead, MIN_LEAD, MAX_EARLY)
            del unitsA
            Rn_, Ln_, pc_, rep_ab = RA.abstract(
                poolA, names, evA, hpA, eps=args.pr_abs_eps, list_floor=args.pr_list_min_prec,
                min_new=args.pr_hp_min_new if args.pr_hp_min_new > 0 else args.pr_min_val_onsets,
                max_r=args.pr_hp_max, list_mode=args.pr_abs_list, merge_mode=args.pr_abs_merge,
                max_stems=args.pr_abs_max_stems, log=lambda m: print("[Prim] " + m, flush=True))

            def _mk(k, p_):
                ls_ = [("x", int(next(iter(s_)))) if len(s_) == 1 else ("m", tuple(sorted(int(a) for a in s_)))
                       for s_ in k]
                return {"form": "A", "core": ls_[0], "ev": ls_[1:], "theta": len(ls_) - 1,
                        "val_precision": float(p_), "abstract": True}
            if Rn_:
                sets["R"] = [_mk(k, p_) for k, p_ in Rn_] + keepR_
                rule_list = [(_mk(k, p_), float(p_)) for k, p_ in Ln_] + keepL_
                list_cl = np.arange(len(rule_list), dtype=np.int64)
            else:
                print("[Prim] abstraction: no abstract rule reaches hp - the model is kept as it was", flush=True)
            preds_ = [{"predicate": merged_name([names[a] for a in sorted(s_)]), "atoms": len(s_), "uses": int(n_)}
                      for s_, n_ in pc_.most_common()]
            inv_rep["abstract"] = {**rep_ab, "applied": bool(Rn_), "before": before_, "hp": hpA,
                                   "eps": args.pr_abs_eps, "list_mode": args.pr_abs_list, "predicates_list": preds_,
                                   "R_rules": [rule_text(r) for r in sets["R"]],
                                   "list_rules": [[rule_text(r), round(p_, 3)] for r, p_ in rule_list[:200]],
                                   "time_total_s": round(time.time() - t_ab, 1)}
            if rule_list and Rn_:
                inv_rep["rule_list"] = {"n": len(rule_list), "rules": [{"rule": rule_text(r_), "pooled_precision": p_}
                                                                       for r_, p_ in rule_list],
                                        "clusters": len(rule_list), "score": args.pr_list_score, "abstract": True}
            print(f"[Prim] abstraction: R {before_['R']} -> {len(sets['R'])} rules, list {before_['list']} -> "
                  f"{len(rule_list)}; literals {before_['R_literals'] + before_['list_literals']} -> "
                  f"{rep_ab['R_literals'] + rep_ab['list_literals']}; {len(preds_)} invented predicates "
                  f"({time.time() - t_ab:.0f} s)", flush=True)
            nm_ = rep_ab.get("named") or {}
            for t_, p_ in nm_.get("R", []):
                print(f"[Prim]   R' {t_}  (P {p_:.2f})", flush=True)
            for d_ in (nm_.get("motifs") or [])[:10]:
                print(f"[Prim]   {d_['name']} ({d_['uses']} uses) = {d_['definition']}", flush=True)
            for d_ in (nm_.get("predicates") or [])[:25]:
                print(f"[Prim]   {d_['name']} ({d_['uses']} uses, {d_['atoms']} atoms) = {d_['definition']}", flush=True)
        # 2c. latent variables behind the weak cues of the onsets A misses (latent_cues; causal check)
        if args.pr_latent == "True":
            from src.exp_roadpp import latent_cues
            t_lat = time.time()
            covA_ = np.zeros(n_tr, bool)
            for r in sets["A"]:
                covA_ |= stats(fires(r, "train"), "train")[1]
            miss = np.nonzero(~covA_)[0]
            pos_r = np.nonzero(yv["train"] & np.isin(oix["train"], miss))[0]
            neg_r = np.nonzero(~yv["train"])[0]
            pc_ = [cause(data["train"]["keys"][i]) for i in pos_r]
            lat_md, lat_js = latent_cues.analyse(data["train"]["X"], names, pos_r, neg_r, data["train"]["rows"], pc_,
                                                 dataset / "meta" / "world", args.pr_workers, k=args.pr_lat_k)
            inv_rep["latent"] = (lat_md, lat_js)
            print(f"[Prim] latent: {time.time() - t_lat:.0f} s")
        # 3. frame rows of the test split (precision, onset recall within WINDOW, explained share per cause)
        for nm_, rs in sets.items():
            masks = [fires(r, "test") for r in rs]
            union = np.logical_or.reduce(masks) if masks else np.zeros(len(yv["test"]), bool)
            up, uon = stats(union, "test")
            inv_rep.setdefault(nm_, {}).update(
                {"n": len(rs), "literals": sum(1 + len(r["ev"]) for r in rs), "frame_precision": up,
                 "frame_recall": float(uon.mean()) if len(uon) else 0.0,
                 "per": [stats(m, "test") for m in masks] if nm_ in ("A", "B", "R") else []})
        # 4. events on every test frame (alarm episodes; onsets detected within lead frames before them)
        ev_acc = {nm_: [0, 0, 0, 0, 0] for nm_ in sets}
        per_rule = {nm_: np.zeros((len(sets[nm_]), 2), int) for nm_ in ("A", "B", "R")}
        det_cause = {nm_: defaultdict(lambda: [0, 0]) for nm_ in sets}
        gbm_scores = []
        r_test_u = []                   # (2026-12-15) R's alarms per test video (the budget rows without the corrector)
        hyp_ok = [h for h in hyp_rep if "missing" not in h]
        hyp_ev = {h["name"]: [0, 0, 0, 0, 0] for h in hyp_ok}
        onset_cases = []
        video_ev = defaultdict(dict)     # per test video: (true ep., false ep., detected, onsets, risk frames) per system
        ext = {}                                 # model -> {video: {frame: score}} of the head (--pr_ext)
        if args.pr_ext:
            ej = json.loads(Path(args.pr_ext).read_text())["heads"].get(
                args.pr_head if ah is not None else f"av:{args.pr_head}", {})      # agent heads: {tube uid: ...}
            ext = {m: {v: dict((int(t), float(sc)) for t, sc in fr) for v, fr in per.items()} for m, per in ej.items()}
        ext_scores = {m: [] for m in ext}
        leads = [int(round(x * FPS)) for x in LEADS_S]
        hz = {nm_: {"ev": {L: [0, 0, 0] for L in leads}, "warn": [], "risk": 0, "n": 0} for nm_ in ("A", "R", "gbm")}

        # fixed false-alarm budgets: the rules of p1 / R added by val precision (prefixes on a geometric grid)
        bud = {}
        for key in ("p1", "R"):
            rs_ = sets.get(key, [])
            order_ = sorted(range(len(rs_)), key=lambda j: -rs_[j].get("val_precision", 0.0))
            ks_ = sorted({min(len(order_), int(round(1.3 ** e))) for e in range(0, 60)} - {0})
            bud[key] = {"order": order_, "ks": ks_, "acc": {k: [0, 0, 0, 0, 0] for k in ks_},
                        "cz": {k: Counter() for k in ks_}, "n_cz": Counter()}

        def bud_add(key, fs_, onsets, active, vid):
            b_ = bud[key]
            u = np.zeros(len(active), bool)
            done = 0
            for k in b_["ks"]:
                for j in b_["order"][done:k]:
                    u |= fs_[j]
                done = k
                c_ = event_counts(u, onsets, active, args.pr_episode_gap, args.pr_event_lead)
                b_["acc"][k] = [x + y for x, y in zip(b_["acc"][k], c_)]
                ua = u & ~active
                for o in onsets:
                    if ua[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any():
                        b_["cz"][k][cause((vid, o))] += 1
            if key == "R":
                for o in onsets:
                    bud["n_cz"] = bud.get("n_cz", Counter())
                    bud["n_cz"][cause((vid, o))] += 1

        def hz_add(key, f, onsets, active, vid):
            st_, wn_ = lead_stats(f, onsets, active, args.pr_episode_gap, leads)
            for L in leads:
                hz[key]["ev"][L] = [x + y for x, y in zip(hz[key]["ev"][L], st_[L])]
            hz[key]["warn"] += [(cause((vid, o)), w_) for o, w_ in zip(onsets, wn_)]
            hz[key]["risk"] += int((~active).sum())
            hz[key]["n"] += len(onsets)
        kept_set = set(int(i) for i in kept)
        okc = (vprec >= args.pr_min_prec) & (von >= args.pr_min_val_onsets) & sig_ok

        def missed_candidates(Xf, active, o, args, top=8):
            """The candidate rules (beam search) holding in the 2 s before a missed onset: the best by val precision,
            with why each was not kept (val precision / val onsets / Wilson bound below the bars, or a near copy)."""
            lo_w, hi_w = max(0, o - args.pr_event_lead), max(0, o - MIN_LEAD)
            rows = np.arange(lo_w, hi_w)
            rows = rows[~active[rows]] if len(rows) else rows
            if not len(rows):
                return {"n_cands": 0, "cands": []}
            Xw = np.concatenate([Xf[rows], np.ones((len(rows), 1), bool)], axis=1)
            F = Xw[:, Rcand[:, 0]].copy()
            for j in range(1, Rcand.shape[1]):
                F &= Xw[:, Rcand[:, j]]
            idx = np.nonzero(F.any(axis=0))[0]
            out = []
            for i in idx[np.argsort(-vprec[idx])][:top]:
                why = ("kept (p1), not in R's alarm" if int(i) in kept_set else "near copy of a kept rule" if okc[i] else
                       "val precision < %g" % args.pr_min_prec if vprec[i] < args.pr_min_prec else
                       "val onsets < %d" % args.pr_min_val_onsets if von[i] < args.pr_min_val_onsets else
                       ("not significant (binomial, BH q %g)" % args.pr_fdr if args.pr_keep_test == "binom"
                        else "Wilson bound < %g" % args.pr_min_lb))
                out.append({"rule": text(rules[i]), "val_precision": round(float(vprec[i]), 3),
                            "val_onsets": int(von[i]), "val_lb": round(float(vlb[i]), 3), "why": why})
            return {"n_cands": int(len(idx)), "cands": out}
        with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
            for vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths["test"]):
                Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                for m, per in ext.items():
                    k_, lo_ = split_key(vid)
                    fr = per.get(k_, {})
                    if lo_:
                        fr = {t_ - lo_: sc_ for t_, sc_ in fr.items()}
                    ext_scores[m].append((vid, len(Xf), fr, onsets, active))
                for h in hyp_ok:
                    m = hyp_mask(Xf, h["terms"], pos_of)
                    hyp_ev[h["name"]] = [x + y for x, y in zip(hyp_ev[h["name"]], event_counts(
                        m, onsets, active, args.pr_episode_gap, args.pr_event_lead))]
                    ma_ = m & ~active                   # the test onsets it detects (per-case lookups)
                    h.setdefault("det_onsets", []).extend(
                        [vid, int(o)] for o in onsets if ma_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                for nm_, rs in sets.items():
                    fs = [fires(r, "test", Xf, Bf) for r in rs]
                    u = np.logical_or.reduce(fs) if fs else np.zeros(len(Xf), bool)
                    c_ = event_counts(u, onsets, active, args.pr_episode_gap, args.pr_event_lead)
                    ev_acc[nm_] = [x + y for x, y in zip(ev_acc[nm_], c_)]
                    if nm_ in ("A", "R"):
                        hz_add(nm_, u, onsets, active, vid)
                    if nm_ == "R":
                        video_ev[vid]["R"] = list(event_counts(u, onsets, active, args.pr_episode_gap,
                                                               args.pr_event_lead))
                        r_test_u.append((u & ~active, onsets, active, vid))
                    if nm_ == "R":          # per test onset: R's alarms in [o - 60, o + 20] (fail_viz) and the rules
                        for o in onsets:        # that alarmed in the 2 s before it, with every literal's frames
                            lo_, hi_ = max(0, o - 60), min(len(u), o + 21)
                            ua_ = u[lo_:hi_] & ~active[lo_:hi_]
                            fired = [j for j, f in enumerate(fs)
                                     if (f & ~active)[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any()][:4]
                            rf = []
                            for j in fired:
                                r_ = rs[j]
                                lits_ = [r_["core"]] + list(r_["ev"])
                                atoms_ = []
                                for l_ in lits_[:8]:
                                    col_ = lit_col("test", l_, Xf, Bf)[lo_:hi_]
                                    atoms_.append({"name": lit_name(l_), "on": [int(x) + lo_ for x in np.nonzero(col_)[0]]})
                                rf.append({"rule": j, "form": r_.get("form"), "theta": r_.get("theta"),
                                           "n_ev": len(r_["ev"]), "atoms": atoms_})
                            det_ = bool((u & ~active)[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                            oc_ = {"vid": vid, "onset": int(o), "cause": cause((vid, o)), "lo": lo_, "det_R": det_,
                                   "alarm_R": [int(x) + lo_ for x in np.nonzero(ua_)[0]], "rules_fired": rf}
                            if not det_:            # the candidates that held before it, and why they were dropped
                                oc_.update(missed_candidates(Xf, active, o, args))
                            onset_cases.append(oc_)
                    if nm_ in bud:
                        bud_add(nm_, fs, onsets, active, vid)
                    ua = u & ~active
                    for o in onsets:
                        cz = cause((vid, o))
                        det_cause[nm_][cz][0] += 1
                        det_cause[nm_][cz][1] += int(ua[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                    if nm_ in per_rule:
                        for j, f in enumerate(fs):
                            tp_, fp_, *_r = event_counts(f, onsets, active, args.pr_episode_gap, args.pr_event_lead)
                            per_rule[nm_][j] += (tp_, fp_)
                if gbm is not None:
                    fa_ = [fires(r, "test", Xf, Bf) for r in sets["A"]]
                    uA = np.logical_or.reduce(fa_) if fa_ else np.zeros(len(Xf), bool)
                    xon = Xf[[max(o - LEAD0 - WINDOW, 0) for o in onsets]] if onsets else np.zeros((0, Xf.shape[1]), bool)
                    gbm_scores.append((gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1], onsets, active,
                                       vid, uA, xon))
        for nm_, (tp_, fp_, det_, non_, risk_) in ev_acc.items():
            inv_rep[nm_].update({"event_precision": tp_ / max(tp_ + fp_, 1), "event_recall": det_ / max(non_, 1),
                                 "fa_per_min": fp_ / max(risk_ / FPS / 60, 1e-9),
                                 "by_cause": {k: tuple(v) for k, v in det_cause[nm_].items()}})
        for h in hyp_ok:
            tp_, fp_, det_, non_, risk_ = hyp_ev[h["name"]]
            h["event"] = (tp_ / max(tp_ + fp_, 1), det_ / max(non_, 1), fp_ / max(risk_ / FPS / 60, 1e-9))
        for nm_ in ("A", "B", "R"):
            inv_rep[nm_]["rule_event_precision"] = [tp_ / max(tp_ + fp_, 1) for tp_, fp_ in per_rule[nm_]]
        # the gradient-boosted model at the FA/min of rule set A (its threshold set on test: favours the model)
        inv_rep["gbm"] = None
        if gbm_scores:
            allsc = np.concatenate([g[0] for g in gbm_scores])
            target_fa = inv_rep["A"]["fa_per_min"]
            best_g = None
            for th in np.unique(np.quantile(allsc, np.linspace(0.5, 0.9995, 80))):
                acc = [0, 0, 0, 0, 0]
                for sc, o_, a_, *_r in gbm_scores:
                    acc = [x + y for x, y in zip(acc, event_counts(sc >= th, o_, a_, args.pr_episode_gap,
                                                                    args.pr_event_lead))]
                fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                if fa <= target_fa and (best_g is None or acc[2] > best_g["det"]):
                    best_g = {"det": acc[2], "event_precision": acc[0] / max(acc[0] + acc[1], 1),
                              "event_recall": acc[2] / max(acc[3], 1), "fa_per_min": fa, "threshold": float(th)}
            inv_rep["gbm"] = best_g
            # the same at the FA/min of R (A + residual rules), with its detection per cause
            target_r = inv_rep["R"]["fa_per_min"]
            best_r = None
            for th in np.unique(np.quantile(allsc, np.linspace(0.5, 0.9995, 80))):
                acc = [0, 0, 0, 0, 0]
                for sc, o_, a_, *_r in gbm_scores:
                    acc = [x + y for x, y in zip(acc, event_counts(sc >= th, o_, a_, args.pr_episode_gap,
                                                                    args.pr_event_lead))]
                fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                if fa <= target_r and (best_r is None or acc[2] > best_r["det"]):
                    best_r = {"det": acc[2], "event_precision": acc[0] / max(acc[0] + acc[1], 1),
                              "event_recall": acc[2] / max(acc[3], 1), "fa_per_min": fa, "threshold": float(th)}
            if best_r is not None:
                rc = defaultdict(lambda: [0, 0])
                for sc, o_, a_, vid, *_r in gbm_scores:
                    fg = (sc >= best_r["threshold"]) & ~a_
                    for o in o_:
                        cz = cause((vid, o))
                        rc[cz][0] += 1
                        rc[cz][1] += int(fg[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                best_r["by_cause"] = {k: tuple(v) for k, v in rc.items()}
            inv_rep["gbm_R"] = best_r
            if best_r is not None:
                for sc, o_, a_, vid, *_r in gbm_scores:
                    video_ev[vid]["gbm"] = list(event_counts(sc >= best_r["threshold"], o_, a_, args.pr_episode_gap,
                                                             args.pr_event_lead))
                gidx = {(c["vid"], c["onset"]): c for c in onset_cases}
                for sc, o_, a_, vid, *_r in gbm_scores:
                    hz_add("gbm", sc >= best_r["threshold"], o_, a_, vid)
                    fg_ = (sc >= best_r["threshold"]) & ~a_
                    for o in o_:
                        c_ = gidx.get((vid, int(o)))
                        if c_ is not None:
                            c_["det_gbm"] = bool(fg_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                            c_["gbm"] = [round(float(x), 3) for x in sc[c_["lo"]:min(len(sc), o + 21)]]
                            c_["gbm_thr"] = best_r["threshold"]
            # which onsets only the model detects (vs rule set A): causes and the atoms that hold 0.5 s before them
            if best_g is not None:
                lead = args.pr_event_lead
                det = lambda f, a_, o: bool((f & ~a_)[max(0, o - lead):max(0, o - MIN_LEAD)].any())
                gcause, gonly, aonly, xs_only = defaultdict(lambda: [0, 0]), [], [], []
                for sc, o_, a_, vid, uA, xon in gbm_scores:
                    fg = sc >= best_g["threshold"]
                    for k, o in enumerate(o_):
                        cz = cause((vid, o))
                        dg, da = det(fg, a_, o), det(uA, a_, o)
                        gcause[cz][0] += 1
                        gcause[cz][1] += int(dg)
                        if dg and not da:
                            gonly.append((vid, o, cz))
                            xs_only.append(xon[k])
                        elif da and not dg:
                            aonly.append((vid, o, cz))
                inv_rep["gbm"]["by_cause"] = {k: tuple(v) for k, v in gcause.items()}
                neg_share = data["test"]["X"][~yv["test"]].mean(0)
                lift = []
                if xs_only:
                    sh = np.stack(xs_only).mean(0)
                    for j in np.argsort(-(sh - neg_share))[:25]:
                        lift.append((names[j], float(sh[j]), float(neg_share[j])))
                inv_rep["gbm_only"] = {"onsets": gonly, "rules_only": aonly, "atoms": lift,
                                       "by_cause": Counter(c for _v, _o, c in gonly)}
        inv_rep["horizon"] = hz
        inv_rep["onset_cases"] = onset_cases
        inv_rep["video_events"] = video_ev
        # timing corrector (rules: that; a model on the context history: when)
        if args.pr_timing == "True" and sets.get("R"):
            from sklearn.ensemble import HistGradientBoostingClassifier as _HGB
            t_tm = time.time()
            rsR = sets["R"]
            H = args.pr_tm_hold
            litc = set()
            for r in rsR:
                for l in [r["core"]] + list(r["ev"]):
                    if l[0] == "x":
                        litc.add(int(l[1]))
                    elif l[0] == "m":
                        litc.update(int(a) for a in l[1])
            yk_ = np.array([k is not None for k in data["train"]["keys"]])
            Xtr_ = data["train"]["X"]
            diff_ = np.abs(Xtr_[yk_].mean(0) - Xtr_[~yk_].mean(0))
            diff_ = np.where(int_ban[:len(diff_)], -1.0, diff_)       # (--pr_int family: banned atoms never features)
            tm_cols = np.array(sorted({c for c in litc if not int_ban[c]}
                                      | set(np.argsort(-diff_)[:args.pr_tm_top].tolist())), dtype=np.int64)

            def tm_feats(Xf, Bf, active, onsets):
                """armed frames, their features, target (an onset in the next WINDOW frames), R's alarms."""
                T = len(Xf)
                F = np.stack([fires(r, "train", Xf, Bf) for r in rsR], 1) & ~active[:, None]
                u = F.any(1)
                cs = np.r_[0, np.cumsum(u)]
                idx = np.arange(T)
                armed = ((cs[idx + 1] - cs[np.maximum(idx - H, 0)]) > 0) & ~active
                csF = np.vstack([np.zeros((1, F.shape[1]), np.int64), np.cumsum(F, 0)])
                recent = (csF[idx + 1] - csF[np.maximum(idx - H, 0)]) > 0                  # rule j alarmed lately
                last = np.full(T, H + 1.0)
                first = np.full(T, 0.0)
                lt, start = -10 ** 6, None
                for t in range(T):
                    if u[t]:
                        lt = t
                    if armed[t]:
                        start = t if start is None else start
                        last[t], first[t] = t - lt, t - start
                    else:
                        start = None
                X_ = np.concatenate([Xf[:, tm_cols], recent, last[:, None], first[:, None], u[:, None]], 1)
                y_ = np.zeros(T, bool)
                for o in onsets:
                    y_[max(0, o - LEAD0 - WINDOW):max(0, o - LEAD0)] = True
                return armed, X_.astype(np.float32), y_, u
            TX, TY = [], []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
                for _vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths["train"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    armed, X_, y_, _u = tm_feats(Xf, Bf, active, onsets)
                    TX.append(X_[armed]); TY.append(y_[armed])
                TX, TY = np.concatenate(TX), np.concatenate(TY)
                tm = _HGB(max_iter=200, random_state=0).fit(TX, TY) if TY.any() and (~TY).any() else None
                vals, gval = [], []
                fire_L = cand_firer([r_ for r_, _p in rule_list]) if rule_list else None
                prec_L = np.array([p_ for _r, p_ in rule_list])

                ord_L = np.argsort(list_cl, kind="stable") if len(list_cl) == len(prec_L) else None
                if ord_L is not None and len(ord_L):
                    cs_ = list_cl[ord_L]
                    starts_L = np.r_[0, np.nonzero(np.diff(cs_))[0] + 1]

                def _list_score(Xf):    # the best pooled precision of a firing list rule, -1: none fires
                    F_ = fire_L(Xf)
                    if args.pr_list_score == "noisyor" and ord_L is not None and len(ord_L):
                        # (2026-12-18) evidence of several firing rules adds up: 1 - prod over clusters (1 - p),
                        # p = the best pooled precision of a firing rule of the cluster
                        P_ = np.where(F_, prec_L[None, :], 0.0)[:, ord_L]
                        Pc = np.maximum.reduceat(P_, starts_L, axis=1)
                        return np.where(F_.any(1), 1.0 - np.prod(1.0 - Pc, axis=1), -1.0)
                    return np.where(F_.any(1), np.where(F_, prec_L[None, :], -1.0).max(1), -1.0)
                gap_ = {}               # (2026-12-19, --pr_gap_cases) (vid, onset) -> list rules / GBM atoms
                ix_n = {n_: i_ for i_, n_ in enumerate(names)}
                g_top = [ix_n[a_["atom"]] for a_ in (gbm_top or [])[:25] if a_["atom"] in ix_n]
                txt_L = [rule_text(r_) for r_, _p in rule_list]

                def gap_info(vid, Xf, onsets, active):
                    act_ = np.asarray(active, bool)
                    FL_ = fire_L(Xf) & ~act_[:, None] if fire_L is not None else None
                    gs_ = (gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1] if gbm is not None
                           else None)
                    for o in onsets:
                        lo_, hi_ = max(0, o - args.pr_event_lead), max(0, o - MIN_LEAD)
                        d_ = {"list_fired": [], "gbm_max": None, "gbm_atoms": []}
                        if FL_ is not None and hi_ > lo_:
                            j_ = np.nonzero(FL_[lo_:hi_].any(0))[0]
                            j_ = j_[np.argsort(-prec_L[j_], kind="stable")][:5]
                            d_["list_fired"] = [[txt_L[k], round(float(prec_L[k]), 3)] for k in j_]
                        if gs_ is not None and hi_ > lo_:
                            t_ = lo_ + int(np.argmax(np.where(act_[lo_:hi_], -1.0, gs_[lo_:hi_])))
                            d_["gbm_max"] = round(float(gs_[t_]), 4)
                            d_["gbm_atoms"] = [names[c_] for c_ in g_top if Xf[t_, c_]][:12]
                        gap_[(str(vid), int(o))] = d_
                ctx_c, ctx_cols, ctx_m = [], [], {}     # (2026-12-19, --pr_ctx_audit) literals, columns, masks
                if args.pr_ctx_audit == "True":
                    try:
                        cnt_c = Counter()
                        for r_ in list(rsR or []):
                            for l_ in {ctx_lit(x) for x in ctx_split(rule_text(r_))} - {None}:
                                cnt_c[l_] += 5          # an R rule counts as much as 5 list rules
                        for r_, _p in rule_list:
                            for l_ in {ctx_lit(x) for x in ctx_split(rule_text(r_))} - {None}:
                                cnt_c[l_] += 1
                        by_l = {}
                        for j_, n_ in enumerate(names):
                            if not n_.startswith("!"):
                                by_l.setdefault(_WIN_RE.sub("", n_), []).append(j_)
                        for l_, _n in cnt_c.most_common():
                            if l_ in by_l and len(ctx_c) < args.pr_ctx_top:
                                ctx_c.append(l_)
                                ctx_cols.append(by_l[l_])
                        print(f"[Prim] context audit: {len(cnt_c)} context literals in R + list, {len(ctx_c)} audited",
                              flush=True)
                    except Exception as e_:     # a diagnosis: never the run's end
                        print(f"[Prim] context audit FAILED (candidates): {e_!r}", flush=True)
                        ctx_c = []
                vL, tL = [], []
                if tm is not None:     # (--pr_calib_frac: the thresholds on the held-out calibration videos)
                    for _vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths.get("calib") or paths["val"]):
                        Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                        armed, X_, _y, u = tm_feats(Xf, Bf, active, onsets)
                        p_ = np.zeros(len(Xf))
                        if armed.any():
                            p_[armed] = tm.predict_proba(X_[armed])[:, 1]
                        vals.append((p_, armed, u, onsets, active))
                        if fire_L is not None:
                            vL.append(_list_score(Xf))
                        if gbm is not None:         # the GBM's val scores: its budget thresholds on val too
                            gval.append((gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1], onsets, active))
            tmr = {"rows": int(len(TY)), "pos": int(TY.sum()) if len(TY) else 0, "cols": int(len(tm_cols)) + 3}
            if tm is not None and vals:
                accR = [0, 0, 0, 0, 0]
                for p_, armed, u, o_, a_ in vals:
                    accR = [x + y for x, y in zip(accR, event_counts(u, o_, a_, args.pr_episode_gap, args.pr_event_lead))]
                faR = accR[1] / max(accR[4] / FPS / 60, 1e-9)
                ap_ = [p_[armed] for p_, armed, *_r in vals if armed.any()]
                allp = np.concatenate(ap_) if ap_ else np.zeros(0)
                # (2026-12-21) R never fires on the calibration videos (e.g. one narrow rule): the corrector gets a
                # threshold no score reaches (R + T alarms nothing), so the test pass, the list and the budgets still run
                best_t = None if len(allp) else (2.0, 0)
                for th in (np.unique(np.quantile(allp, np.linspace(0.0, 0.99, 60))) if len(allp) else []):
                    acc = [0, 0, 0, 0, 0]
                    for p_, armed, u, o_, a_ in vals:
                        acc = [x + y for x, y in zip(acc, event_counts(armed & (p_ >= th), o_, a_, args.pr_episode_gap,
                                                                        args.pr_event_lead))]
                    fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                    if fa <= faR and (best_t is None or acc[2] > best_t[1]):
                        best_t = (float(th), acc[2])
                faT_val = None
                if best_t is not None:      # R + timing's val FA/min at its threshold: the GBM's val target
                    accV = [0, 0, 0, 0, 0]
                    for p_, armed, u, o_, a_ in vals:
                        accV = [x + y for x, y in zip(accV, event_counts(armed & (p_ >= best_t[0]), o_, a_,
                                                                          args.pr_episode_gap, args.pr_event_lead))]
                    faT_val = accV[1] / max(accV[4] / FPS / 60, 1e-9)
                tmr["val"] = {"R_det": accR[2], "R_fa": faR, "theta": best_t[0] if best_t else None,
                              "det": best_t[1] if best_t else None, "fa": faT_val}
                if best_t is not None:
                    th = best_t[0]
                    accT, accU = [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]
                    czT, czU, czN = Counter(), Counter(), Counter()
                    early_fixed = early = 0
                    tm_cases = {}
                    ttest = []              # (R + timing score, -1 where not armed), onsets, active: the budgets
                    ttest_u = []            # (2026-12-14) R alone as 1 / -1, the budgets' R-alone candidate
                    with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
                        for vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths["test"]):
                            Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                            armed, X_, _y, u = tm_feats(Xf, Bf, active, onsets)
                            p_ = np.zeros(len(Xf))
                            if armed.any():
                                p_[armed] = tm.predict_proba(X_[armed])[:, 1]
                            g = armed & (p_ >= th)
                            ttest.append((np.where(armed, p_, -1.0), onsets, active, vid))
                            ttest_u.append((np.where(u, 1.0, -1.0), onsets, active, vid))
                            if fire_L is not None:
                                tL.append(_list_score(Xf))
                            if ctx_c:
                                ctx_m[str(vid)] = np.stack([Xf[:, c_].any(1) for c_ in ctx_cols], 1)
                            if args.pr_gap_cases == "True":
                                try:
                                    gap_info(vid, Xf, onsets, active)
                                except Exception as e_:     # a diagnosis: never the run's end
                                    print(f"[Prim] gap_info FAILED ({vid}): {e_!r}", flush=True)
                            ec_ = event_counts(g, onsets, active, args.pr_episode_gap, args.pr_event_lead)
                            video_ev[vid]["T"] = list(ec_)
                            accT = [x + y for x, y in zip(accT, ec_)]
                            accU = [x + y for x, y in zip(accU, event_counts(u, onsets, active, args.pr_episode_gap,
                                                                              args.pr_event_lead))]
                            L_ = args.pr_event_lead
                            raw = np.logical_or.reduce([fires(r, "train", Xf, Bf) for r in rsR])      # unmasked
                            for o in onsets:
                                lo_ = max(0, o - 60)
                                tm_cases[(vid, int(o))] = {
                                    "det_T": bool(g[max(0, o - L_):max(0, o - MIN_LEAD)].any()),
                                    "alarm_T": [int(x) + lo_ for x in np.nonzero(g[lo_:min(len(g), o + 21)])[0]],
                                    "late_R": bool(not u[max(0, o - L_):max(0, o - MIN_LEAD)].any() and raw[o:min(len(Xf), o + L_)].any())}
                                cz = cause((vid, o))
                                czN[cz] += 1
                                dU, dT = bool(u[max(0, o - L_):max(0, o - MIN_LEAD)].any()), bool(g[max(0, o - L_):max(0, o - MIN_LEAD)].any())
                                czU[cz] += dU
                                czT[cz] += dT
                                if not dU and u[max(0, o - H):max(0, o - L_)].any():       # R only too early
                                    early += 1
                                    early_fixed += dT
                    ev = lambda a: {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                                    "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9)}
                    for c_ in onset_cases:
                        c_.update(tm_cases.get((c_["vid"], c_["onset"]), {}))
                    late = sum(v["late_R"] for v in tm_cases.values())
                    tmr["test"] = {"R": ev(accU), "timed": ev(accT), "early_only": early, "early_fixed": early_fixed,
                                   "late_only": late,
                                   "by_cause": {c: (czN[c], czU[c] / max(czN[c], 1), czT[c] / max(czN[c], 1))
                                                for c in czN}}
                    # the GBM at the timed alarms' FA/min
                    if gbm_scores:
                        target = tmr["test"]["timed"]["fa_per_min"]
                        allsc_ = np.concatenate([g_[0] for g_ in gbm_scores])
                        bg = None
                        for th2 in np.unique(np.quantile(allsc_, np.linspace(0.5, 0.9995, 80))):
                            acc, czg = [0, 0, 0, 0, 0], Counter()
                            for sc, o_, a_, vid, *_r in gbm_scores:
                                f_ = sc >= th2
                                acc = [x + y for x, y in zip(acc, event_counts(f_, o_, a_, args.pr_episode_gap,
                                                                                args.pr_event_lead))]
                                fa_ = f_ & ~a_
                                for o in o_:
                                    czg[cause((vid, o))] += bool(fa_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                            fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                            if fa <= target and (bg is None or acc[2] > bg[0][2]):
                                bg = (acc, czg)
                        if bg is not None:      # an upper bound for the GBM (threshold set on test)
                            tmr["test"]["gbm_test_thr"] = ev(bg[0])
                            tmr["test"]["gbm_cause_test_thr"] = {c: bg[1][c] / max(czN[c], 1) for c in czN}
                    # the fair comparison (2026-12-07, the user: everything fair): the GBM's threshold on val, the most
                    # val detections at val FA/min <= R + timing's val FA/min; per onset / video / cause from it
                    if gbm_scores and gval and faT_val is not None:
                        gall = np.concatenate([g_[0] for g_ in gval])
                        bgv = None
                        for th2 in np.unique(np.r_[np.quantile(gall, np.linspace(0.3, 0.9995, 120))]):
                            acc = [0, 0, 0, 0, 0]
                            for sc, o_, a_ in gval:
                                acc = [x + y for x, y in zip(acc, event_counts(sc >= th2, o_, a_, args.pr_episode_gap,
                                                                                args.pr_event_lead))]
                            fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                            if fa <= faT_val and (bgv is None or acc[2] > bgv[1]):
                                bgv = (float(th2), acc[2])
                        if bgv is not None:
                            thg = bgv[0]
                            acc, czg = [0, 0, 0, 0, 0], Counter()
                            gidx = {(c["vid"], c["onset"]): c for c in onset_cases}
                            for sc, o_, a_, vid, *_r in gbm_scores:
                                f_ = sc >= thg
                                ec_ = event_counts(f_, o_, a_, args.pr_episode_gap, args.pr_event_lead)
                                acc = [x + y for x, y in zip(acc, ec_)]
                                video_ev[vid]["gbm"] = list(ec_)
                                fa_ = f_ & ~a_
                                for o in o_:
                                    d_ = bool(fa_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                                    czg[cause((vid, o))] += d_
                                    c_ = gidx.get((vid, int(o)))
                                    if c_ is not None:
                                        c_["det_gbm"] = d_
                                        c_["gbm"] = [round(float(x), 3) for x in sc[c_["lo"]:min(len(sc), o + 21)]]
                                        c_["gbm_thr"] = thg
                            tmr["test"]["gbm"] = dict(ev(acc), theta=thg, val_target_fa=faT_val)
                            tmr["test"]["gbm_cause"] = {c: czg[c] / max(czN[c], 1) for c in czN}
                    if gval:            # (2026-12-23) ties among the GBM's top val scores bound how fine a strict
                        g_all_ = np.concatenate([g_[0] for g_ in gval])     # budget's threshold can be
                        top_ = np.sort(g_all_)[-max(1, len(g_all_) // 100):]
                        tmr["gbm_val_scores"] = {"frames": int(len(g_all_)), "unique": int(len(np.unique(g_all_))),
                                                 "top1pct": int(len(top_)), "top1pct_unique": int(len(np.unique(top_))),
                                                 "top1pct_max_tie": int(np.unique(top_, return_counts=True)[1].max())}
                    # fixed FA/min budgets (the paper protocol): thresholds of R + timing and of the GBM on val
                    tmr["budgets"] = timed_budgets(
                        [(np.where(a_, p_, -1.0), o_, ac_) for p_, a_, _u, o_, ac_ in vals], ttest,
                        gval, [(g_[0], g_[1], g_[2], g_[3]) for g_ in gbm_scores], args, cause=cause,
                        val_u=[(np.where(u_, 1.0, -1.0), o_, ac_) for _p, _a, u_, o_, ac_ in vals], test_u=ttest_u)
                    tmr["frame_ap"] = {"rules": frame_ap(ttest, args.pr_event_lead),
                                       "rules_R": frame_ap(ttest_u, args.pr_event_lead),
                                       "base": frame_ap(gbm_scores, args.pr_event_lead) if gbm_scores else None}
                    if fire_L is not None and len(vL) == len(vals) and len(tL) == len(ttest):
                        vS_ = [(np.where(a_, p_, -1.0), np.asarray(u_, bool), sl_, o_, ac_)
                               for (p_, a_, u_, o_, ac_), sl_ in zip(vals, vL)]
                        tS_ = [(sc_, su_[0] > 0, sl_, o_, ac_) for (sc_, o_, ac_, _v), su_, sl_ in zip(ttest, ttest_u, tL)]
                        tmr["budgets_list"] = list_budgets(vS_, tS_, args)
                        # (2026-12-23) the rules-only system (R alone or the list, no timing corrector): faithful by
                        # construction (C1); its accuracy is the price of faithfulness
                        tmr["budgets_list_pure"] = list_budgets(vS_, tS_, args, pure=True)
                        for r_ in tmr["budgets_list"] + tmr["budgets_list_pure"]:   # the list rules the row's cut admits
                            r_["n_list"] = int((prec_L >= r_["tau"]).sum()) if r_.get("tau") is not None else 0
                        # (2026-12-21) back here: commit 06a072a had moved it under the context audit (CTX=1 only)
                        tmr["frame_ap"]["rules_list"] = frame_ap(
                            [(np.where(sc_ >= 0, 1.0 + sc_, sl_), o_, ac_) for (sc_, o_, ac_, _v), sl_ in zip(ttest, tL)],
                            args.pr_event_lead)
                        tmr["frame_ap"]["rules_pure"] = frame_ap(       # R's alarms first, then the list score
                            [(np.where(su_[0] > 0, 2.0, sl_), o_, ac_)
                             for (_sc, o_, ac_, _v), su_, sl_ in zip(ttest, ttest_u, tL)], args.pr_event_lead)
                        if args.pr_faith == "True":
                            try:
                                tmr["faith"] = faith_diag(args, rsR, fires, tm, tm_feats, tm_cols, _list_score, fire_L,
                                                          prec_L, list_cl, rule_list, rule_text, gbm, gbm_cols, tmr,
                                                          paths, initargs, neg_src, names)
                            except Exception as e_:     # a diagnosis: never the run's end
                                import traceback
                                traceback.print_exc()
                                print(f"[Prim] faithfulness test FAILED: {e_!r}", flush=True)
                                tmr["faith"] = {"error": repr(e_)}
                        if args.pr_why:     # (2026-12-23) C2: do the explanations name the causing object (SUMO)
                            try:
                                tmr["why"] = why_diag(args, rsR, fires, _list_score, fire_L, prec_L, list_cl,
                                                      rule_list, rule_text, gbm, gbm_cols, tmr, paths, initargs,
                                                      neg_src, dataset, drop_ix)
                            except Exception as e_:     # a diagnosis: never the run's end
                                import traceback
                                traceback.print_exc()
                                print(f"[Prim] C2 why FAILED: {e_!r}", flush=True)
                                tmr["why"] = {"error": repr(e_)}
                        print(f"[Prim] R + timing + ranked list ({len(rule_list)} rules): frame AP "
                              f"{tmr['frame_ap']['rules_list']}; budgets " + "; ".join(
                                  f"{r_['budget']:g}: {r_['timed']['event_recall']:.2f} / {r_['timed']['fa_per_min']:.2f}"
                                  f" (theta {r_['theta']}, tau {r_['tau']})" for r_ in tmr["budgets_list"] if r_.get("timed")),
                              flush=True)
                    if args.pr_gap_cases == "True" and gap_:
                        try:
                            b1L = next((r_ for r_ in tmr.get("budgets_list") or [] if r_.get("budget") == 1.0), None)
                            b1G = next((r_ for r_ in tmr.get("budgets") or [] if r_.get("budget") == 1.0), None)
                            thG = ((b1G or {}).get("gbm_val") or {}).get("theta")
                            gsc_ = {str(g_[3]): g_[0] for g_ in gbm_scores}
                            oc_ix = {(str(c_["vid"]), int(c_["onset"])): c_ for c_ in onset_cases}
                            for k_, ((sc_, o_, ac_, v_), su_) in enumerate(zip(ttest, ttest_u)):
                                ac_ = np.asarray(ac_, bool)
                                fL = None
                                if b1L is not None and "theta" in b1L:
                                    th_, tau_ = b1L.get("theta"), b1L.get("tau")
                                    fL = (np.zeros(len(sc_), bool) if th_ in (None, "none") else su_[0] > 0 if th_ == "R"
                                          else sc_ >= th_)
                                    if tau_ is not None and k_ < len(tL):
                                        fL = fL | (tL[k_] >= tau_)
                                dL = (event_detail(fL, o_, ac_, args.pr_episode_gap, args.pr_event_lead)[0]
                                      if fL is not None else [None] * len(o_))
                                gs = gsc_.get(str(v_))
                                dG = (event_detail(gs >= thG, o_, ac_, args.pr_episode_gap, args.pr_event_lead)[0]
                                      if gs is not None and thG is not None else [None] * len(o_))
                                for o, a1, a2 in zip(o_, dL, dG):
                                    c_ = oc_ix.get((str(v_), int(o)))
                                    if c_ is not None:
                                        w0, w1 = max(0, o - 60), min(len(sc_), o + 21)
                                        fr_of = lambda f_: ([int(x) + w0 for x in np.nonzero((f_ & ~ac_)[w0:w1])[0]]
                                                            if f_ is not None else None)
                                        c_.update(alarm_list_b1=fr_of(fL),
                                                  alarm_gbm_b1=fr_of(gs >= thG if gs is not None and thG is not None
                                                                     else None))
                                        c_.update(gap_.get((str(v_), int(o)), {}), det_list_b1=a1, det_gbm_b1=a2,
                                                  b1_theta=(b1L or {}).get("theta"), b1_tau=(b1L or {}).get("tau"),
                                                  gbm_thr_b1=thG)
                            n_ = Counter((c_.get("det_list_b1"), c_.get("det_gbm_b1")) for c_ in onset_cases)
                            print(f"[Prim] gap cases at budget 1 (list, GBM): " + ", ".join(
                                f"{k}: {v}" for k, v in sorted(n_.items(), key=str)), flush=True)
                        except Exception as e_:     # a diagnosis: never the run's end
                            print(f"[Prim] gap cases FAILED: {e_!r}", flush=True)
                    if ctx_c and ctx_m:
                        try:
                            tmr["ctx_audit"] = ctx_audit(ctx_c, ctx_m, ttest, ttest_u, tL, tmr, gbm_scores, rsR,
                                                         rule_list, rule_text, prec_L, args)
                        except Exception as e_:     # a diagnosis: never the run's end
                            print(f"[Prim] context audit FAILED: {e_!r}", flush=True)
                    print(f"[Prim] frame AP (every test frame): R + timing {tmr['frame_ap']['rules']}, R alone "
                          f"{tmr['frame_ap']['rules_R']}, baseline {tmr['frame_ap']['base']}", flush=True)
                    if args.pr_cov_diag == "True":
                        try:
                            tmr["cov_diag"] = cov_diag(args, rsR, rule_list, sets.get("p1") or [], mined_all_, gbm,
                                                       gbm_cols, tmr.get("budgets") or [], paths, initargs, neg_src,
                                                       fires, rule_text)
                        except Exception as e_:     # a diagnosis: never the run's end
                            print(f"[Prim] coverage diagnosis FAILED: {e_!r}", flush=True)
                            tmr["cov_diag"] = {"error": repr(e_)}
            if args.pr_tm_rules == "True":         # the same features as binary atoms, rules instead of the GBM
                tmr["rules"] = timing_rules(args, rsR, tm_feats, tm_cols, names, initargs, neg_src, paths, cause,
                                            rule_text)
            tmr["time_s"] = time.time() - t_tm
            inv_rep["timing"] = tmr
            print(f"[Prim] timing corrector: {tmr.get('test', {}).get('timed')}; {tmr['time_s']:.0f} s", flush=True)
        # (2026-12-15) the fixed-budget rows also when R + timing gives none (R empty, the corrector not trained, no
        # corrector threshold within R's val FA/min): the GBM / Transformer at its val thresholds, and R alone if R is
        # not empty (before, the baseline's rows were lost: rpp_sc_rpav f0 rho100). Runs with rows are unchanged.
        tm_fb_ = inv_rep.get("timing") or {}
        if args.pr_timing == "True" and gbm is not None and gbm_scores and not tm_fb_.get("budgets"):
            rsR_fb = sets.get("R") or []
            reason_fb = ("R empty" if not rsR_fb else
                         "the timing corrector was not trained" if "val" not in tm_fb_ else
                         "no corrector threshold within R's val FA/min" if tm_fb_["val"].get("theta") is None else
                         "no R + timing budget rows")
            gval_fb, val_u_fb = [], []
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
                for _vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths.get("calib") or paths["val"]):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    gval_fb.append((gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1], onsets, active))
                    if rsR_fb:
                        u_ = np.logical_or.reduce([fires(r, "val", Xf, Bf) for r in rsR_fb]) & ~active
                        val_u_fb.append((np.where(u_, 1.0, -1.0), onsets, active))
            tm_fb_.update(r_empty=not rsR_fb, reason=reason_fb, budgets=timed_budgets(
                [], [], gval_fb, [(g_[0], g_[1], g_[2], g_[3]) for g_ in gbm_scores], args, cause=cause,
                val_u=val_u_fb or None,
                test_u=[(np.where(u_, 1.0, -1.0), o_, a_, v_) for u_, o_, a_, v_ in r_test_u] if val_u_fb else None))
            r_fb_ = [(np.where(u_, 1.0, -1.0), o_, a_) for u_, o_, a_, _v in r_test_u] if rsR_fb else []
            tm_fb_["frame_ap"] = {"rules": frame_ap(r_fb_, args.pr_event_lead) if r_fb_ else None,
                                  "rules_R": frame_ap(r_fb_, args.pr_event_lead) if r_fb_ else None,
                                  "base": frame_ap(gbm_scores, args.pr_event_lead)}
            inv_rep["timing"] = tm_fb_
            f_fb = lambda d: f"{d['event_recall']:.2f} / {d['fa_per_min']:.2f}" if d else "-"
            print(f"[Prim] fixed budgets without R + timing ({reason_fb}): " + "; ".join(
                f"{row['budget']:g}: R {f_fb(row.get('timed'))}, GBM {f_fb(row.get('gbm_val'))}"
                for row in tm_fb_["budgets"]), flush=True)
        # (2026-12-11, V1g) R and the GBM on the do-pair arms: "__ped0" = the intervened entity gone (or, --do_target
        # cause, the cause off), "__ped1" = present. A rule bound to the distractor entity loses its alarms when the
        # entity is gone, although the cause is unchanged - a shift the flipped test does not make. The same rules,
        # the GBM at its val thresholds of the fixed budgets; every pair of --pr_int (not only the k used to learn).
        do_src = args.pr_do_eval_from or args.pr_int         # --pr_do_eval_from: evaluation only, not learned from
        do_on = args.pr_do_eval == "True" or (args.pr_do_eval == "auto" and bool(do_src))
        if do_on and do_src and sets.get("R"):
            t_de = time.time()
            ds_e = Path(config.synthetic_dataset_path(args.machine, do_src))
            order_e = json.loads((ds_e / "meta" / "do_split.json").read_text())["splits"]["int"]
            pairs_e = list(dict.fromkeys(re.sub(r"__ped[01]$", "", v) for v in order_e))[:args.pr_do_eval_max or None]
            if truth is not None and truth.get("world_dir"):       # the workers read each video's world from its dataset
                tenv_e = json.loads(os.environ.get("PR_TRUTH_ENVS") or "{}")
                tenv_e.setdefault(str(dataset), {k: truth[k] for k in ("world_dir", "dataset", "cache_dir")})
                cd_e = Path(truth["cache_dir"]).parent / f"int_{do_src}"
                cd_e.mkdir(parents=True, exist_ok=True)
                tenv_e.setdefault(str(ds_e), {"world_dir": str(ds_e / "meta" / "world"), "dataset": str(ds_e),
                                              "cache_dir": str(cd_e)})
                os.environ["PR_TRUTH_ENVS"] = json.dumps(tenv_e)
            # (2026-12-15) the rows from inv_rep, not tmr: also the rows written without the corrector
            g_ths = [(row["budget"], row["gbm_val"]["theta"])
                     for row in ((inv_rep.get("timing") or {}).get("budgets") or [])
                     if (row.get("gbm_val") or {}).get("theta") is not None] if args.pr_timing == "True" and \
                sets.get("R") else []
            do_ev = {arm: {"videos": 0, "R": [0] * 5, "gbm": {B: [0] * 5 for B, _t in g_ths},
                           "R_by_src_cause": {}} for arm in ("ped1", "ped0")}
            src_c = {}
            try:
                dp_ = json.loads((ds_e / "meta" / "do_pairs.json").read_text())
                src_c = {v: bool(r_.get("cause")) for v, r_ in dp_.get("pairs", {}).items()}
                do_target = dp_.get("target", "distractor")
            except (OSError, ValueError):
                do_target = "distractor"
            paths_e = [str(ds_e / "gt" / f"{p_}__ped{a_}_gt.json") for p_ in pairs_e for a_ in (1, 0)
                       if (ds_e / "gt" / f"{p_}__ped{a_}_gt.json").exists()]
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex_e:
                for vid, Xf, Bf, onsets, active in fmap(ex_e, process_full, paths_e):
                    Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                    arm = "ped0" if vid.endswith("__ped0") else "ped1"
                    d_ = do_ev[arm]
                    d_["videos"] += 1
                    fs = [fires(r, "test", Xf, Bf) for r in sets["R"]]
                    u = np.logical_or.reduce(fs) if fs else np.zeros(len(Xf), bool)
                    c_ = event_counts(u, onsets, active, args.pr_episode_gap, args.pr_event_lead)
                    d_["R"] = [x + y for x, y in zip(d_["R"], c_)]
                    k_ = str(src_c.get(re.sub(r"__ped[01]$", "", vid)))
                    d_["R_by_src_cause"][k_] = [x + y for x, y in zip(d_["R_by_src_cause"].get(k_, [0] * 5), c_)]
                    if gbm is not None and g_ths:
                        sc_ = gbm.predict_proba(Xf[:, gbm_cols].astype(np.uint8))[:, 1]
                        for B, th in g_ths:
                            d_["gbm"][B] = [x + y for x, y in zip(d_["gbm"][B], event_counts(
                                sc_ >= th, onsets, active, args.pr_episode_gap, args.pr_event_lead))]
            ev3 = lambda a: {"precision": a[0] / max(a[0] + a[1], 1), "recall": a[2] / max(a[3], 1),
                             "fa_per_min": a[1] / max(a[4] / FPS / 60, 1e-9), "onsets": a[3], "detected": a[2]}
            inv_rep["do_eval"] = {"dataset": do_src, "target": do_target, "learned_from": bool(args.pr_int), "pairs": len(pairs_e),
                                  "time_s": time.time() - t_de,
                                  "arms": {arm: {"videos": d_["videos"], "R": ev3(d_["R"]),
                                                 "R_by_src_cause": {k: ev3(v) for k, v in d_["R_by_src_cause"].items()},
                                                 "gbm": {str(B): ev3(v) for B, v in d_["gbm"].items()}}
                                           for arm, d_ in do_ev.items()}}
            print(f"[Prim] do-arm evaluation ({do_src}, {len(pairs_e)} pairs): " + "; ".join(
                f"{arm} R P {a['R']['precision']:.3f} / R {a['R']['recall']:.3f} / FA {a['R']['fa_per_min']:.2f}"
                for arm, a in inv_rep["do_eval"]["arms"].items()), flush=True)
        # scorecards (2026-12-06): integer points over a few literals (R's alarm one of them), alarm at a threshold
        if args.pr_scorecard == "True" and sets.get("R"):
            t_sc = time.time()
            rsR_ = sets["R"]

            def r_col(s_, X=None, B=None):
                fs = [fires(r, s_, X, B) for r in rsR_]
                return np.logical_or.reduce(fs)
            Xtr_, ytr_ = data["train"]["X"], yv["train"]
            dif_ = np.abs(Xtr_[ytr_].mean(0) - Xtr_[~ytr_].mean(0))
            learned_ = np.array([learned(a) for a in range(Xtr_.shape[1])])
            dif_[learned_] = -1                      # a concept-model literal never alone; keep them out of the cards
            cols_ = np.argsort(-dif_)[:args.pr_sc_pool]
            Ftr = np.concatenate([Xtr_[:, cols_], r_col("train")[:, None]], axis=1)
            fnames = [names[c] for c in cols_] + ["R alarms (rule set R)"]
            cards = {}
            for M in SC_SIZES:
                cards[M] = fit_card(Ftr, ytr_, np.where(ytr_, 1.0, w), M, args.pr_sc_points)
                print(f"[Prim] scorecard {M}: " + ", ".join(f"{p_:+d} {fnames[j]}" for j, p_ in zip(*cards[M])),
                      flush=True)
            del Ftr
            per_ = {"val": [], "test": []}
            with ProcessPoolExecutor(args.pr_workers, initializer=_init, initargs=initargs) as ex:
                for s_ in ("val", "test"):
                    for vid, Xf, Bf, onsets, active in fmap(ex, process_full, paths[s_]):
                        Xf = np.concatenate([Xf, ~Xf[:, neg_src]], axis=1)
                        u_ = r_col(s_, Xf, Bf)
                        Ff = np.concatenate([Xf[:, cols_], u_[:, None]], axis=1)
                        scs = {M: (Ff[:, sel].astype(np.int32) @ pts if len(sel) else np.zeros(len(Xf), np.int32))
                               for M, (sel, pts) in cards.items()}
                        per_[s_].append((vid, scs, u_, onsets, active))

            def acc_of(lst, f_of):
                acc = [0, 0, 0, 0, 0]
                for vid, scs, u_, onsets, active in lst:
                    acc = [x + y for x, y in zip(acc, event_counts(f_of(scs, u_), onsets, active, args.pr_episode_gap,
                                                                    args.pr_event_lead))]
                return acc
            fa_ = lambda a: a[1] / max(a[4] / FPS / 60, 1e-9)
            ev_ = lambda a: {"event_precision": a[0] / max(a[0] + a[1], 1), "event_recall": a[2] / max(a[3], 1),
                             "fa_per_min": fa_(a)}
            accRv = acc_of(per_["val"], lambda scs, u_: u_)
            sc_rep = {"R_val": ev_(accRv), "R_test": ev_(acc_of(per_["test"], lambda scs, u_: u_)), "cards": {}}
            for M, (sel, pts) in cards.items():
                vals_ = np.unique(np.concatenate([v[1][M] for v in per_["val"]])) if per_["val"] else []
                best_ = None
                for th in vals_:
                    a = acc_of(per_["val"], lambda scs, u_, M=M, th=th: scs[M] >= th)
                    if fa_(a) <= fa_(accRv) and (best_ is None or (a[2], -a[1]) > (best_[1][2], -best_[1][1])):
                        best_ = (int(th), a)
                if best_ is None:
                    continue
                th = best_[0]
                at = [0, 0, 0, 0, 0]
                czn, czd = Counter(), Counter()
                for vid, scs, u_, onsets, active in per_["test"]:
                    f_ = scs[M] >= th
                    at = [x + y for x, y in zip(at, event_counts(f_, onsets, active, args.pr_episode_gap,
                                                                  args.pr_event_lead))]
                    for o in onsets:
                        czn[cause((vid, o))] += 1
                        czd[cause((vid, o))] += bool((f_ & ~active)[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
                gb_ = None
                if gbm_scores:                     # the GBM at the card's test FA/min
                    allsc_ = np.concatenate([g_[0] for g_ in gbm_scores])
                    for th2 in np.unique(np.quantile(allsc_, np.linspace(0.5, 0.9995, 80))):
                        a2 = [0, 0, 0, 0, 0]
                        for sc2, o_, a_, *_r in gbm_scores:
                            a2 = [x + y for x, y in zip(a2, event_counts(sc2 >= th2, o_, a_, args.pr_episode_gap,
                                                                          args.pr_event_lead))]
                        if fa_(a2) <= fa_(at) and (gb_ is None or a2[2] > gb_[2]):
                            gb_ = a2
                sc_rep["cards"][M] = {"items": [[int(p_), fnames[j]] for j, p_ in zip(sel, pts)], "threshold": th,
                                      "val": ev_(best_[1]), "test": ev_(at), "gbm": ev_(gb_) if gb_ else None,
                                      "by_cause": {c: (czn[c], czd[c] / max(czn[c], 1)) for c in czn}}
                print(f"[Prim] scorecard {M} (>= {th}): test {ev_(at)}; GBM {ev_(gb_) if gb_ else None}", flush=True)
            sc_rep["time_s"] = time.time() - t_sc
            inv_rep["scorecards"] = sc_rep
        # the budgets: the largest prefix within each budget; the GBM's best threshold within it
        n_cz = bud.get("n_cz", Counter())
        btab = {}
        for B in BUDGETS:
            row = {}
            for key in ("p1", "R"):
                b_ = bud[key]
                best = None
                for k in b_["ks"]:
                    tp_, fp_, det_, non_, risk_ = b_["acc"][k]
                    fa = fp_ / max(risk_ / FPS / 60, 1e-9)
                    if fa <= B and (best is None or det_ > best["det"]):
                        best = {"k": k, "det": det_, "recall": det_ / max(non_, 1),
                                "precision": tp_ / max(tp_ + fp_, 1), "fa": fa,
                                "cz": {c: b_["cz"][k][c] / max(n_cz[c], 1) for c in TARGET_CAUSES}}
                row[key] = best
            if gbm_scores:
                allsc_ = np.concatenate([g[0] for g in gbm_scores])
                bestg = None
                for th in np.unique(np.quantile(allsc_, np.linspace(0.5, 0.9995, 60))):
                    acc_, czc = [0, 0, 0, 0, 0], Counter()
                    for sc, o_, a_, vid, *_r in gbm_scores:
                        f_ = sc >= th
                        acc_ = [x + y for x, y in zip(acc_, event_counts(f_, o_, a_, args.pr_episode_gap,
                                                                         args.pr_event_lead))]
                        fa_ = f_ & ~a_
                        for o in o_:
                            if fa_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any():
                                czc[cause((vid, o))] += 1
                    fa = acc_[1] / max(acc_[4] / FPS / 60, 1e-9)
                    if fa <= B and (bestg is None or acc_[2] > bestg["det"]):
                        bestg = {"det": acc_[2], "recall": acc_[2] / max(acc_[3], 1),
                                 "precision": acc_[0] / max(acc_[0] + acc_[1], 1), "fa": fa,
                                 "cz": {c: czc[c] / max(n_cz[c], 1) for c in TARGET_CAUSES}}
                row["gbm"] = bestg
            btab[B] = row
        inv_rep["budgets"] = btab
        # other models (AtomFormer, rule-lab rules; 2026-12-07 fair): no offset and no threshold tuned on test - the
        # scores as exported (the AtomFormer's target is an onset within 2 s, the detection window); per target FA/min
        # (each budget, and R + timing's val FA/min) the threshold by 2-fold cross-fit over the test videos (chosen on
        # one half at FA/min <= target, applied to the other), as alarm_eval does it
        ext_rep = {}

        def _pick(arr_, target):
            best = None
            allv_ = np.concatenate([a[0] for a in arr_]) if arr_ else np.zeros(0)
            if not len(allv_):
                return None
            for th in np.unique(np.quantile(allv_, np.linspace(0.3, 0.9995, 80))):
                acc = [0, 0, 0, 0, 0]
                for sc, o_, a_, _vid in arr_:
                    acc = [x + y for x, y in zip(acc, event_counts(sc >= th, o_, a_, args.pr_episode_gap,
                                                                    args.pr_event_lead))]
                fa = acc[1] / max(acc[4] / FPS / 60, 1e-9)
                if fa <= target and (best is None or acc[2] > best[1]):
                    best = (float(th), acc[2])
            return best

        def _crossfit(arr_, target):
            halves = [arr_[0::2], arr_[1::2]]
            acc, czc, czn = [0, 0, 0, 0, 0], Counter(), Counter()
            for k in (0, 1):
                b_ = _pick(halves[1 - k], target)
                if b_ is None:
                    return None
                for sc, o_, a_, vid in halves[k]:
                    f_ = sc >= b_[0]
                    acc = [x + y for x, y in zip(acc, event_counts(f_, o_, a_, args.pr_episode_gap,
                                                                    args.pr_event_lead))]
                    fa_ = f_ & ~a_
                    for o in o_:
                        czn[cause((vid, o))] += 1
                        czc[cause((vid, o))] += bool(fa_[max(0, o - args.pr_event_lead):max(0, o - MIN_LEAD)].any())
            return {"det": acc[2], "event_precision": acc[0] / max(acc[0] + acc[1], 1),
                    "event_recall": acc[2] / max(acc[3], 1), "fa_per_min": acc[1] / max(acc[4] / FPS / 60, 1e-9),
                    "by_cause": {c: czc[c] / max(czn[c], 1) for c in czn}}
        for m, lst in ext_scores.items():
            arr = [(np.array([fr.get(k, 0.0) for k in range(T)]), o_, a_, vid) for vid, T, fr, o_, a_ in lst]
            if not arr:
                continue
            ys, ss = [], []
            for (sc, o_, a_, _vid), (_v, T, *_r) in zip(arr, lst):
                y_ = np.zeros(T, bool)
                for o in o_:
                    y_[max(0, o - LEAD0 - WINDOW):max(0, o - LEAD0)] = True
                ys.append(y_[~a_]); ss.append(sc[~a_])
            yy, sv = np.concatenate(ys), np.concatenate(ss)
            from sklearn.metrics import average_precision_score as _ap
            res = {"offset": 0, "frame_ap": float(_ap(yy, sv)) if yy.any() and (~yy).any() else None,
                   "videos_with_scores": sum(1 for *_x, fr, _o, _a in lst if fr), "thresholds": "2-fold cross-fit"}
            targets = {f"budget {B:g}": B for B in BUDGETS}
            fv_ = (inv_rep.get("timing", {}).get("val") or {}).get("fa")
            if fv_ is not None:
                targets["R+timing"] = fv_
            for tname, target in targets.items():
                res[tname] = _crossfit(arr, target)
            ext_rep[m] = res
        inv_rep["ext"] = ext_rep

        # (2026-12-16, the user: if a literal misses its cut, how likely is the event still; do the other literals
        # raise it?) A diagnosis of R (no effect on any result), on the train and val rows (frames; negative rows
        # weigh w): per rule the truth table of its literals (every pattern: positive rows, negative rows, precision,
        # onsets), the threshold profile of each literal with a ladder (the other literals true; per cut, loosest
        # first: precision of "beyond the cut" and of the band up to the next stricter cut - bands only for current
        # states, whose cuts nest; an event window "@[a-b)" does not), and the phi correlation of R's atoms with each
        # other and with the head (train rows, unweighted).
        def _rule_diag():
            sib_ = refine_siblings(names, len(names))
            prec_ = lambda pc, nc: round(pc / max(pc + w * nc, 1e-9), 4)

            def cut_of(a):
                return float(CUT_RE.match(names[a]).group(4))
            out_ = []
            for r in sets.get("R") or []:
                lits_ = [r["core"]] + list(r["ev"])
                if len(lits_) > 6:
                    continue
                rec = {"rule": rule_text(r), "form": r.get("form"), "theta": r.get("theta"),
                       "literals": [lit_name(l) for l in lits_], "table": {}, "profile": {}}
                for s in ("train", "val"):
                    C = np.stack([np.asarray(lit_col(s, l), bool) for l in lits_], 1)
                    y = yv[s]
                    code = (C.astype(np.int64) << np.arange(C.shape[1])).sum(1)
                    rows_ = []
                    for pat in range(2 ** C.shape[1]):
                        m = code == pat
                        pc, nc = int((m & y).sum()), int((m & ~y).sum())
                        rows_.append({"pattern": "".join("1" if pat >> k & 1 else "0" for k in range(C.shape[1])),
                                      "pos": pc, "neg": nc, "prec": prec_(pc, nc),
                                      "onsets": int(len(np.unique(oix[s][m & y])))})
                    rec["table"][s] = rows_
                    prof = []
                    for k, l in enumerate(lits_):
                        if l[0] != "x" or l[1] not in sib_:
                            continue
                        nm_ = names[l[1]]
                        mt_ = CUT_RE.match(nm_)
                        others = C[:, [j for j in range(C.shape[1]) if j != k]].all(1) if C.shape[1] > 1 \
                            else np.ones(len(C), bool)
                        loose_up = (mt_.group(3) != "<") != nm_.startswith("!")    # a larger cut is stricter
                        sibs = sorted(sib_[l[1]].tolist(), key=cut_of, reverse=not loose_up)
                        nested = mt_.group(5) is None
                        cum = []
                        for a in sibs:
                            col = np.asarray(data[s]["X"][:, a], bool) & others
                            cum.append((int((col & y).sum()), int((col & ~y).sum()), a))
                        cuts_ = []
                        for j, (pc, nc, a) in enumerate(cum):
                            pn, nn = cum[j + 1][:2] if j + 1 < len(cum) else (0, 0)
                            cuts_.append({"cut": mt_.group(4) if a == l[1] else CUT_RE.match(names[a]).group(4),
                                          "current": a == l[1], "pos": pc, "neg": nc, "prec": prec_(pc, nc),
                                          "band_pos": pc - pn if nested else None,
                                          "band_neg": nc - nn if nested else None,
                                          "band_prec": prec_(pc - pn, nc - nn) if nested else None})
                        miss = others & ~np.asarray(data[s]["X"][:, sibs[0]], bool)      # not even the loosest cut
                        prof.append({"literal": nm_, "nested": nested, "cuts": cuts_,
                                     "others_true": {"pos": int((others & y).sum()), "neg": int((others & ~y).sum()),
                                                     "prec": prec_(int((others & y).sum()), int((others & ~y).sum()))},
                                     "below_loosest": {"pos": int((miss & y).sum()), "neg": int((miss & ~y).sum()),
                                                       "prec": prec_(int((miss & y).sum()), int((miss & ~y).sum()))}})
                    rec["profile"][s] = prof
                out_.append(rec)
            at_ = sorted({l[1] for r in sets.get("R") or [] for l in [r["core"]] + list(r["ev"]) if l[0] == "x"})[:40]
            phi_ = []
            if at_:
                M_ = np.concatenate([np.asarray(data["train"]["X"][:, at_], np.float32),
                                     yv["train"][:, None].astype(np.float32)], 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    phi_ = np.round(np.nan_to_num(np.corrcoef(M_, rowvar=False)), 3).tolist()
            return {"rules": out_, "phi_atoms": [names[a] for a in at_] + ["HEAD"], "phi": phi_}
        try:
            inv_rep["rule_diag"] = _rule_diag()
        except Exception as e_:         # a diagnosis never stops a run
            print(f"[Prim] rule diagnosis failed: {type(e_).__name__}: {e_}", flush=True)
            inv_rep["rule_diag"] = None
        inv_rep["texts"] = {nm_: [rule_text(r) for r in sets[nm_]] for nm_ in ("A", "B", "M", "R")}
        try:                    # (2026-12-22, real to sim) R and the ranked list as atom names (--pr_apply_from)
            def _lit_atoms(l):
                return [names[l[1]]] if l[0] == "x" else [names[a] for a in l[1]] if l[0] == "m" else None

            def _exp(r):
                return {"form": r.get("form"), "theta": r.get("theta"),
                        "w": [float(x) for x in r["w"]] if r.get("w") is not None else None,
                        "lits": [_lit_atoms(l) for l in [r["core"]] + list(r["ev"])]}
            inv_rep["rules_export"] = {
                "R": [_exp(r) for r in sets.get("R") or []],
                "list": [dict(_exp(r_), p=float(p_), cluster=int(c_) if len(list_cl) == len(rule_list) else None)
                         for k_, ((r_, p_), c_) in enumerate(zip(rule_list, list(list_cl) + [None] * len(rule_list)))]}
        except Exception as e_:         # an export never stops a run
            print(f"[Prim] rules export failed: {type(e_).__name__}: {e_}", flush=True)
        inv_rep["rules"] = {nm_: sets[nm_] for nm_ in ("A", "B", "R")}
        if ah is not None:          # the agent rules for a cascade (--pr_cascade of an ego run): rule set R by atom names
            def lit_spec(l):
                return ["x", [names[l[1]]]] if l[0] == "x" else ["m", [names[a] for a in l[1]]]
            spec_rules = [{"form": r["form"], "core": lit_spec(r["core"]), "ev": [lit_spec(l) for l in r["ev"]],
                           "theta": float(r["theta"]), "w": [float(x) for x in r.get("w", [])] or None}
                          for r in sets["R"] if all(l[0] != "b" for l in [r["core"]] + list(r["ev"]))]
            inv_rep["cascade_spec"] = {"head": args.pr_head, "vocab": vocab, "ego_labels": ego_labels, "names": names,
                                       "geo_cuts": {k: list(globals()[k]) for k in GEO_Q},
                                       "bk": bool(bk), "bk_cuts": (truth or {}).get("bk_cuts"),
                                       "abk_cuts": (truth or {}).get("abk_cuts"), "window": WINDOW,
                                       "rules": spec_rules, "dropped_bound": len(sets["R"]) - len(spec_rules),
                                       "R_test": {k: inv_rep["R"].get(k) for k in ("event_precision", "event_recall",
                                                                                   "fa_per_min")}}
        inv_rep["clusters"] = (len(big), len(small))
        inv_rep["bound"] = len(bound_req)
        inv_rep["merged"] = n_merged
        for nm_ in ("p1", "M", "A", "B", "R"):
            r_ = inv_rep[nm_]
            print(f"[Prim] {nm_}: {r_['n']} rules; frame P {r_['frame_precision']:.3f} R {r_['frame_recall']:.3f}; "
                  f"event P {r_['event_precision']:.3f} R {r_['event_recall']:.3f} FA/min {r_['fa_per_min']:.2f}")
        if inv_rep["gbm"]:
            g_ = inv_rep["gbm"]
            print(f"[Prim] GBM at FA/min <= A's: event P {g_['event_precision']:.3f} R {g_['event_recall']:.3f} "
                  f"FA/min {g_['fa_per_min']:.2f}")
    t_inv = time.time() - t_inv
    # atoms used by the kept rules
    use, use_on = Counter(), Counter()
    kind = lambda n: re.sub(r"(>=|[<>])[0-9.]+$", "", n.lstrip("!").split("@")[0])
    for j, i in enumerate(kept):
        for a in rules[i]:
            use[names[a]] += 1
            use_on[names[a]] += int(xcov[j].sum())
    kinds = Counter()
    for n, c in use.items():
        kinds[kind(n)] += c
    t_all = time.time() - t0
    # report
    f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
    ref = {"sumo_ped_l0s": "0.55 (best hand-made iteration: onset)", "sumo_ped_l1": "0.59 (base / onset+geosize / bp onsets)"}
    md = [f"# Rules over primitive predicates {VERSION} ({args.exp}, head {args.pr_head})", "",
          *([f"Tag: {args.pr_tag}", ""] if args.pr_tag else []),          # (2026-12-15) --pr_tag
          f"Atoms: {len(names)} ({len(neg_of)} negations) from the primitives; label vocabulary {vocab}.", "",
          *([f"Same-agent bound atoms (--pr_bind): pass 1 {bind_rep['pass1_candidates']} candidates "
             f"({bind_rep['pass1_search_s']:.0f} s); {bind_rep['requested']} bound atoms ({bind_rep['pairs']} pairs, "
             f"the rest with a descriptor or 3 literals; {bind_rep.get('holding_train', 0)} hold on a train row); atoms "
             f"{bind_rep['atoms_before']} -> {bind_rep.get('atoms_after', bind_rep['atoms_before'])}; pass 2 "
             f"{bind_rep.get('pass2_candidates')} candidates ({bind_rep.get('pass2_search_s', 0):.0f} s), "
             f"{bind_rep.get('pass2_bound_candidates')} with a bound atom; {bind_rep.get('diagnosis_only', 0)} bound "
             f"atoms of the hypotheses (diagnosis only, not searched). "
             f"Examples: " + ", ".join(f"`{x}`" for x in bind_rep.get("examples", [])[:6]), ""] if bind_rep else []),
          (f"**Agent head** ({ah[0]}, label {ah[1]}): one row per (target agent, frame); scene atoms + the agent's own "
           f"`self:` atoms" + (" (scene atoms over the other agents only)" if SCENE_OTHERS else " (scene atoms include the target)") + (" + its background knowledge `abk:` (SUMO truth, tier C)" if abk_on else "")
           + f"; onsets after >= {AGENT_SEEN} visible frames; events per agent track, FA/min per agent-minute of "
           f"visible time." if ah is not None else "Ego head.")
          + (f" An alarm episode counts for an onset only if it began at most {MAX_EARLY / FPS:g} s before it "
             f"(--pr_max_early)." if MAX_EARLY else ""
          + (f" **Counterexamples (--pr_counterex): {cx_info['kept']} of {cx_info['available']} decorrelated videos "
             f"kept (train {cx_info['kept_train']}, val {cx_info['kept_val']}; seed {cx_info['seed']}); effective "
             f"train rho {cx_info['rho_eff']:.3f}.**"
             if cx_info else ""))
          + (f" An alarm detects an onset only if it comes >= {MIN_LEAD / FPS:g} s before it (--pr_min_lead; the "
             f"last {MIN_LEAD / FPS:g} s before an onset are ignored)." if MIN_LEAD else ""), "",
          (f"Extra atoms (p4, concept_lag {args.pr_extra}): {len(extra['atoms'])} windowed scene / concept quantities "
           f"(cl: box quantities, cn: concept-model counts / probabilities; rules of cn: atoms only dropped: {n_cn})."
           if extra else "Extra atoms: none."), "",
         (f"Dropped atoms (--pr_drop_atoms `{args.pr_drop_atoms}`): {len(drop_ix)}, never used by the rules or the "
          f"baseline, e.g. {', '.join('`' + names[i] + '`' for i in drop_ix[:8])}." if drop_ix else ""), "",
          (f"Invented predicates (concept_loop {args.pr_inv}): " + "; ".join(
              f"`{pd['name']}` = OR of {len(pd['rules'])} rules (concept {pd.get('concept', '-')})" for pd in inv)
           if inv else "Invented predicates: none."), "",
          (f"Learned agent concepts (agent_concepts {args.pr_agent_concepts}, labels): "
           + ", ".join(f"{it['group']}:{it['label']}" for it in ac["labels"])
           + f"; kept rules with one: {sum(any(':c:' in names[a] for a in rules[i]) for i in kept)} of {len(kept)}."
           if ac else ""), "",
          (f"Background knowledge (traffic law, navigation, odometry; grounded by SUMO truth): {len(BKN)} atoms; cuts "
           f"(train quantiles): " + "; ".join(f"{q} {truth['bk_cuts'].get(q)}" for q, _s in BK_QUANT)
           + f"; kept rules with a bk: atom: "
           f"{sum(any(names[a].startswith('bk:') for a in rules[i]) for i in kept)} of {len(kept)}." if bk else ""), "",
          (f"Truth concepts (UPPER-BOUND ANALYSIS, tier C, not a learned predicate): {len(truth['cands'])} `wq:` atoms "
           f"= SUMO world quantities of the ego x deciles; kept rules with a wq: atom: "
           f"{sum(any(names[a].startswith('wq:') for a in rules[i]) for i in kept)} of {len(kept)}."
           if truth and truth["cands"] else ""), "",
          f"Rows: train {len(data['train']['X'])}, val {len(data['val']['X'])}, test {len(data['test']['X'])}; onsets "
          f"with rows train {len(bits['train'].onsets)}, val {len(vb.onsets)}, test {len(tb.onsets)}. Time: extraction "
          f"{t_ex:.0f} s, search {t_se:.0f} s, total {t_all:.0f} s.", "",
          f"Candidates {len(rules)}; pass val (precision >= {args.pr_min_prec}, >= {args.pr_min_val_onsets} onsets) "
          f"{int(ok.sum())}; kept {len(kept)}.", "",
          "## Test", "",
          f"Kept rules together: precision {f3(prec_rules)}, onset recall {f3(float(covered.mean()) if len(covered) else float('nan'))}; "
          f"AP of the rule score {f3(ap_rules)} vs "
          + ("gradient-boosted model" if args.pr_baseline_model == "hgb" else
             "**the Transformer baseline (--pr_baseline_model former; in every 'GBM' column of this report)**")
          + f" on all atoms {f3(ap_gbm)}"
          + (f" (GBM baseline --pr_gbm_int {args.pr_gbm_int}: {gbm_int_info['int_rows']} do-pair rows, "
             f"{gbm_int_info['int_weight']:.3f} of the weight, {gbm_int_info['banned']} banned atoms removed)"
             if args.pr_gbm_int != "none" else "") + ".", "",
          f"Explained share of the test onsets by cause (hand-made predicates, best overall: {ref.get(args.exp, '-')}):", "",
          "| cause | test onsets | explained |", "|---|---|---|"]
    md += [f"| {c} | {n} | {k / n:.2f} ({k}) |" for c, (n, k) in sorted(by_cause.items(), key=lambda x: -x[1][0])]
    md += [f"| **all** | {len(covered)} | {covered.mean() if len(covered) else 0:.2f} ({int(covered.sum())}) |", "",
           ]
    if inv_rep:
        g_ = inv_rep.get("gbm")
        md += ["## Predicate invention: fewer rules, same precision", "",
               f"M = the kept rules with their atom families merged (literals that differ only in cut / window -> one "
               f"OR literal, {inv_rep['merged']} merged groups); {inv_rep['clusters'][0]} clusters of M by train onsets "
               f"(+{inv_rep['clusters'][1]} small ones carried); per cluster up to {args.pr_rules_per_cluster} rules "
               f"core & invented predicate (train precision >= {args.pr_target_prec}, <= {args.pr_evidence} evidence "
               f"literals, {inv_rep['bound']} cores with bound atoms: the same agent) or the cluster's best rule. "
               f"A = at least m of k; B = sparse weighted threshold. Every set: val precision >= {args.pr_min_prec}, "
               f">= {args.pr_min_val_onsets} val onsets, "
               + (f"significantly above the base rate (binomial, Benjamini-Hochberg q {args.pr_fdr}; a later single check "
                  f"p < {args.pr_alpha1}). " if args.pr_keep_test == "binom" else
                  f"Wilson lower bound over the val onsets >= {args.pr_min_lb}. ")
               + 
               f"Time {t_inv:.0f} s.", ""]
        hq_ = inv_rep.get("precise")
        if hq_:
            md += [f"Precision-first R (--pr_r_mode precise): kept rules with val event precision >= {hq_['prec']:g} that "
                   f"detect onsets in >= {hq_['videos']} val videos: {hq_['eligible']} of {hq_['candidates']}; their "
                   f"union (the ceiling at this precision): val recall {hq_['ceiling'][0]:.3f}, precision "
                   f"{hq_['ceiling'][1]:.3f}, FA/min {hq_['ceiling'][2]:.2f}. Greedy cover (each increment keeps the "
                   f"union >= {hq_['prec']:g}, <= {hq_['max']} rules): {hq_['selected']} rules, {hq_['merged']} merged "
                   f"away -> R {hq_['R']}: val recall {hq_['R_val'][0]:.3f}, precision {hq_['R_val'][1]:.3f}, FA/min "
                   f"{hq_['R_val'][2]:.2f}."
                   + (" hp chosen on val (--pr_hp_select): " + "; ".join(
                       f"{x['hp']:g}: R {x['R']}, val recall {x['val_recall']:.3f} x precision {x['val_precision']:.3f} "
                       f"(FA/min {x['val_fa_min']:.2f}, F {x['score']:.3f})" for x in hq_["hp_select"]) + f" -> {hq_['hp_chosen']:g}."
                      if hq_.get("hp_select") else ""), "",
                   "| chosen rule (in order) | val event precision | val onsets | videos |", "|---|---|---|---|"] + [
                f"| {r_['rule']} | {r_['val_precision']:.2f} | {r_['val_onsets']} | {r_['videos']} |"
                for r_ in hq_["rules"]] + [""]
        wf_ = inv_rep.get("window_fix")
        if wf_ is not None:
            va_ = wf_.get("val_after") or {}
            md += [f"Window fix (--pr_window_fix): {wf_['candidates']} supplementary rules from R's window mismatches on "
                   f"train (one literal's state holds, its duration outside the rule's window), {wf_.get('eligible', 0)} "
                   f"pass val (event precision >= {wf_['hp']:g}); {len(wf_['added'])} added"
                   + (f" -> R {wf_['R_after']}: val recall {va_['recall']:.3f}, precision {va_['precision']:.3f}, "
                      f"FA/min {va_['fa_min']:.2f}" if va_ else "") + ".", ""]
            if wf_["added"]:
                md += ["| added rule | window (from -> to) | train mismatch onsets | val P | val onsets |",
                       "|---|---|---|---|---|"] + [
                    f"| {a['rule']} | {a['from']} -> {a['to']} | {a['train_mismatch_onsets']} | {a['val_precision']:.2f} "
                    f"| {a['val_onsets']} |" for a in wf_["added"]] + [""]
            if wf_.get("top_candidates"):
                md += ["Candidates (by val onsets):", "", "| candidate | from -> to | train mismatch / onsets | val P | "
                       "val onsets | videos |", "|---|---|---|---|---|---|"] + [
                    f"| {c['rule']} | {c['from']} -> {c['to']} | {c['train_mismatch_onsets']} / {c['train_onsets']} | "
                    f"{c['val_precision']:.2f} | {c['val_onsets']} | {c['val_videos']} |"
                    for c in wf_["top_candidates"][:15]] + [""]
        cp_ = inv_rep.get("complete")
        if cp_ is not None:
            md += [f"Coverage completion (--pr_complete): {len(cp_['added'])} of {cp_['candidates']} kept rules added to R "
                   f"(val onsets R + added: {cp_['val_det']}/{cp_['val_onsets']}, val FA/min {cp_['val_fa']:.2f}). "
                   f"Onsets in the first {MIN_HISTORY} frames of a clip are not evaluated (no history; every model).", ""]
            if cp_["added"]:
                md += ["| added rule | new val onsets | new false episodes | val precision |", "|---|---|---|---|"] + [
                    f"| {a_['rule']} | {a_['new_val_onsets']} | {a_['new_false']} | {a_['val_precision']:.2f} |"
                    for a_ in cp_["added"]] + [""]
        cs_ = inv_rep.get("compression_select")
        if cs_:
            md += [f"Compression targets chosen on val (--pr_target_select; the most val onsets at val FA/min <= "
                   f"{cs_['budget']:g}): chosen {cs_['chosen'][0]} / {cs_['chosen'][1]}."
                   + ("" if cs_.get("budget_met", True) else
                      f" **No target meets val FA/min <= {cs_['budget']:g}**: chosen by the lowest val FA/min of a "
                      f"prefix of R (by val precision).")
                   + (f" R is cut to that prefix: {cs_['R_before_cut']} -> {cs_['R_after_cut']} rules (the rest are "
                      f"not part of the model)." if cs_.get("R_after_cut", 0) < cs_.get("R_before_cut", 0) else ""), "",
                   "| m-of-n target / residual target | R rules (A) | val onsets | rules used | val FA/min | "
                   "lowest val FA/min (its onsets) |",
                   "|---|---|---|---|---|---|"] + [
                f"| {t['target']} / {t['res_target']} | {t['R']} ({t['A']}) | {t['val_det']} | {t['rules_used']} | "
                f"{t['val_fa']:.2f} | {t.get('min_val_fa', float('nan')):.2f} ({t.get('det_at_min_fa', 0)}) |"
                for t in cs_["tried"]] + [""]
        md += [
               f"Events (every test frame): an alarm episode (alarms <= {args.pr_episode_gap} frames apart) is true if "
               f"an onset lies in it or <= {args.pr_event_lead} frames after it; an onset is detected by an alarm in the "
               f"{args.pr_event_lead} frames before it; FA/min = false episodes per minute of at-risk driving.", "",
               "| rule set | rules | literals | frame P | frame onset recall | event P | event onset recall | FA/min |",
               "|---|---|---|---|---|---|---|---|"]
        for nm_, lab in (("p1", "p1: all kept rules"), ("M", "M: families merged"), ("A", "A: m-of-n"),
                         ("B", "B: weighted"), ("R", "R: A + residual rules")):
            r_ = inv_rep[nm_]
            md.append(f"| {lab} | {r_['n']} | {r_['literals']} | {f3(r_['frame_precision'])} | {f3(r_['frame_recall'])} "
                      f"| {f3(r_['event_precision'])} | {f3(r_['event_recall'])} | {r_['fa_per_min']:.2f} |")
        md.append(f"| gradient-boosted model at FA/min <= A's (threshold set on test) | - | - | - | - | "
                  f"{f3(g_['event_precision']) if g_ else '-'} | {f3(g_['event_recall']) if g_ else '-'} | "
                  f"{g_['fa_per_min']:.2f} |" if g_ else "| gradient-boosted model | - | - | - | - | - | - | - |")
        gR = inv_rep.get("gbm_R")
        if gR:
            md.append(f"| gradient-boosted model at FA/min <= R's (threshold set on test) | - | - | - | - | "
                      f"{f3(gR['event_precision'])} | {f3(gR['event_recall'])} | {gR['fa_per_min']:.2f} |")
        if inv_rep["R"].get("res_log"):
            md += ["", "Residual rules (p5): train onsets each adds / A's misses left: " + ", ".join(
                f"+{a} ({b} left)" for a, b in inv_rep["R"]["res_log"])]
        md += ["", f"Onsets detected by cause (events; frame-row AP: rules {f3(ap_rules)}, gradient-boosted {f3(ap_gbm)}):",
               "", "| cause | test onsets | p1 | M | A | B | R | GBM at A's FA/min | GBM at R's FA/min |",
               "|---|---|---|---|---|---|---|---|---|"]
        gbcR = (gR or {}).get("by_cause", {})
        bc_ = inv_rep["p1"]["by_cause"]
        gbc = (g_ or {}).get("by_cause", {})
        for cname in sorted(bc_, key=lambda k: -bc_[k][0]):
            n_ = bc_[cname][0]
            md.append(f"| {cname} | {n_} | " + " | ".join(
                f"{inv_rep[x]['by_cause'].get(cname, (n_, 0))[1] / max(n_, 1):.2f}" for x in ("p1", "M", "A", "B", "R"))
                + (f" | {gbc[cname][1] / max(n_, 1):.2f}" if cname in gbc else " | -")
                + (f" | {gbcR[cname][1] / max(n_, 1):.2f} |" if cname in gbcR else " | - |"))
        go = inv_rep.get("gbm_only")
        if go:
            md += ["", f"### Onsets only the gradient-boosted model detects ({len(go['onsets'])}; only rule set A: "
                       f"{len(go['rules_only'])})", "",
                   "By cause: " + ", ".join(f"{c} {n}" for c, n in go["by_cause"].most_common()), "",
                   "Atoms that hold 0.5 s before these onsets, most over-represented vs the negative test rows:", "",
                   "| atom | share at the model-only onsets | share of negative rows |", "|---|---|---|"]
            md += [f"| {n} | {a:.2f} | {b:.2f} |" for n, a, b in go["atoms"]]
            md += ["", "Model-only onsets (video, frame, cause): " + "; ".join(
                f"{v} {o + 1} {c}" for v, o, c in go["onsets"][:40])]
        for nm_ in ("A", "B", "R"):
            F = inv_rep[nm_]
            md += ["", f"### Form {nm_} rules ({F['dropped']} failed val)" if nm_ != "R" else
                   f"### Residual rules (p5, added to A: {F['residual']})", "",
                   "| # | rule | val P | test frame P | test event P | test onsets (frames) | main causes |",
                   "|---|---|---|---|---|---|---|"]
            order_f = np.argsort([-o.sum() for _p, o in F["per"]])
            for rank, j in enumerate(order_f):
                if nm_ == "R" and not inv_rep["rules"]["R"][j].get("residual"):
                    continue
                p_, o_ = F["per"][j]
                cs = Counter(tcause[q] for q in np.nonzero(o_)[0])
                tot = sum(cs.values())
                main_c = ", ".join(f"{c} {v / tot:.0%}" for c, v in cs.most_common(2)) if tot else "-"
                rr = inv_rep["rules"][nm_][j]
                tag = " (carried)" if rr.get("carried") else ""
                md.append(f"| {rank + 1} | {inv_rep['texts'][nm_][j]}{tag} | {rr['val_precision']:.2f} | {p_:.2f} | "
                          f"{F['rule_event_precision'][j]:.2f} | {int(o_.sum())} | {main_c} |")
        md.append("")
    ext_rep = inv_rep.get("ext") if inv_rep else None
    if ext_rep:
        f4 = lambda d: (f"{d['event_precision']:.3f} / {d['event_recall']:.3f} / {d['fa_per_min']:.2f}") if d else "-"
        tm_ = (inv_rep.get("timing") or {}).get("test") or {}
        bud_ = {r["budget"]: r for r in (tm_.get("budgets") or (inv_rep.get("timing") or {}).get("budgets") or [])}
        md += ["## Baselines in the same event evaluation (other models' per-frame scores, --pr_ext)", "",
               f"Scores of {args.pr_ext} as exported (no offset, nothing tuned on test). Thresholds: R + timing and the "
               f"GBM on val; the exported models (no val scores) by 2-fold cross-fit over the test videos. Cells: "
               f"event P / R / FA/min.", "",
               "| model | " + " | ".join(f"budget {B:g}" for B in BUDGETS) + " | at R + timing's val FA/min | frame AP |",
               "|---|" + "---|" * (len(BUDGETS) + 2),
               f"| R + timing (prim) | " + " | ".join(f4((bud_.get(B) or {}).get("timed")) for B in BUDGETS)
               + f" | {f4(tm_.get('timed'))} | - |",
               f"| GBM (same atoms) | " + " | ".join(f4((bud_.get(B) or {}).get("gbm_val")) for B in BUDGETS)
               + f" | {f4(tm_.get('gbm'))} | - |"]
        for m, r_ in ext_rep.items():
            lab = {"former": "AtomFormer", "rules": "rule-lab rules"}.get(m, m)
            md.append(f"| {lab} | " + " | ".join(f4(r_.get(f"budget {B:g}")) for B in BUDGETS)
                      + f" | {f4(r_.get('R+timing'))} | "
                      + (f"{r_['frame_ap']:.3f}" if r_.get("frame_ap") is not None else "-") + " |")
        cz_ = [c for c in TARGET_CAUSES] + ["R1 pedestrian (injected)", "R3 lead brakes (injected)", "red / amber light"]
        md += ["", "Recall per cause at R + timing's val FA/min:", "", "| cause | R + timing | GBM | " + " | ".join(
            {"former": "AtomFormer", "rules": "rule-lab rules"}.get(m, m) for m in ext_rep) + " |",
            "|---|---|---|" + "---|" * len(ext_rep)]
        bcT = {c: v[2] for c, v in (tm_.get("by_cause") or {}).items()}
        bcG = tm_.get("gbm_cause") or {}
        for c in cz_:
            if c not in bcT:
                continue
            md.append(f"| {c} | {bcT[c]:.2f} | " + (f"{bcG[c]:.2f}" if c in bcG else "-") + " | " + " | ".join(
                f"{((r_.get('R+timing') or {}).get('by_cause') or {}).get(c, float('nan')):.2f}"
                for r_ in ext_rep.values()) + " |")
        md.append("")

    def do_eval_md(de_):
        """(2026-12-11) The same R and GBM thresholds on the do-pair arms (md lines; none without the evaluation)."""
        if not de_:
            return []
        fe_ = lambda a: f"{a['precision']:.3f} / {a['recall']:.3f} / {a['fa_per_min']:.2f}"
        Bs_ = sorted({B for a in de_["arms"].values() for B in a["gbm"]}, key=float)
        out_ = [f"#### R and GBM on the do-pair arms ({de_['dataset']}, do({de_['target']}), {de_['pairs']} "
                f"pairs; ped0 = {'the distractor gone' if de_['target'] == 'distractor' else 'the cause off'})",
                "", "Rules alone (no timing corrector); the GBM at its val thresholds of the budgets above. A "
                "rule bound to the intervened entity loses its detections in ped0 although the cause is "
                "unchanged.", "",
                "| arm | videos | onsets | R: P / R / FA/min | " + " | ".join(f"GBM budget {B}" for B in Bs_)
                + " |", "|---|---|---|---|" + "---|" * len(Bs_)]
        for arm, a in de_["arms"].items():
            out_.append(f"| {arm} | {a['videos']} | {a['R']['onsets']} | {fe_(a['R'])} | "
                        + " | ".join(fe_(a["gbm"][B]) for B in Bs_) + " |")
        return out_ + ["", "R per source cause (the source video's C): " + "; ".join(
            f"{arm} C={k}: {fe_(v)} ({v['onsets']} onsets)" for arm, a in de_["arms"].items()
            for k, v in sorted(a["R_by_src_cause"].items())), ""]
    tmr = inv_rep.get("timing") if inv_rep else None
    if tmr and tmr.get("test"):
        T_ = tmr["test"]
        f_ = lambda d: f"{d['event_precision']:.3f} / {d['event_recall']:.3f} / {d['fa_per_min']:.2f}" if d else "-"
        md += ["## Timing corrector: the rules say that, a model on the context history says when", "",
               f"Armed by an R alarm in the last {args.pr_tm_hold} frames; gradient-boosted on {tmr['cols']} features "
               f"(R's literals, the {args.pr_tm_top} most enriched atoms, which rules alarmed lately, frames since the "
               f"last / first alarm) of {tmr['rows']} armed train frames ({tmr['pos']} within {WINDOW} frames of an "
               f"onset); threshold on val: the most onsets at FA/min <= R's. Test (events, {args.pr_event_lead / FPS:.0f} s):",
               "", "| alarms | event P / R / FA/min |", "|---|---|",
               f"| R (rules alone) | {f_(T_['R'])} |", f"| R + timing corrector | {f_(T_['timed'])} |",
               f"| GBM at the corrected FA/min (threshold on val: val FA/min <= R + timing's) | {f_(T_.get('gbm'))} |",
               f"| GBM, threshold set on test (upper bound) | {f_(T_.get('gbm_test_thr'))} |", "",
               f"Onsets R detected only too early (an alarm 2-{args.pr_tm_hold / FPS:.0f} s before, none in the last "
               f"2 s): {T_['early_only']}; the corrector detects {T_['early_fixed']} of them. Onsets R detects only too "
               f"late (no alarm in the 2 s before, a rule holding in the 2 s after the onset): {T_.get('late_only', '-')}.",
               "",
               "| cause | test onsets | R | R + timing | GBM |", "|---|---|---|---|---|"]
        if tmr.get("budgets"):          # the main comparison: R + timing vs the GBM at fixed budgets
            md = md[:-2]                # (the cause table's header follows the budgets)
            md_b = ["### R + timing corrector vs GBM at fixed FA/min budgets (thresholds on val)", "",
                    "Per budget and system the threshold with the most val detections at val FA/min <= budget; test "
                    "events at it. R + timing's candidates (2026-12-14): the corrector's thresholds above its lowest "
                    "armed score, and R alone (marked; preferred on a tie). GBM (test threshold): the best test "
                    "detections at test FA/min <= budget (an upper bound for the GBM).", "",
                    "| FA/min budget | R + timing: P / R / FA/min | GBM (val threshold) | GBM (test threshold) |",
                    "|---|---|---|---|"]
            for row in tmr["budgets"]:
                md_b.append(f"| {row['budget']:g} | {f_(row.get('timed'))}"
                            + (" (R alone)" if (row.get("timed") or {}).get("system") == "R" else "")
                            + f" | {f_(row.get('gbm_val'))} | "
                            f"{f_(row.get('gbm_test'))} |")
            md += md_b + [""]
            md += do_eval_md(inv_rep.get("do_eval"))
            czs = Counter()
            for row in tmr["budgets"]:
                for c, (n, _d) in (row.get("timed_cause") or {}).items():
                    czs[c] = max(czs[c], n)
            if czs:                     # recall per brake cause at each budget (the same val thresholds)
                Bs = [row["budget"] for row in tmr["budgets"]]
                md += ["#### Recall per brake cause at the fixed budgets (R + timing / GBM, thresholds on val)", "",
                       "| cause | test onsets | " + " | ".join(f"budget {B:g}" for B in Bs) + " |",
                       "|---|---|" + "---|" * len(Bs)]
                for c, n in czs.most_common(10):
                    cells = []
                    for row in tmr["budgets"]:
                        t_ = (row.get("timed_cause") or {}).get(c)
                        g_ = (row.get("gbm_cause") or {}).get(c)
                        cells.append((f"{t_[1] / max(t_[0], 1):.2f}" if t_ else "-") + " / "
                                     + (f"{g_[1] / max(g_[0], 1):.2f}" if g_ else "-"))
                    md.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
                md.append("")
            md += ["| cause | test onsets | R | R + timing | GBM |", "|---|---|---|---|---|"]
        TR_ = (tmr.get("rules") or {}).get("test")
        for c, (n, rr, tt) in sorted(T_["by_cause"].items(), key=lambda x: -x[1][0])[:10]:
            md.append(f"| {c} | {n} | {rr:.2f} | {tt:.2f} | {T_.get('gbm_cause', {}).get(c, float('nan')):.2f} |")
        md.append("")
        trr = tmr.get("rules")
        if trr:
            md += ["### Timing rules: rules also say when (--pr_tm_rules)", "",
                   f"The corrector's features as binary atoms; beam search on {trr.get('train_frames', 0)} armed train "
                   f"frames ({trr.get('candidates', 0)} candidates); kept greedily on val: the most onsets at FA/min "
                   f"<= R's (val: R {trr.get('val', {}).get('R_det')} -> {trr.get('val', {}).get('det')} of "
                   f"{trr.get('val', {}).get('onsets')} onsets). Alarm = (R now and no veto) or a when-rule (armed: "
                   f"R alarmed in the last {args.pr_tm_hold / FPS:g} s).", ""]
            if TR_:
                md += ["| alarms | event P / R / FA/min |", "|---|---|",
                       f"| R (rules alone) | {f_(TR_['R'])} |", f"| R + timing rules | {f_(TR_['timed'])} |",
                       f"| R + timing corrector (GBM) | {f_(T_['timed'])} |",
                       f"| GBM at the GBM-corrected FA/min | {f_(T_.get('gbm'))} |", "",
                       f"Onsets R detected only too early: {TR_['early_only']}; the timing rules detect "
                       f"{TR_['early_fixed']} of them (the GBM corrector {T_['early_fixed']}).", "",
                       "| cause | test onsets | R | R + timing rules | R + timing corrector |", "|---|---|---|---|---|"]
                for c, (n, rr, tt) in sorted(TR_["by_cause"].items(), key=lambda x: -x[1][0])[:10]:
                    md.append(f"| {c} | {n} | {rr:.2f} | {tt:.2f} | {T_['by_cause'].get(c, (0, 0, float('nan')))[2]:.2f} |")
                md += ["", "In the order chosen. veto: R's alarm is held back while it holds (val onsets: the change of R's "
                       "detections, event P: of R without these alarms); when: an alarm (val onsets / event P of its "
                       "own alarms).", "",
                       "| # | kind | rule | val onsets | val event P | test event P |", "|---|---|---|---|---|---|"]
                for k, r_ in enumerate(trr["rules"]):
                    md.append(f"| {k + 1} | {r_.get('kind', 'when')} | {r_['rule']} | {r_['val_det']} | "
                              f"{r_['val_event_precision']:.2f} | {r_.get('test_event_precision', float('nan')):.2f} |")
                md += ["", "R's rules (tm:Rj): " + "; ".join(f"R{j + 1} = {t}" for j, t in enumerate(trr.get("R_rules", [])))]
            else:
                md.append(f"No timing rule kept ({trr.get('error', 'none raises the val detections at R FA/min')}).")
            md.append("")
    elif tmr and tmr.get("budgets"):    # (2026-12-15) the rows without the corrector (R empty, not trained, ...)
        f_ = lambda d: f"{d['event_precision']:.3f} / {d['event_recall']:.3f} / {d['fa_per_min']:.2f}" if d else "-"
        md += ["## Fixed FA/min budgets without the timing corrector", "",
               "### R + timing corrector vs GBM at fixed FA/min budgets (thresholds on val)", "",
               f"No R + timing corrector ({tmr.get('reason', '-')}): "
               + ("the GBM rows only (R + timing: -). " if tmr.get("r_empty") else
                  "R alone (its fixed alarms; a row only when R's val FA/min is within the budget) and the GBM. ")
               + "GBM (val threshold): the most val detections at val FA/min <= budget, test events at it; GBM (test "
                 "threshold): the best test detections at test FA/min <= budget (an upper bound).", "",
               "| FA/min budget | R + timing: P / R / FA/min | GBM (val threshold) | GBM (test threshold) |",
               "|---|---|---|---|"]
        for row in tmr["budgets"]:
            md.append(f"| {row['budget']:g} | {f_(row.get('timed'))}"
                      + (" (R alone)" if (row.get("timed") or {}).get("system") == "R" else "")
                      + f" | {f_(row.get('gbm_val'))} | {f_(row.get('gbm_test'))} |")
        md += [""] + do_eval_md(inv_rep.get("do_eval"))
        czs = Counter()
        for row in tmr["budgets"]:
            for c, (n, _d) in list((row.get("timed_cause") or {}).items()) + list((row.get("gbm_cause") or {}).items()):
                czs[c] = max(czs[c], n)
        Bs = [row["budget"] for row in tmr["budgets"]]
        md += ["#### Recall per brake cause at the fixed budgets (R / GBM, thresholds on val)", "",   # (its header
               "| cause | test onsets | " + " | ".join(f"budget {B:g}" for B in Bs) + " |",   # always: it ends the
               "|---|---|" + "---|" * len(Bs)]                          # budget rows for rpp_shortcut.sh summary)
        for c, n in czs.most_common(10):
            cells = []
            for row in tmr["budgets"]:
                t_ = (row.get("timed_cause") or {}).get(c)
                g_ = (row.get("gbm_cause") or {}).get(c)
                cells.append((f"{t_[1] / max(t_[0], 1):.2f}" if t_ else "-") + " / "
                             + (f"{g_[1] / max(g_[0], 1):.2f}" if g_ else "-"))
            md.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
        md.append("")
    scr = inv_rep.get("scorecards") if inv_rep else None
    if scr:
        g3 = lambda d: "-" if not d else f"{d['event_precision']:.3f} / {d['event_recall']:.3f} / {d['fa_per_min']:.2f}"
        md += ["## Scorecards: points over a few literals, alarm when the sum reaches a threshold", "",
               f"Per card <= M literals from the {args.pr_sc_pool} most enriched atoms and R's alarm (L1 logistic "
               f"selection on the train rows, L2 refit, weights rounded to integer points, the strongest "
               f"{args.pr_sc_points}); threshold on val: the most onsets at FA/min <= R's (val R: {g3(scr['R_val'])}). "
               "Test cells: event P / R / FA/min; the GBM at the card's test FA/min.", "",
               "| card | threshold | test | GBM at its FA/min | R (rules alone) |", "|---|---|---|---|---|"]
        for M, c in scr["cards"].items():
            md.append(f"| <= {M} literals ({len(c['items'])}) | >= {c['threshold']} | {g3(c['test'])} | {g3(c['gbm'])} | "
                      f"{g3(scr['R_test'])} |")
        md.append("")
        for M, c in scr["cards"].items():
            md += [f"Card <= {M} (alarm at >= {c['threshold']} points): "
                   + "; ".join(f"{p_:+d} {n_}" for p_, n_ in sorted(c["items"], key=lambda x: -abs(x[0]))), ""]
        causes_ = sorted({k for c in scr["cards"].values() for k in c["by_cause"]},
                         key=lambda k: -max(c["by_cause"].get(k, (0, 0))[0] for c in scr["cards"].values()))
        md += ["| cause | test onsets | " + " | ".join(f"card <= {M}" for M in scr["cards"]) + " |",
               "|---|---|" + "---|" * len(scr["cards"])]
        for k in causes_[:10]:
            n_ = max(c["by_cause"].get(k, (0, 0))[0] for c in scr["cards"].values())
            md.append(f"| {k} | {n_} | " + " | ".join(f"{c['by_cause'].get(k, (0, float('nan')))[1]:.2f}"
                                                     for c in scr["cards"].values()) + " |")
        md.append("")
    btab = inv_rep.get("budgets") if inv_rep else None
    if btab:
        md += ["## Fixed false-alarm budgets (events, tolerance %.0f s)" % (args.pr_event_lead / FPS), "",
               "Rules of p1 (all kept) and of R added by their val precision until the budget is spent; the GBM's best "
               "threshold within it. Cells: rules used / onset recall / event precision / FA/min; then the recall of "
               + ", ".join(TARGET_CAUSES) + ".", "",
               "| FA/min budget | p1 prefix | R prefix | GBM | p1: " + " / ".join(c.split(" (")[0] for c in TARGET_CAUSES)
               + " | R: same | GBM: same |", "|---|---|---|---|---|---|---|"]
        f_ = lambda b, k=True: "-" if not b else ((f"{b['k']} / " if k and "k" in b else "")
                                                   + f"{b['recall']:.2f} / {b['precision']:.2f} / {b['fa']:.2f}")
        c_ = lambda b: "-" if not b else " / ".join(f"{b['cz'][c]:.2f}" for c in TARGET_CAUSES)
        for B, row in btab.items():
            md.append(f"| {B:g} | {f_(row.get('p1'))} | {f_(row.get('R'))} | {f_(row.get('gbm'), False)} | "
                      f"{c_(row.get('p1'))} | {c_(row.get('R'))} | {c_(row.get('gbm'))} |")
        md.append("")
    hz = inv_rep.get("horizon") if inv_rep else None
    if hz:
        md += ["## Prediction horizon: how early (tolerance L before the onset)", "",
               f"Trained to predict {WINDOW} frames ({WINDOW / FPS:.1f} s) ahead (--pr_window). Per tolerance L: "
               "onset recall (an alarm in [o - L, o - 1]) / event precision (an episode is true if an onset lies in "
               "[start, end + L]) / FA/min; GBM at R's FA/min.", "",
               "| set | " + " | ".join(f"L = {x:g} s" for x in LEADS_S) + " |", "|---|" + "---|" * len(LEADS_S)]
        for key, lab in (("A", "A: m-of-n"), ("R", "R: A + residual"), ("gbm", "GBM at R's FA/min")):
            h_ = hz[key]
            if not h_["n"]:
                continue
            cells = []
            for L in sorted(h_["ev"]):
                tp_, fp_, det_ = h_["ev"][L]
                cells.append(f"{det_ / max(h_['n'], 1):.2f} / {tp_ / max(tp_ + fp_, 1):.2f} / "
                             f"{fp_ / max(h_['risk'] / FPS / 60, 1e-9):.2f}")
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
        md += ["", f"Warning time of the detected onsets (s from the start of the alarm episode to the onset, within "
                   f"{max(LEADS_S):g} s): median [p25, p75] (detected / onsets) per cause", "",
               "| cause | A | R | GBM at R's FA/min |", "|---|---|---|---|"]
        cz_all = Counter(c for c, _w in hz["R"]["warn"])
        for cz in [c for c, _n in cz_all.most_common(8)] + ["all"]:
            cells = []
            for key in ("A", "R", "gbm"):
                ws = [w_ / FPS for c, w_ in hz[key]["warn"] if (cz == "all" or c == cz) and w_ is not None]
                nn = sum(1 for c, _w in hz[key]["warn"] if cz == "all" or c == cz)
                cells.append(f"{np.median(ws):.1f} [{np.quantile(ws, 0.25):.1f}, {np.quantile(ws, 0.75):.1f}] "
                             f"({len(ws)}/{nn})" if ws else f"- (0/{nn})")
            md.append(f"| {cz} | " + " | ".join(cells) + " |")
        md.append("")
    if inv_rep.get("latent"):
        md += inv_rep["latent"][0]
    if audit_rep:
        fa_ = audit_rep["funnel"]
        md += ["## Candidate-pool audit (--pr_audit; diagnosis only)", "",
               f"Pool: {audit_rep['pool']['candidates']} candidates, {audit_rep['pool']['kept']} kept rules in "
               f"{fa_['groups']} competing groups (cluster_rules, overlap {args.pr_audit_overlap}). Rashomon sets (paired "
               f"bootstrap over val videos, {audit_rep['boot']} samples, val recall x event precision): {fa_['rashomon']} "
               f"members, {fa_['out']} outside (eliminable from the observational data). Screening off against the group's "
               f"anchors (its best and the true rule): {fa_['screened']} members screened off, {fa_['ambiguous']} "
               f"indistinguishable (need an intervention).", "",
               "Reference rules: | name | kind | candidate | kept | val P (onsets) | rank by val bound / val precision / "
               "val onsets | per train fold: rank (P, onsets) |", "|---|---|---|---|---|---|---|"]
        for r_ in audit_rep["refs"]:
            if r_.get("missing"):
                md.append(f"| {r_['name']} | {r_['kind']} | missing {r_['missing']} | | | | |")
                continue
            rk_ = r_.get("rank") or {}
            md.append(f"| {r_['name']} | {r_['kind']} | {'yes' if r_.get('candidate') else 'no'} | "
                      f"{'yes' if r_.get('kept') else 'no'} | "
                      + (f"{r_['val_precision']:.2f} ({r_['val_onsets']})" if r_.get("candidate") else "-") + " | "
                      + (" / ".join(str(rk_.get(k, "-")) for k in ("val bound", "val precision", "val onsets"))
                         if rk_ else "-") + " | "
                      + ("; ".join(f"{x['rank']} ({x['precision']:.2f}, {x['onsets']})" for x in r_.get("fold", []))
                         or "-") + " |")
        md += ["", "| group | size | best (recall x precision = R x P) | Rashomon | outside | screened off | ambiguous | "
               "reference rules in it |", "|---|---|---|---|---|---|---|---|"]
        for gr in audit_rep["groups"][:15]:
            b_ = gr["best_score"]
            md.append(f"| {gr['group']} | {gr['size']} | `{gr['best']}` ({b_[0]:.2f} = {b_[1]:.2f} x {b_[2]:.2f}) | "
                      f"{gr['rashomon']} | {gr['out']} | {gr['screened']} | {gr['ambiguous']} | "
                      + ("; ".join(f"{x['name']} ({x['kind']}): {x['where']}" for x in gr["refs"]) or "-") + " |")
        if audit_rep.get("confounding"):     # (2026-12-11) method-free confounding strength
            md += ["", "### Confounding strength (method-free: the reference rules only)", "",
                   "Per reference pair true / shortcut, on val events: c = share of the cause's detected onsets the "
                   "shortcut detects too; q = the shortcut's detected onsets / the cause's; the shortcut alone tp/fp "
                   f"and p = P(X <= tp | n, {args.pr_min_prec}) (small: refuted by the data). CS = c x min(q, 1) x p "
                   "(1: observationally indistinguishable at the events; 0: separable without interventions).", "",
                   "| true | shortcut | c | q | shortcut alone tp/fp | p | CS |", "|---|---|---|---|---|---|---|"]
            for r_ in audit_rep["confounding"]:
                md.append(f"| `{r_['true']}` | `{r_['shortcut']}` | {r_['c']:.2f} | {r_['q']:.2f} | "
                          f"{r_['s_alone'][0]}/{r_['s_alone'][1]} | {r_['p']:.3f} | **{r_['cs']:.2f}** |")
        if audit_rep.get("cs_strongest"):      # (2026-12-11) the strongest shortcut
            md += ["", f"### Strongest shortcut (cause removed: {args.pr_cs_cause_agent or '-'} / "
                       f"{args.pr_cs_exclude or '-'}; true reference: {audit_rep.get('cs_true_ref')})", "",
                   "Every candidate rule evaluated on the val videos with the cause removed (it can fire only through "
                   f"the rest of the scene); of those still passing the keep test (P >= {args.pr_min_prec}, >= 2 "
                   f"onsets), the {args.pr_cs_top} with most val detections paired with the "
                   "true reference as above. The highest CS is the confounding strength of the environment (a lower "
                   "bound: the candidates are the pool).", "",
                   "| shortcut (cause removed) | val P / detections without the cause | c | q | alone tp/fp | p | CS |",
                   "|---|---|---|---|---|---|---|"]
            for r_ in audit_rep["cs_strongest"][:8]:
                md.append(f"| `{r_['shortcut']}` | {r_['val_prec_without_cause']:.2f} / {r_['val_det']} | {r_['c']:.2f} | "
                          f"{r_['q']:.2f} | {r_['s_alone'][0]}/{r_['s_alone'][1]} | {r_['p']:.3f} | **{r_['cs']:.2f}** |")
        if audit_rep.get("disagree"):    # (2026-12-10) the disagreement diagnosis
            md += ["", "### Disagreement diagnosis: competing explanations, where they alarm alone (diagnosis only)", "",
                   f"Per pair A / B, per EVENT (2026-12-10): val onsets detected by A only / B only / both, and false "
                   f"episodes of A with no B alarm within 2 s (and vice versa; 'both': A's shared ones) -> tp/fp "
                   f"(precision); train rows (positive / negative, weighted precision; reported only). A side 'fails' if "
                   f"its precision is significantly below {args.pr_min_prec} (binomial, alpha {args.pr_audit_alpha}); the "
                   f"bootstrap checks only 'complementary'. Case 5 co-occurrence: both hold alone, but one has < {args.pr_audit_indep:g} of its "
                   f"detections alone (it rests on the other: intervene). An exclusive region "
                   f"'holds' at precision >= {args.pr_min_prec} with >= {args.pr_audit_support} episodes (train: >= "
                   f"{args.pr_audit_train_support} rows). Cases: 1 indistinguishable, 1b nested (one never alarms alone: "
                   f"not refuted), 2 one refuted, 3 complementary, 0 neither alone, 4 unstable (train or the val-video "
                   f"bootstrap, {audit_rep['boot']} samples, disagree). Interventions only for 1 / 1b / 4, on the "
                   f"agents in which A and B differ; one group on both sides = synonyms; R = refinement (one only adds "
                   f"conditions to the other: not competing).", "",
                   "| pair | A | B | A only / B only (stems) | val A only: tp/fp (P) | val B only: tp/fp (P) | val both "
                   "onsets/shared fp | train A only / B only P (rows) | boot | case | action |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for d_ in audit_rep["disagree"][:90]:
                v_, t_ = d_["val"], d_["train"]
                md.append(f"| {d_['kind']}" + (f" (g{d_['group']})" if d_["group"] is not None else "") + " | "
                          f"`{d_['A']}` | `{d_['B']}` | {', '.join(d_['A_only_stems']) or '-'} / "
                          f"{', '.join(d_['B_only_stems']) or '-'} | {v_['A_only'][0]}/{v_['A_only'][1]} "
                          f"({v_['p_A_only']:.2f}) | {v_['B_only'][0]}/{v_['B_only'][1]} ({v_['p_B_only']:.2f}) | "
                          f"{v_['both'][0]}/{v_['both'][1]} | {t_['A_only'][2]:.2f} ({t_['A_only'][0]}+{t_['A_only'][1]})"
                          f" / {t_['B_only'][2]:.2f} ({t_['B_only'][0]}+{t_['B_only'][1]}) | {d_['boot_agree']:.2f} | "
                          f"{d_['case']} | {d_['action']} |")
            nreq = [d_ for d_ in audit_rep["disagree"] if d_["needs_intervention"]]
            md += ["", f"Intervention requests: {len(nreq)} of {len(audit_rep['disagree'])} pairs; targets: "
                   + (", ".join(f"{t} ({sum(t in d_['targets'] for d_ in nreq)})"
                                for t in sorted({t for d_ in nreq for t in d_['targets']})) or "-")]
        amb_ = [(gr["group"], r) for gr in audit_rep["groups"] for r in gr["ambiguous_rules"]]
        if amb_:
            md += ["", "Indistinguishable from the anchors (first ones per group):", ""] + [
                f"- group {g}: `{r}`" for g, r in amb_[:20]]
        md.append("")
    if int_request is not None and "bb" in int_request:     # (2026-12-21) the black box chose (--pr_bb_discover)
        bb_ = int_request["bb"]
        md += ["## Interventions chosen by the black box (--pr_bb_discover)", "",
               f"The observational {bb_['model']} (val AP {bb_['val_ap']:.3f}) ranks the atom groups by grouped "
               f"permutation importance on val; it requests do({', '.join(int_request['targets']) or '-'}). The "
               f"do-pairs of {args.pr_int} intervene on {int_request['class']} (rank {int_request['class_rank']} of "
               f"{int_request['agent_groups']} agent groups): "
               + ("run." if int_request["run"] else "not requested, skipped (the budget went to another class).")
               + (f" The rules' audit requested: {', '.join(int_request['rules_request'].get('targets') or []) or '-'}."
                  if int_request.get("rules_request") else ""), "",
               "| group | agent | atoms | val AP drop | sd | split gain |", "|---|---|---|---|---|---|"]
        md += [f"| {r_['group']} | {'yes' if r_['agent'] else 'no'} | {r_['atoms']} | {r_['perm_drop']:.4f} | "
               f"{r_['perm_sd']:.4f} | " + ("–" if r_["gain"] is None else f"{r_['gain']:.3f}") + " |"
               for r_ in bb_["ranking"]]
        md.append("")
    elif int_request is not None:      # (2026-12-10) step 2 -> 3
        md += ["## Interventions on request (--pr_int_on_request)", "",
               f"The disagreement analysis (step 2, on the observational kept pool) requests an intervention in "
               f"{int_request['pairs_requesting']} of {int_request['pairs']} pairs; targets: "
               + (", ".join(f"{t} ({n} pairs)" for t, n in int_request["by_target"].items()) or "none")
               + f". The do-pairs of {args.pr_int} intervene on {int_request['class']}: "
               + (f"run, with {int_rep['pairs'] if int_rep else 0} pairs (budget: 1 target x "
                  f"{int_rep['pairs'] if int_rep else 0} pairs)." if int_request["run"] else
                  "not requested, skipped (budget 0)."), ""]
    if int_rep:
        md += ["## Interventional selection (--pr_int)", "",
               f"{int_rep['pairs']} do({'cause' if int_rep.get('mode') == 'cause' else 'distractor'}) pairs of "
               f"{int_rep['dataset']} ({int_rep['videos']} videos, "
               f"{int_rep['onsets']} onsets; seed {int_rep['seed']}): {int_rep['dropped']} of {int_rep['kept_before']} "
               + (f"kept rules alarm in the cause-off arm (no brake there) of >= {int_rep['min_pairs']} of the "
                  f"{int_rep['pairs_same_onsets']} pairs whose on arm has more brakes"
                  if int_rep.get("mode") == "cause" else
                  f"kept rules fail the paired contrast (|pairs where the rule alarms more with the distractor - "
                  f"pairs where it alarms more without| >= {int_rep['min_pairs']}, over the "
                  f"{int_rep['pairs_same_onsets']} pairs whose arms have the same onsets)"
                  if int_rep.get("mode") in ("pair", "family", "entity") else
                  f"kept rules have event precision < {int_rep['prec']:g} on them")
               + f" and are dropped before the compression; {int_rep['silent']} never fire on them (kept).", ""]
        if int_rep["hyp"]:
            md += ["| hypothesis | rule | interventional event P / R / FA/min | "
                   + ("pairs: follows the cause / alarms with the cause off |" if int_rep.get("mode") == "cause" else
                      "pairs: more alarms with / without the distractor |"), "|---|---|---|---|"] + [
                f"| {h['name']} | `{h['rule']}` | {h['event'][0]:.2f} / {h['event'][1]:.2f} / {h['event'][2]:.2f} | "
                f"{h.get('more_with', '-')} / {h.get('more_without', '-')} |"
                for h in int_rep["hyp"]] + [""]
        fr_ = int_rep.get("family")
        if fr_ and fr_.get("mode") == "cause_family":     # (2026-12-14) --pr_int_cause_family
            md += [f"Cause families (--pr_int_cause_family): a family (agent group + primitive) used by a dropped rule is "
                   f"banned unless a rule that follows the cause ({fr_['followers']} rules) needs it. Banned: "
                   + (", ".join(f"`{x}`" for x in fr_["stems"]) or "none")
                   + f" ({fr_['banned_atoms']} atoms; {fr_['rules_with_banned']} kept rules use them, dropped).", "",
                   "Implicated (dropped rules using it): " + ", ".join(
                       f"`{k}` {v}" for k, v in list(fr_["implicated"].items())[:30]), "",
                   "Acquitted (needed by): " + (", ".join(f"`{k}` (`{v}`)" for k, v in fr_["acquitted"].items())
                                                or "none"), ""]
            for rd_ in fr_.get("rounds", []):       # (2026-12-14) --pr_int_cause_rounds
                md += [f"Round {rd_['round']}: {rd_['dropped_contrast']} rules of the new pool contradicted by the same "
                       f"pairs; new banned families: " + (", ".join(f"`{x}`" for x in rd_["new_banned"]) or "none")
                       + f"; {rd_['kept']} kept.", ""]
            fr_ = None
        if fr_ and fr_.get("mode") == "entity":
            md += [f"Entity (--pr_int_mode entity): the with-distractor arms re-read with its boxes deleted "
                   f"({fr_['drop_videos']} videos): {fr_['flagged_atoms']} agent atoms change, i.e. describe it. "
                   f"Pairs with a brake: {fr_['informative_pairs']}, of which {fr_['changed_pairs']} changed their brakes "
                   f"-> {'no cause: banned' if fr_['no_cause'] else 'NOT banned (too few informative pairs or brakes changed)'}"
                   f" with their {fr_['scope']} scope: {fr_['banned_atoms']} atoms; {fr_['rules_with_banned']} kept rules "
                   f"use them (dropped).", "",
                   "Families: " + ", ".join(f"`{x}`" for x in fr_["stems"][:40]) + (" ..." if len(fr_["stems"]) > 40 else ""),
                   "", "Changed but not agent atoms (measurements the distractor disturbs; not banned): "
                   + (", ".join(f"`{x}`" for x in fr_.get("flagged_not_agent", [])) or "none"), ""]
            rb_ = fr_.get("random_ban")
            if rb_:                         # (2026-12-15) the R1 control --pr_int_random_ban
                md += [f"**Random-ban control (--pr_int_random_ban {rb_['seed']})**: the true ban "
                       f"({rb_['true_banned_atoms']} atoms, {rb_.get('true_live_atoms', '-')} live, "
                       f"{len(rb_['true_stems'])} stems) replaced by {rb_['banned_atoms']} atoms "
                       f"({rb_.get('banned_live_atoms', '-')} live: >= 5 positive train frames) of "
                       f"{len(rb_['stems'])} random stems ({rb_['scope']} scope; "
                       f"{rb_['candidate_stems']} candidate stems of the same agent groups that do not describe the "
                       f"distractor" + ("; too few to reach the true size" if rb_["short"] else "") + "). The paired "
                       f"contrast and the rule deletion check are off: nothing about the distractor is used. Random "
                       f"stems: " + ", ".join(f"`{x}`" for x in rb_["stems"][:30])
                       + (" ..." if len(rb_["stems"]) > 30 else ""), ""]
            bps_ = fr_.get("banned_per_stem") or {}
            if bps_:                        # (2026-12-15) the ban audit by atom family
                md += [f"Banned atoms per stem ({len(bps_)} stems, first 30): " + ", ".join(
                    f"`{k}` {v}" for k, v in list(bps_.items())[:30]), ""]
            if fr_.get("by_selector"):      # (2026-12-13) --pr_int_desc_frac
                md += [f"Describe test per selector ({fr_['drop_videos']} videos of {fr_['desc_pairs']} pairs; an atom "
                       f"describes the distractor when >= {fr_['desc_frac']:g} of the frames where it holds change):", "",
                       "| selector | atoms that change at all | describe it | median share | max share |",
                       "|---|---|---|---|---|"] + [
                    f"| `{k}` | {v['changed']} | {v['described']} | {v['median_share']:.2f} | {v['max_share']:.2f} |"
                    for k, v in fr_["by_selector"].items()] + ["", "Stems by share (first 40): " + ", ".join(
                        f"`{k}` {v:.2f}" for k, v in list(fr_["stem_share"].items())[:40]), ""]
            fr_ = None
        if fr_:
            md += [f"Atom families (--pr_int_mode family): {fr_['flagged_atoms']} atoms hold on more (or fewer) frames "
                   f"with the distractor than without it, consistently over the pairs (two-sided sign test p < "
                   f"{fr_['p']:g}); banned with their {fr_['scope']} family: {fr_['banned_atoms']} atoms, "
                   f"{len(fr_['stems'])} families; {fr_['rules_with_banned']} kept rules use them (dropped). The "
                   f"compression, the residual rules and the timing corrector never use a banned atom.", "",
                   "Families: " + ", ".join(f"`{x}`" for x in fr_["stems"][:40])
                   + (" ..." if len(fr_["stems"]) > 40 else ""), "",
                   "Flagged but not banned (no agent atom: a measurement the distractor disturbs): "
                   + (", ".join(f"`{x}`" for x in fr_.get("flagged_not_agent", [])) or "none"), "",
                   "| atom | pairs: more frames with / without | p |", "|---|---|---|"] + [
                f"| `{t['atom']}` | {t['more_with']} / {t['more_without']} | {t['p']:.3g} |" for t in fr_["top"][:15]] + [""]
        if int_rep["dropped_rules"]:
            md += ["Dropped (up to 25):", "",
                   "| rule | true / false episodes on the interventions | pairs: more with / without | val precision |",
                   "|---|---|---|---|"] + [
                f"| `{d['rule']}` | {d['int_true']} / {d['int_false']} | {d.get('more_with', '-')} / "
                f"{d.get('more_without', '-')} | {d['val_precision']:.2f} |"
                for d in int_rep["dropped_rules"][:25]] + [""]
        if int_rep.get("research"):     # (2026-12-12) --pr_int_research
            rr_ = int_rep["research"]
            md += [f"Re-search without the {rr_['forbidden_atoms']} banned atoms (--pr_int_research): "
                   f"{rr_['candidates']} candidates, {rr_['passed']} pass the keep test, {rr_['kept_new_search']} kept "
                   f"after near copies; {rr_['dropped_contrast']} contradicted by the same pairs, "
                   f"{rr_['dropped_banned']} use a banned atom; **{rr_['kept']} kept** (first pass: "
                   f"{len(rr_['kept_first'])}); {rr_['seconds']:.0f} s.", ""]
            if rr_["trace"]:
                f1_ = {r_["name"]: r_["kept"] for r_ in (rr_["trace_first"] or [])}
                md += ["| traced rule | kept, first search | kept, re-search |", "|---|---|---|"] + [
                    f"| {r_['name']} | {'yes' if f1_.get(r_['name']) else 'no'} | {'yes' if r_['kept'] else 'no'} |"
                    for r_ in rr_["trace"]] + [""]
            rc_ = rr_.get("rule_check")
            if rc_ and rc_.get("checked") is not None:     # (2026-12-13) --pr_int_rule_check
                md += [f"Rule deletion check (--pr_int_rule_check, {rc_.get('videos')} describe videos): "
                       f"{rc_['rejected']} of {rc_['checked']} passing candidates rejected (share of their frames that "
                       f"change with the distractor deleted >= {rc_['frac']:g}). Share histogram "
                       f"(0, .01, .05, .1, .2, .3, .5, .7, 1): {rc_['hist']}.", "",
                       "Hypotheses: " + ("; ".join(f"{h['name']} {h['share']:.2f}" for h in rc_.get("hyp", [])) or "-"),
                       "", "Rejected (highest share first): " + "; ".join(
                           f"`{d['rule']}` {d['share']:.2f}" for d in rc_["rejected_rules"][:12]), "",
                       "Passed, highest share: " + "; ".join(
                           f"`{d['rule']}` {d['share']:.2f}" for d in rc_["passed_max"][:6]), ""]
                if rc_.get("kept_share"):
                    md += ["Kept rules with their share: " + "; ".join(
                        f"`{d['rule']}` {d['share']:.2f}" for d in rc_["kept_share"][:15]), ""]
            md += ["Kept after the re-search (up to 20): " + "; ".join(f"`{t_}`" for t_ in rr_["kept_rules"][:20]),
                   ""]
            if rr_["dropped_rules"]:
                md += ["Dropped after the re-search: " + "; ".join(
                    "`" + d["rule"] + "` (" + ("banned" if d["banned"] else
                                               f"pairs {d['more_with']}/{d['more_without']}") + ")"
                    for d in rr_["dropped_rules"][:15]), ""]
    if hyp_rep:
        cz_ = [c for c, (n, _k) in sorted(by_cause.items(), key=lambda x: -x[1][0])][:7]
        md += ["## Hypothesis rules (diagnosis only: hand-written, may use SUMO truth wq:; not part of the model)", "",
               "| hypothesis | rule | train P (onsets) | val P (onsets) | test P (onsets) | test event P / R / FA/min | "
               + ("val P per environment | " if len(inv_envs) > 1 else "")
               + " | ".join(cz_) + " |", "|---|---|---|---|---|---|" + "---|" * (len(cz_) + (len(inv_envs) > 1))]
        for h in hyp_rep:
            if "missing" in h:
                md.append(f"| {h['name']} | {h['rule']} | missing {h['missing']} |" + " |" * (4 + len(cz_)))
                continue
            md.append(f"| {h['name']} | `{h['rule']}` | " + " | ".join(
                f"{h[s_]['precision']:.2f} ({h[s_]['onsets']}/{h[s_]['of']})" for s_ in ("train", "val", "test"))
                + (" | {:.2f} / {:.2f} / {:.2f}".format(*h["event"]) if "event" in h else " | -")
                + (" | " + "; ".join(f"{e}: {p_:.2f} ({o_} on, {r_:.0f} rows)" for e, (p_, o_, r_)
                                     in h["val_env"].items()) if "val_env" in h else "")
                + " | " + " | ".join(f"{h['by_cause'][c][0]}/{h['by_cause'][c][1]}" for c in cz_) + " |")
        md.append("")
    md += ["## Self-check: the injected rules written in the primitives", "",
           "| rule | form | train P (onsets) | val P (onsets) | test P (onsets) | its cause's test onsets covered | kept |",
           "|---|---|---|---|---|---|---|"]
    for c in canon:
        if "form" in c and "missing" in c:
            md.append(f"| {c['rule']} | {c['form']} | missing atoms {c['missing']} | | | | |")
        elif "form" in c:
            md.append(f"| {c['rule']} | {c['form']} | " + " | ".join(
                f"{c[s]['precision']:.2f} ({c[s]['onsets']})" for s in ("train", "val", "test"))
                      + f" | {c['cause_onsets_covered'][0]}/{c['cause_onsets_covered'][1]} | {c['kept']} |")
    md.append("")
    for c in canon:
        if "best kept rule" in c:
            md.append(f"- {c['rule']}: best kept rule on its onsets `{c['best kept rule']}` covers "
                      f"{c['its cause onsets'][0]}/{c['its cause onsets'][1]}; all kept rules "
                      f"{c['all kept rules'][0]}/{c['all kept rules'][1]}")
    if (truth or inv or ac) and len(kept):
        wj = [j for j in range(len(kept)) if any(names[a].startswith(("wq:", "bk:", "inv")) or ":c:" in names[a]
                                                 for a in rules[kept[j]])]
        wj.sort(key=lambda j: -xcov[j].sum())
        md += ["", "## Kept rules with a truth concept / background knowledge / invented predicate (by test onsets, "
                   "first 25)", "",
               "| rule | val P | test P | test onsets | main causes |", "|---|---|---|---|---|"]
        for j in wj[:25]:
            cs = Counter(tcause[o] for o in np.nonzero(xcov[j])[0])
            tot = sum(cs.values())
            mc = ", ".join(f"{c} {v / tot:.0%}" for c, v in cs.most_common(2)) if tot else "-"
            md.append(f"| {text(rules[kept[j]])} | {vprec[kept[j]]:.2f} | "
                      f"{xpc[j] / max(xpc[j] + w * xnc[j], 1e-9):.2f} | {int(xcov[j].sum())} | {mc} |")
    md += ["", f"## Kept rules (by test onsets; first {args.pr_show})", "",
           "| # | rule | val P | test P | test onsets | main causes |", "|---|---|---|---|---|---|"]
    order = np.argsort(-xcov.sum(1)) if len(kept) else []
    for rank, j in enumerate(order[:args.pr_show]):
        i = kept[j]
        cs = Counter(tcause[o] for o in np.nonzero(xcov[j])[0])
        tot = sum(cs.values())
        main = ", ".join(f"{c} {v / tot:.0%}" for c, v in cs.most_common(2)) if tot else "-"
        tp = xpc[j] / max(xpc[j] + w * xnc[j], 1e-9)
        md.append(f"| {rank + 1} | {text(rules[i])} | {vprec[i]:.2f} | {tp:.2f} | {int(xcov[j].sum())} | {main} |")
    if tr_rows:                 # --pr_trace
        nm_ = lambda a: names[a]

        def search_txt(sr):
            out = []
            for a, v in (sr.get("singles") or {}).items():
                out.append(f"{nm_(int(a))}: " + (f"rank {v['rank']}/{v['of']} (lb {v['lb']:.2f}, "
                                                 f"{v['train_onsets']} on)" if v["candidate"] else
                                                 f"no candidate ({v['train_onsets']} on)"))
            for v in sr.get("parents") or []:
                out.append("parent " + " & ".join(nm_(a) for a in v["parent"]) + ": "
                           + ("in beam" if v["in_beam"] else (f"not in beam (rank {v['rank']}/{v['of']})"
                                                              if v["candidate"] else "no candidate")))
            for v in sr.get("children") or []:
                out.append(f"child of " + " & ".join(nm_(a) for a in v["parent"]) + ": "
                           + (v["why_not"] or f"rank {v['child_rank']}/{v['of']}"
                              + (f", {v['rank_undominated']}/{v['of_undominated']} undominated"
                                 if v.get("of_undominated") is not None else "")
                              + f" ({'chosen' if v['chosen'] else 'not chosen'}"
                              + (", a cluster seed" if v.get("seed") else "") + ")"))
            return "<br>".join(out) or "-"
        md += ["", f"## Trace of given rules (--pr_trace {Path(args.pr_trace).name}): where they drop out", "",
               f"Beam {args.pr_beam}, children {args.pr_children} per parent, min onsets {args.pr_min_onsets}; keep: "
               f"val precision >= {args.pr_min_prec}, >= {args.pr_min_val_onsets} val onsets, significant; pruning: "
               f"Jaccard >= {args.pr_jaccard} with a kept rule of a higher bound.", "",
               "| rule | train P (on) | val P (on) | search | candidate | keep test | kept | dropped by |",
               "|---|---|---|---|---|---|---|---|"]
        for r in tr_rows:
            if r["missing"]:
                md.append(f"| {r['name']}: {r['rule']} | missing {r['missing']} | | | | | | |")
                continue
            kp = r.get("keep")
            kt = "-" if kp is None else ("pass" if kp["pass"] else "fail: " + ", ".join(
                k for k in ("val_prec_ok", "val_onsets_ok", "significant", "env_ok") if not kp[k]))
            pb = r.get("pruned_by")
            pbt = "-" if not pb else (f"{pb['reason']}: `{pb['rule']}` (val P {pb['its_val_prec']:.2f}, bound "
                                      f"{pb['its_bound']:.2f} vs own {pb['own_bound']:.2f}"
                                      + (f", Jaccard {pb['jaccard']:.2f}" if pb["jaccard"] is not None else "") + ")")
            md.append(f"| {r['name']}: `{r['rule']}` | {r['train'][0]:.2f} ({r['train'][1]}) | {r['val'][0]:.2f} "
                      f"({r['val'][1]}) | {search_txt(r['search'])} | {'yes' if r['candidate'] else 'no'} | {kt} | "
                      f"{'yes' if r.get('kept') else 'no'} | {pbt} |")
        for r in tr_rows:       # (2026-12-10) how many clusters the traced rule's siblings form
            for v in (r.get("search") or {}).get("children") or []:
                if not v.get("clusters"):
                    continue
                par_ = " & ".join(nm_(a) for a in v["parent"])
                md += ["", f"### Clusters of the undominated children of `{par_}` (traced: {r['name']})", "",
                       "By train onsets. contain: seed = the widest unassigned child, members have >= t of their "
                       "onsets inside it; jaccard: the same seeds, Jaccard >= t; link: connected components of "
                       "Jaccard >= t (loosest). Traced child: size of its cluster, seed?, children with a higher bound "
                       "in it, larger clusters.", "",
                       "| children | method | t | clusters | singletons | largest 3 (size: seed, onsets, train P) | "
                       "traced child's cluster |", "|---|---|---|---|---|---|---|"]
                for c_ in v["clusters"]:
                    lg = "<br>".join(f"{g['size']}: `{' & '.join(nm_(a) for a in v['parent'])} & {nm_(g['seed'])}`"
                                     f" ({g['onsets']}, {g['prec']:.2f})" for g in c_["largest"])
                    tg_ = c_.get("target")
                    tt = "-" if not tg_ else (f"size {tg_['size']}, {'seed' if tg_['seed'] else 'member'}, "
                                              f"{tg_['rank_in']} better in it, {tg_['cluster_rank']} larger clusters")
                    md.append(f"| {c_['population']} ({c_['n']}) | {c_['method']} | {c_['t']} | {c_['clusters']} | "
                              f"{c_['singletons']} | {lg} | {tt} |")
    if env_rep is not None:     # rule-level invariance (--pr_envs)
        E_ = env_rep["envs"]
        md += ["", f"## Environments (--pr_envs; rule-level invariance)", "",
               f"Val onsets per environment: " + ", ".join(f"{e} {n}" for e, n in zip(E_, env_rep["n_on"]))
               + f". {env_rep['rejected']} candidates that passed the pooled keep test fail in an environment (Wilson "
               f"upper bound of the precision < {args.pr_min_prec} on >= {args.pr_env_min_rows:g} weighted val rows).",
               "", "Kept rules (by test onsets, first 25): val precision (onsets) per environment", "",
               "| rule | " + " | ".join(E_) + " | test onsets |", "|---|" + "---|" * (len(E_) + 1)]
        for j in (np.argsort(-xcov.sum(1))[:25] if len(kept) else []):
            i = kept[j]
            md.append(f"| {text(rules[i])} | " + " | ".join(
                (f"{env_rep['prec'][k][i]:.2f} ({int(env_rep['on'][k][i])})" if env_rep["rows"][k][i] > 0 else "-")
                for k in range(len(E_))) + f" | {int(xcov[j].sum())} |")
        bad_ = np.nonzero(env_rep["bad"] & (vprec >= args.pr_min_prec))[0]
        bad_ = bad_[np.argsort(-von[bad_])][:15]
        md += ["", "Rejected by an environment (passed the pooled precision; by val onsets, first 15)", "",
               "| rule | " + " | ".join(E_) + " |", "|---|" + "---|" * len(E_)]
        for i in bad_:
            md.append(f"| {text(rules[i])} | " + " | ".join(
                (f"{env_rep['prec'][k][i]:.2f} ({int(env_rep['on'][k][i])})" if env_rep["rows"][k][i] > 0 else "-")
                for k in range(len(E_))) + " |")
    if exc_rep is not None:     # default rules with exceptions (--pr_exceptions)
        rix = {tuple(r): i for i, r in enumerate(rules)}
        dflt = {r: d for d, r in exc_rep["pairs"]}
        ej = [j for j in range(len(kept)) if tuple(rules[kept[j]]) in dflt]
        ej.sort(key=lambda j: -xcov[j].sum())
        md += ["", f"## Default rules with exceptions (--pr_exceptions; {exc_rep['defaults']} defaults tried, "
                   f"{exc_rep['rules']} candidates, {len(ej)} kept; by test onsets, first 25)", "",
               "| rule with exceptions | default | default val P | val P | test P | test onsets | main causes |",
               "|---|---|---|---|---|---|---|"]
        for j in ej[:25]:
            i = kept[j]
            d = dflt[tuple(rules[i])]
            cs = Counter(tcause[o] for o in np.nonzero(xcov[j])[0])
            tot = sum(cs.values())
            main = ", ".join(f"{c} {v / tot:.0%}" for c, v in cs.most_common(2)) if tot else "-"
            dp = f"{vprec[rix[d]]:.2f}" if d in rix else "-"
            md.append(f"| {text(rules[i])} | {text(d)} | {dp} | {vprec[i]:.2f} | "
                      f"{xpc[j] / max(xpc[j] + w * xnc[j], 1e-9):.2f} | {int(xcov[j].sum())} | {main} |")
    md += ["", "## Discovered predicates: primitive kinds used by the kept rules", "",
           "| kind (group.selector:primitive) | uses |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in kinds.most_common(30)]
    md += ["", "Top atoms (uses, test onsets of their rules):", ""]
    md += [f"- {n}: {use[n]} rules, {use_on[n]} onsets" for n, _ in use.most_common(30)]
    rd_ = (inv_rep or {}).get("rule_diag")
    if rd_ and rd_["rules"]:        # (2026-12-16) R's truth tables (val): 1 = the literal holds, in the literal order
        md += ["", "## R diagnosis: truth table of each rule's literals (val rows; prec, positive rows)", ""]
        for rec in rd_["rules"]:
            md.append(f"- {rec['rule']}: " + "; ".join(
                f"{x['pattern']} {x['prec']:.2f} ({x['pos']})" for x in rec["table"].get("val", []) if x["pos"] + x["neg"]))
    sd_ = (inv_rep or {}).get("r_select_diag")
    if sd_ and sd_.get("rules") is not None:    # (2026-12-16) why R misses onsets (diagnosis only)
        md += ["", f"## R selection diagnosis (hp {sd_['hp']}, R {sd_['R_rules']} rules from {sd_['R_source']}; "
                   f"greedy stop: {sd_['stop']})", "",
               f"Val: {sd_['val_onsets']} onsets, R covers {sd_['val_covered']}; the missed ones by the reason of their "
               f"best kept rule (highest val event precision): "
               + "; ".join(f"{k}: {v}" for k, v in sd_["val_missed_by"].items()) + ".",
               "", f"Test (reported only): {sd_['test_onsets']} onsets, R covers {sd_['test_covered_by_R']}; the missed "
               f"ones by the listed rules: " + "; ".join(f"{k}: {v}" for k, v in sd_["test_missed_by"].items()) + ".", "",
               "| rule | why not in R | val event P | val new / onsets | videos | val FA/min | union P if added | "
               "test event P | test new / onsets | test FA/min |", "|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['rule']} | {r['reason']} | {r['val_event_precision']:.2f} | {r['val_new']} / {r['val_onsets']} | "
               f"{r['val_videos']} | {r['val_fa_min']:.2f} | "
               f"{'-' if r['union_precision_if_added'] is None else format(r['union_precision_if_added'], '.2f')} | "
               f"{r['test_event_precision']:.2f} | {r['test_new']} / {r['test_onsets']} | {r['test_fa_min']:.2f} |"
               for r in sd_["rules"]]
    tag_ = ("_truth" if truth and truth["cands"] else "") + ("_bk" if bk else "") + ("_inv" if inv else "") \
        + (f"_w{WINDOW}" if args.pr_window > 0 else "") \
        + ("_ac" if ac else "") \
        + ("_cl" if extra else "") \
        + (("_ag" + ("_abk" if abk_on else "")) if ah is not None else "") \
        + (f"_ml{MIN_LEAD}" if MIN_LEAD else "") \
        + (f"_d{LABEL_DELAY}" if LABEL_DELAY else "") \
        + ("_hd" if HEADING and W3D else "") \
        + ("_ts" if TWO_SIDED else "") + ("_ta" if TRACK_AGE else "") + ("_ek" if EGO_KIN else "") + ("_ey" if EGO_YAW else "") \
        + ("_wf" if args.pr_window_fix == "True" else "") \
        + ("_tp" if TEMPORAL else "") + ("_pp" if PAST_POSE else "") + ("_or" if ORDER else "") + ("_st" if args.pr_states else "") + ("_rp" if args.pr_r_pool == "True" else "") + ("_rl" if args.pr_rule_list == "True" else "") \
        + ("_rf" if REFINE else "") \
        + ("_nl" if args.pr_no_labels == "True" else "")
    out = config.sync_dir(args, "prim_rules" + tag_)
    (out / "prim_rules.md").write_text("\n".join(md) + "\n")
    if inv_rep and inv_rep.get("cascade_spec"):
        with open(out / "cascade_spec.json", "w") as fh:
            json.dump(inv_rep["cascade_spec"], fh)
        print(f"[Prim] cascade spec (agent rules R, {len(inv_rep['cascade_spec']['rules'])} rules): "
              f"{out}/cascade_spec.json", flush=True)
    with open(out / "prim_rules.json", "w") as fh:
        json.dump({"version": VERSION, "tag": args.pr_tag, "args": args_json(args), "fps": FPS,     # (2026-12-15)
                   "vocab": vocab, "n_atoms": len(names), "by_cause": dict(by_cause),
                   "ap_rules": ap_rules, "ap_gbm": ap_gbm, "counterex": cx_info, "gbm_int": gbm_int_info, "gbm_top": gbm_top, "refine": refine_rep, "rule_diag": inv_rep.get("rule_diag") if inv_rep else None, "r_select_diag": inv_rep.get("r_select_diag") if inv_rep else None, "baseline_model": args.pr_baseline_model, "precision": prec_rules, "canonical": canon,
                   "kept": [{"rule": text(rules[kept[j]]), "val_precision": float(vprec[kept[j]]),
                             "test_onsets": int(xcov[j].sum())} for j in range(len(kept))],
                   "invention": {k: {kk: vv for kk, vv in v.items() if kk not in ("per",)}
                                 for k, v in inv_rep.items() if k in ("p1", "M", "A", "B", "R")} if inv_rep else {},
                   "invented_texts": inv_rep.get("texts", {}), "gbm_events": inv_rep.get("gbm"),
                   "latent": inv_rep["latent"][1] if inv_rep.get("latent") else None,
                   "missed_train": inv_rep.get("missed_train"), "window": WINDOW, "hypotheses": hyp_rep, "interventional": int_rep, "int_request": int_request, "geo_cuts": {k_: list(globals()[k_]) for k_ in GEO_Q}, "atom_rates": atom_rates, "bind": bind_rep,
                   "audit": audit_rep, "trace": tr_rows,
                   "scorecards": {str(k): v for k, v in ((inv_rep.get("scorecards") or {}).get("cards") or {}).items()},
                   "onset_cases": inv_rep.get("onset_cases"), "timing": inv_rep.get("timing"),
                   "rule_list": inv_rep.get("rule_list"), "rules_export": inv_rep.get("rules_export"), "gbm_export": gbm_export, "lit_test": inv_rep.get("lit_test"),
                   "abstract": inv_rep.get("abstract"),
                   "video_events": {k: v for k, v in (inv_rep.get("video_events") or {}).items()},
                   "ext": inv_rep.get("ext"), "R_events": {k: v for k, v in (inv_rep.get("R") or {}).items()
                                                           if k in ("event_precision", "event_recall", "fa_per_min")},
                   "budgets": {str(B): row for B, row in (inv_rep.get("budgets") or {}).items()},
                   "horizon": {k: {"ev": {str(L): v for L, v in h_["ev"].items()}, "n": h_["n"], "risk": h_["risk"],
                                   "warn": h_["warn"]} for k, h_ in (inv_rep.get("horizon") or {}).items()},
                   "time_s": {"extraction": t_ex, "search": t_se, "invention": t_inv, "total": t_all}}, fh, indent=1,
                  default=str)
    print("\n".join(md))
    print(f"[Prim] {out}/prim_rules.md / .json")


if __name__ == "__main__":
    main()
