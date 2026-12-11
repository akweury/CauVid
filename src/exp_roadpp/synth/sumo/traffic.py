"""Random traffic of one simulation: vehicles of the roadpp agent classes on random routes, each with
its own sampled driver (vType), pedestrians walking between random arms, and the ego (a Car) that
departs after the warm-up. Class names are the roadpp agent labels."""
import re
from xml.sax.saxutils import quoteattr

from src.exp_roadpp.synth.sumo import scenario

# agent label: SUMO vClass, share of the vehicles (roughly the roadpp mix: mostly cars), length, width, height (m), max speed (m/s), accel, decel
VEHICLE_CLASSES = {
    "Car":    ("passenger",  0.78,  4.5, 1.8, 1.5, 16.0, 2.6, 4.5),
    "MedVeh": ("delivery",   0.10,  6.0, 2.1, 2.5, 14.0, 2.0, 4.0),
    "LarVeh": ("truck",      0.04, 10.0, 2.5, 3.5, 13.0, 1.3, 4.0),
    "Bus":    ("bus",        0.04, 12.0, 2.5, 3.2, 13.0, 1.2, 4.0),
    "Cyc":    ("bicycle",    0.02,  1.6, 0.6, 1.7,  5.5, 1.2, 3.0),
    "Mobike": ("motorcycle", 0.02,  2.0, 0.8, 1.5, 16.0, 3.0, 6.0),
}


def set_class_shares(shares):
    """Override the vehicle class shares ({"Bus": 0.10, ..}; the others keep theirs, `rng.choices` normalizes):
    rare classes made more frequent so that their heads get enough onsets (2026-11-24: Bus / Cyc / Mobike heads
    had 1-3 onsets in the evaluation half of sumo_maps_v7). Call before the worker pool forks."""
    for cls, share in shares.items():
        if cls not in VEHICLE_CLASSES:
            raise ValueError(f"unknown vehicle class {cls!r}; known: {list(VEHICLE_CLASSES)}")
        VEHICLE_CLASSES[cls] = (VEHICLE_CLASSES[cls][0], float(share)) + VEHICLE_CLASSES[cls][2:]


PED_SIZE = (0.5, 0.5, 1.75)             # length, width, height
TL_SIZE = (0.4, 0.4, 1.0)               # signal head; its bottom at TL_BOTTOM
TL_BOTTOM = 4.0

# Vehicles (the ego too) depart in a random lane, so those in the wrong lane for their turn change lanes
# before the junction (natural rule N2: Mov -> MovRht -> TurRht); with "best" they started in the turn lane.
DEFAULTS = {
    "vehicle_rate": 0.8,        # vehicles per s entering the network (all routes)
    "person_rate": 0.15,        # pedestrians per s
    "warmup": 60.0,             # s before the ego departs
    "duration": 60.0,           # s of traffic generated after the warm-up
    "ego_straight": False,      # the ego only drives straight through the junction (L0 curriculum, 2026-12-03)
    "lead_only": False,         # no traffic but one lead vehicle ahead of the ego on its first edge (L0 + lead, 2026-12-07)
    "lead_gap_s": (1.5, 5.0),   # s the lead departs before the ego (uniform): ~10-60 m ahead
    "lead_same_route": 0.5,     # share of leads on the ego's route (else another route from the same edge)
    "leads": (0, 0),            # scripted scene (2026-12-07): this many vehicles (uniform in [lo, hi]) ahead of the ego
    "cross": (0, 0),            # ... and this many on the other incoming arms (left / right / opposite)
    "cross_t": (-3.0, 10.0),    # s after the ego departs that a cross vehicle departs (it meets the ego near the junction)
    "ped_scene": None,          # scripted pedestrian scene (2026-12-08): cross / side / turn / mix (one pedestrian)
    "bike_scene": None,         # scripted two-wheeler scene (2026-12-08): along / cross / hook / mix (one vehicle)
    "bike_class": "Cyc",        # ... a bicycle (Cyc) or a motorbike (Mobike)
    "confound": None,           # controlled confounding (2026-12-08): rho = P(distractor | cause) in the train videos
    "confound_role": None,      # per video (params): train / ind / flip
    "confound_do": None,        # per video (params): True / False forces the distractor (an intervention), None: drawn
    "confound_kind": "stop",    # stop: pair 1 (must stop vs a sidewalk pedestrian); pedped: B1; pedwait: B1b (2026-12-10);
                                # vehveh: V1 (2026-12-11, lead car brakes vs a truck braking in the adjacent lane)
    "vehveh_gap_s": (2.5, 4.0), # V1: s the lead car "vehc" (and the truck "vehd") depart before the ego (small run 1:
                                # 1.5-3 s; the ego now keeps tau 2 s, so the lead starts farther ahead)
    "v1g": {"p_lead_brake": 0.6, "p_close": 0.7, "close_s": (3.0, 3.8), "far_s": (5.8, 7.0)},
                                # (small run 2, sumo_confg_t2: close 2.5-3.3 s -> ~29 m, the truck's Brake in
                                # [o-2 s, o-0.5 s] before only 0.43 of the brakes (median 0.5 s before): car following
                                # still brakes the ego early; now ~33-42 m, the R3 gate 50 m, far ~63-77 m)
                                # (small run 1, sumo_confg_t: close 2.0-2.8 s -> ~26 m, car following braked the ego
                                # ~0.3 s after the lead, before any Brake label could be used; far 4.5-6.0 s -> 14-30%
                                # of the far leads were <= 45 m at the trigger, so the ego braked by R3 although E was
                                # drawn false)
                                # V1g (2026-12-11, graded V1): the lead car brakes with p_lead_brake; it departs close
                                # (close_s before the ego, ~28-38 m: the ego's R3 fires) with p_close, else far (far_s,
                                # ~58-72 m: beyond rules.V1G r3_max_gap_m, no ego brake). Event E = brake & close
    "confound_ps": None,        # V1g / V2: P_s = P(E | D) in train; rho = R_s = P(D | E)
    "confound_do_cause": None,  # V2 (per video, params): True / False forces the cause (the ego's red), None: drawn
    "tlv": {"d0": (45.0, 65.0), "lead_m": (8.0, 22.0), "min_dd": 25.0, "p_cause": 0.5, "speed_factor": 0.9},
                                # V2 (2026-12-11, confound_kind "tlveh"): the lights switch when the ego is d0 m before its
                                # stop line (rules.TLV); the oncoming car "vehd" is then planned lead_m closer to its own
                                # stop line (>= min_dd): SUMO's drivers brake late (at ~v^2 / 2b), so its Brake comes
                                # 0.5-2 s before the ego's. C = the ego's red (p_cause); D = the oncoming red
    "pedped_t": (-6.0, -3.0),   # B1: s before the ego reaches the stop line that pedc steps onto the crossing
    "pedwait_t": (5.0, 8.0),    # B1b: s before the ego reaches the stop line that pedd should reach the corner
                                # (planned). Small runs 2026-12-10: (1, 4) -> Wait2X before 0.02 of the brakes, it came
                                # ~3 s late; (4.5, 7.5) -> 0.12, the ego's arrival varies too much for a schedule. Now
                                # it comes early and waits (ped_wary: jmTimegapMinor 20 s) until the ego has passed;
                                # (6, 10) + a 5-10 m walk -> 0.21; run 4: it starts 0.5-1.5 m from the corner.
}
# controlled confounding, pair 1: the cause C = the ego must stop at the junction (all-way stop, or the side road of a
# priority junction; the ego drives straight, no other traffic); the distractor D = one pedestrian walking along a
# sidewalk of the ego's approach arm near the junction, never crossing (no cause of any brake). P(D | C), P(D | not C):
# train (rho, 1 - rho), ind (0.5, 0.5: C and D independent), flip (1 - rho, rho)
CONF_ROLES = {"train": 0.8, "ind": 0.1, "flip": 0.1}
# B1, same-class confounding (2026-12-10, confound_kind "pedped"): the cause C = a pedestrian "pedc" crossing the ego's
# approach or exit arm, timed to meet the ego (the injected R1: the driver brakes after it sees a pedestrian start to
# cross), drawn with p = 0.5; the distractor D = a pedestrian "pedd" on the sidewalk next to the junction, never
# crossing (distractor_item). The ego drives straight on the main road of a priority junction: no stop brakes.


def confound_probs(rho, role):
    return {"train": (rho, 1.0 - rho), "ind": (0.5, 0.5), "flip": (1.0 - rho, rho)}[role]


def v1g_event_p(p=None):
    """V1g: P(E) of a video, E = the lead car brakes and is close."""
    g = (p or DEFAULTS)["v1g"]
    return g["p_lead_brake"] * g["p_close"]


def confound_probs_g(r_s, p_s, role, p_e):
    """(2026-12-11, V1g) (P(D | E), P(D | not E)) with D = the truck brakes, E = the ego's brake event, from the
    shortcut's recall R_s = P(D | E) and precision P_s = P(E | D) in train: P(D | not E) = R_s P(E) (1 - P_s) /
    (P_s (1 - P(E))). (1, 1) is V1's rho 1. ind: independent (0.5, 0.5); flip: (1 - a, 1 - b)."""
    a = float(r_s)
    b = 0.0 if p_s >= 1.0 else min(1.0, a * p_e * (1.0 - p_s) / (max(p_s, 1e-9) * (1.0 - p_e)))
    return {"train": (a, b), "ind": (0.5, 0.5), "flip": (1.0 - a, 1.0 - b)}[role]


def distractor_item(rng, p, spec, ego_route, pid="ped"):
    """The confounding pair's distractor: one pedestrian (id "ped") walking back and forth on a sidewalk 2-12 m from
    the junction, ahead of the ego for its whole approach (v2, 2026-12-09: v1 placed it 5-45 m before the junction,
    so at the brake it was mostly behind the ego - in view before 41% of the brakes). The two sidewalks that start at
    the junction (exact positions): the far side of the ego's approach road (C2<in>) or the near side of its exit road
    (C2<out>). It never crosses; present from 10 s before the ego departs to ~45 s after."""
    a_in, a_out = ego_route[0][:-2], ego_route[1][2:]
    edge = rng.choice([f"C2{a_in}", f"C2{a_out}"])
    lo, hi = sorted((rng.uniform(2.0, 5.0), rng.uniform(9.0, 12.0)))
    first, second = (lo, hi) if rng.random() < 0.5 else (hi, lo)
    t0 = p["warmup"] - 10.0
    stages = "".join(f'<walk from="{edge}" to="{edge}" arrivalPos="{second if k % 2 == 0 else first:.1f}"/>'
                     for k in range(8))                     # ~8 x 7 s back and forth
    return t0, f'<person id="{pid}" depart="{t0:.1f}" departPos="{first:.1f}">{stages}</person>'


def pedc_item(rng, p, spec, ego_route):
    """B1's cause (2026-12-10): pedestrian "pedc" crossing the ego's approach or exit arm, already on the crossing
    3-6 s before the ego reaches the stop line, so that the ego sees it start to cross (the injected R1). The first
    B1 run used ped_item(kind="cross"): on the main road the crossing has no priority, the pedestrian waited for the
    ego to pass, and R1 fired in 1 of 155 cause videos. So: a person type that does not yield to vehicles
    (ped_bold, jmIgnoreFoeProb 1), starting 1-3 m before the crossing. (depart time, xml)."""
    arms = (spec or scenario.DEFAULT_SPEC)["arms"]
    a_in, a_out = ego_route[0][:-2], ego_route[1][2:]
    sp = (spec or scenario.DEFAULT_SPEC).get("speed", scenario.SPEED)
    t_arr = p["warmup"] + arms[a_in]["length"] / max(sp, 1.0)          # the ego near the stop line
    r_arm = rng.random()
    # B1b (pedwait, 2026-12-10): the cause only crosses the exit arm. With it on the approach arm the ego sometimes
    # stopped before the approach crossing; the waiting distractor then crossed in front of the stopped ego and
    # triggered a second R1 brake (do-pairs: 7 of 39 pairs with a brake had one more brake with the distractor).
    # On the exit arm the ego stops, if at all, beyond the distractor's crossing.
    arm = a_out if p.get("confound_kind") == "pedwait" or r_arm >= 0.5 else a_in
    L = max(30.0, arms[arm]["length"] - 20.0)
    if rng.random() < 0.5:          # from the incoming edge's sidewalk end (at the junction) over to the other side
        frm, dpos, to, apos = f"{arm}2C", L - rng.uniform(1, 3), f"C2{arm}", rng.uniform(3, 15)
    else:
        frm, dpos, to, apos = f"C2{arm}", rng.uniform(1, 3), f"{arm}2C", L - rng.uniform(3, 15)
    t0 = t_arr + rng.uniform(*p["pedped_t"]) - 1.5                   # ~1.5 s to walk onto the crossing
    return t0, (f'<person id="pedc" type="ped_bold" depart="{t0:.1f}" departPos="{dpos:.1f}"><walk from="{frm}" '
                f'to="{to}" arrivalPos="{apos:.1f}"/></person>')


_EDGE_LEN = {}


def with_edge_lengths(spec, net_file):
    """(2026-12-10) The spec plus {"edge_len": {edge id: length}} of the built network (cached per net file): the
    spec's arm length is not the edge length (netconvert cuts the junction); B1b's distractor must start at the
    true end of its edge (run 4: starting "1 m before the corner" by the arm length, it was still ~10 m away)."""
    if spec is None or net_file is None:
        return spec
    key = str(net_file)
    if key not in _EDGE_LEN:
        import xml.etree.ElementTree as ET
        lens = {}
        for e in ET.parse(key).getroot().iter("edge"):
            if e.get("function") == "internal":
                continue
            ln = e.find("lane")
            if ln is not None and ln.get("length"):
                lens[e.get("id")] = float(ln.get("length"))
        _EDGE_LEN[key] = lens
    return {**spec, "edge_len": _EDGE_LEN[key]}


def waiter_item(rng, p, spec, ego_route, pid="pedd"):
    """B1b's distractor (2026-12-10, confound_kind "pedwait"): a polite pedestrian on the sidewalk of the ego's
    approach edge walks to the crossing of that arm and reaches the corner (pedwait_t) before the ego reaches the stop
    line. A wary person type (jmTimegapMinor 20 s): on the main road the crossing has no priority, so it waits
    (Wait2X) while the ego approaches and crosses behind it, out of the front camera: it never triggers R1. Its salient cue (a pedestrian
    waiting at the crossing) falls in the same window as the cause's crossing start. (depart time, xml)."""
    arms = (spec or scenario.DEFAULT_SPEC)["arms"]
    a_in = ego_route[0][:-2]
    sp = (spec or scenario.DEFAULT_SPEC).get("speed", scenario.SPEED)
    t_arr = p["warmup"] + arms[a_in]["length"] / max(sp, 1.0)          # the ego near the stop line
    L = ((spec or {}).get("edge_len") or {}).get(f"{a_in}2C") or max(30.0, arms[a_in]["length"] - 20.0)
    walk = rng.uniform(0.5, 1.5)                    # m to the corner: (run 3) a 5-10 m walk made the arrival vary
    t0 = max(p["warmup"] + 1.0, t_arr - rng.uniform(*p["pedwait_t"])) - walk / 1.3   # after the ego departs: with
    # no vehicle approaching it would cross at once instead of waiting
    return t0, (f'<person id="{pid}" type="ped_wary" depart="{t0:.1f}" departPos="{L - walk:.1f}"><walk from="{a_in}2C" '
                f'to="C2{a_in}" arrivalPos="{rng.uniform(3, 15):.1f}"/></person>')


CONF_KINDS = ("stop", "pedped", "pedwait", "vehveh", "vehvehg", "tlveh")
DET_KINDS = ("pedped", "pedwait", "vehveh", "vehvehg", "tlveh")     # do-pairs need a deterministic ego, keyed draws
VEH_KINDS = ("vehveh", "vehvehg")       # V1 and V1g (graded): the lead car "vehc" and the truck "vehd"
SCRIPT_KINDS = VEH_KINDS + ("tlveh",)   # a scene script of the rule engine (rules.RuleEngine script); V2: the lights


def _vtype_det(type_id, cls, speed_factor=0.9):
    """(2026-12-11, V1) a vType without random draws (no rng consumed) and with deterministic driving (sigma 0,
    speedDev 0): the cause and the distractor vehicles of V1 behave the same in both arms of a do-pair."""
    vclass, _share, length, width, height, vmax, accel, decel = VEHICLE_CLASSES[cls]
    attrs = {"id": type_id, "vClass": vclass, "length": length, "width": width, "height": height, "maxSpeed": vmax,
             "accel": accel, "decel": decel, "sigma": 0, "tau": 1.2, "minGap": 2.5, "speedFactor": speed_factor,
             "speedDev": 0}
    return "<vType " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in attrs.items()) + "/>"


def vehc_item(rng, p, ego_route, brakes, gap_s=None):
    """V1's cause (2026-12-11): the lead car "vehc" in the ego's lane (lane 1), 1.5-3 s ahead; it is in every video,
    it brakes once (the rule engine's V1 script, `rules.V1`) only if `brakes` - its type id ends in "B" then (the
    engine reads it). The ego follows it and brakes by R3. gap_s: the departure gap range (V1g: close / far; default
    vehveh_gap_s). (vType xml, (depart time, xml))."""
    t0 = p["warmup"] - rng.uniform(*(gap_s or p["vehveh_gap_s"]))
    tid = f"Car__vehc{'B' if brakes else 'N'}"
    return _vtype_det(tid, "Car"), (t0, f'<vehicle id="vehc" type="{tid}" depart="{t0:.1f}" departLane="1" '
                                         f'departSpeed="max"><route edges="{ego_route[0]} {ego_route[1]}"/></vehicle>')


def tlv_items(p, spec, ego_route, d0, lead_m, pid="vehd"):
    """V2's distractor (2026-12-11): the oncoming car "vehd" (a Car, deterministic driver) straight from the ego's
    exit arm to its entry arm, departing so that it is dd = max(d0 - lead_m, min_dd) m before its stop line when the
    ego is d0 m before its own (the trigger of rules.TLV; both at speed_factor x the speed limit from the insertion).
    No rng draws. (vType xml, (depart time, xml), dd)."""
    g = p["tlv"]
    sp_ = spec or scenario.DEFAULT_SPEC
    a_in, a_out = ego_route[0][:-2], ego_route[1][2:]
    opp = (f"{a_out}2C", f"C2{a_in}")
    lens = sp_.get("edge_len") or {}
    ln = lambda e, arm: lens.get(e, sp_["arms"][arm]["length"])
    v = g["speed_factor"] * sp_["speed"]
    dd = max(d0 - lead_m, g["min_dd"])
    t_tr = p["warmup"] + (ln(ego_route[0], a_in) - d0) / v
    t0 = max(0.0, t_tr - (ln(opp[0], a_out) - dd) / v)
    tid = "Car__vehd"
    return (_vtype_det(tid, "Car", g["speed_factor"]),
            (t0, f'<vehicle id="{pid}" type="{tid}" depart="{t0:.1f}" departLane="best" departSpeed="max">'
                 f'<route edges="{opp[0]} {opp[1]}"/></vehicle>'), dd)


def vehd_item(rng, p, ego_route, t_lead, pid="vehd", brakes=None):
    """V1's distractor (2026-12-11): a truck "vehd" in the lane left of the ego's (lane 2), departing with the lead
    car (+-0.5 s), so it drives next to it; when present it brakes at the moment the lead car would (the engine's V1
    script), whether the lead car does or not. It never enters the ego's lane (lane changes off), so it is no cause
    of an ego brake. brakes (V1g): the truck is in every video and brakes only if True (type id ends in "B" / "N",
    read by the engine); None (V1): present = brakes. (vType xml, (depart time, xml))."""
    t0 = t_lead + rng.uniform(-0.5, 0.5)
    tid = "LarVeh__vehd" if brakes is None else f"LarVeh__vehd{'B' if brakes else 'N'}"
    return _vtype_det(tid, "LarVeh"), (t0, f'<vehicle id="{pid}" type="{tid}" depart="{t0:.1f}" '
                                          f'departLane="2" departSpeed="max"><route edges="{ego_route[0]} '
                                          f'{ego_route[1]}"/></vehicle>')


PED_SCENES = ("cross", "side", "turn", "mix")
BIKE_SCENES = ("along", "cross", "hook", "mix")
LEAD_CLASSES = ("Car", "MedVeh", "LarVeh", "Bus")


def set_scene(leads=None, cross=None, lead_only=False, ped=None, bike=None, bike_class=None, confound=None,
              confound_kind=None, confound_ps=None):
    """A scripted scene of the junction layout (2026-12-07, the curriculum with vehicles only): `leads` / `cross` as
    "n" or "lo-hi" (vehicles ahead of the ego on its first edge / on the other incoming arms); lead_only = leads 1.
    Any scripted vehicle switches the random traffic and the pedestrians off."""
    rng_ = lambda x: (0, 0) if x in (None, "", 0) else (tuple(int(v) for v in str(x).split("-")) * 2)[:2]
    DEFAULTS["leads"] = (1, 1) if lead_only else rng_(leads)
    DEFAULTS["cross"] = rng_(cross)
    DEFAULTS["lead_only"] = bool(lead_only)
    if ped and ped not in PED_SCENES:
        raise ValueError(f"--ped_scene {ped!r}: one of {PED_SCENES}")
    DEFAULTS["ped_scene"] = ped or None
    if bike and bike not in BIKE_SCENES:
        raise ValueError(f"--bike_scene {bike!r}: one of {BIKE_SCENES}")
    if bike_class and bike_class not in ("Cyc", "Mobike"):
        raise ValueError(f"--bike_class {bike_class!r}: Cyc or Mobike")
    DEFAULTS["confound"] = None if confound is None else float(confound)
    if confound_kind and confound_kind not in CONF_KINDS:
        raise ValueError(f"--confound_kind {confound_kind!r}: one of {CONF_KINDS}")
    DEFAULTS["confound_kind"] = confound_kind or "stop"
    DEFAULTS["confound_ps"] = None if confound_ps is None else float(confound_ps)
    if DEFAULTS["confound_kind"] in ("vehvehg", "tlveh") and confound is not None and DEFAULTS["confound_ps"] is None:
        DEFAULTS["confound_ps"] = float(confound)        # V1g / V2 default: P_s = R_s (the diagonal of the grid)
    if confound is not None:            # the confounding pair: all-way stop / priority junctions, four arms
        scenario.CONTROLS = ({"priority": 1.0} if DEFAULTS["confound_kind"] in ("pedped", "pedwait") + VEH_KINDS else
                             {"priority": 0.5, "allway_stop": 0.5})       # B1: the ego on the main road, no stops
        scenario.P_THREE_ARMS = 0.0
        if DEFAULTS["confound_kind"] in VEH_KINDS:     # V1 / V1g: the truck drives in the lane left of the ego's
            scenario.LANES = {2: 0.6, 3: 0.4}
            # small run 2: on 8-11 s arms the brake came in the clip's first 2 s; longer arms (>= 130 m)
            scenario.APPROACH_S, scenario.MIN_ARM = (12.0, 16.0), 130.0
        if DEFAULTS["confound_kind"] == "tlveh":       # V2: one signalised 4-arm junction, 2 lanes, long arms
            scenario.CONTROLS = {"traffic_light": 1.0}
            scenario.LANES = {2: 1.0}
            scenario.APPROACH_S, scenario.MIN_ARM = (12.0, 16.0), 130.0
    DEFAULTS["bike_scene"] = bike or None
    DEFAULTS["bike_class"] = bike_class or "Cyc"
    if (max(DEFAULTS["leads"]) > 0 or max(DEFAULTS["cross"]) > 0 or DEFAULTS["ped_scene"] or DEFAULTS["bike_scene"]
            or DEFAULTS["confound"] is not None):
        DEFAULTS["vehicle_rate"] = DEFAULTS["person_rate"] = 0.0
        return True
    return False


def scripted(p):
    return (max(p.get("leads") or (0, 0)) > 0 or max(p.get("cross") or (0, 0)) > 0 or bool(p.get("ped_scene"))
            or bool(p.get("bike_scene")) or p.get("confound") is not None)


def bike_item(rng, p, all_routes, ego_route, kind):
    """One scripted two-wheeler (id "bike", class p["bike_class"]): along = ahead of the ego on its first edge (half
    on the ego's route); cross = on another incoming arm, reaching the junction near the ego; hook = ahead of the ego
    on its first edge going straight while the ego turns right (the right-hook conflict). -> (vType xml, item)."""
    cls = p.get("bike_class") or "Cyc"
    a_in = ego_route[0]
    same = [r for r in all_routes if r[0] == a_in]
    if kind == "cross":
        others = [r for r in all_routes if r[0] != a_in]
        route = rng.choice(others or all_routes)
        t0 = p["warmup"] + rng.uniform(*p["cross_t"])
    else:
        if kind == "hook":
            straight = [r for r in same if OPPOSITE.get(r[0][:-2]) == r[1][2:]]
            route = rng.choice(straight or same)
            t0 = p["warmup"] - rng.uniform(0.5, 3.0)
        else:
            route = ego_route if rng.random() < p["lead_same_route"] or not same else rng.choice(same)
            t0 = p["warmup"] - rng.uniform(*p["lead_gap_s"])
    vt = _vtype(f"{cls}__bike", cls, rng)
    return vt, (t0, f'<vehicle id="bike" type="{cls}__bike" depart="{t0:.1f}" departLane="best" '
                    f'departSpeed="max"><route edges="{route[0]} {route[1]}"/></vehicle>')


def turn_deg(spec, route):
    """The route's turn at the junction (deg, + left, - right) from the arm angles."""
    arms = (spec or scenario.DEFAULT_SPEC)["arms"]
    a, b = route[0][:-2], route[1][2:]
    heading_in = arms[a]["angle"] + 180.0           # driving from arm a towards the centre
    return ((arms[b]["angle"] - heading_in + 180.0) % 360.0) - 180.0


def ped_item(rng, p, spec, ego_route, kind, pid="ped"):
    """One scripted pedestrian (id "ped") for the ego's route: cross = over the crossing of the ego's approach or exit
    arm; side = along a sidewalk of the ego's approach / exit arm (never crossing); turn = over the crossing of the
    exit arm (the ego turns there). Timed to meet the ego near the junction: (depart time, xml)."""
    arms = (spec or scenario.DEFAULT_SPEC)["arms"]
    a_in, a_out = ego_route[0][:-2], ego_route[1][2:]
    sp = (spec or scenario.DEFAULT_SPEC).get("speed", scenario.SPEED)
    t_arr = p["warmup"] + arms[a_in]["length"] / max(sp, 1.0)          # the ego near the stop line
    elen = lambda arm: max(30.0, arms[arm]["length"] - 20.0)            # the edge (without the junction)
    if kind in ("cross", "turn"):
        arm = a_out if kind == "turn" or rng.random() < 0.5 else a_in
        L = elen(arm)
        if rng.random() < 0.5:          # from the incoming edge's sidewalk (its end at the junction) to the other side
            frm, dpos, to, apos = f"{arm}2C", L - rng.uniform(2, 12), f"C2{arm}", rng.uniform(3, 15)
        else:
            frm, dpos, to, apos = f"C2{arm}", rng.uniform(2, 12), f"{arm}2C", L - rng.uniform(3, 15)
        t0 = t_arr + rng.uniform(-10.0, 2.0)
    else:                               # along one sidewalk of the ego's arms, never crossing
        arm = rng.choice([a_in, a_out])
        edge = rng.choice([f"{arm}2C", f"C2{arm}"])
        L = elen(arm)
        x0, x1 = sorted(rng.sample([rng.uniform(5, L - 5) for _ in range(6)], 2))
        if x1 - x0 < 15:
            x0, x1 = max(5.0, x1 - 25.0), min(L - 5, x0 + 25.0)
        dpos, apos = (x0, x1) if rng.random() < 0.5 else (x1, x0)
        frm = to = edge
        t0 = t_arr + rng.uniform(-15.0, 5.0)
    xml = (f'<person id="{pid}" depart="{t0:.1f}" departPos="{dpos:.1f}"><walk from="{frm}" to="{to}" '
           f'arrivalPos="{apos:.1f}"/></person>')
    return t0, xml
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def ego_routes(all_routes, straight):
    """The ego's candidate routes: every route, or (straight) the opposite-arm ones (a T junction keeps its main
    road, so at least one pair stays)."""
    if not straight:
        return all_routes
    out = [(a, b) for a, b in all_routes if OPPOSITE.get(a[:-2]) == b[2:]]
    if not out:
        raise RuntimeError(f"no straight ego route among {all_routes}")
    return out


def agent_class(type_id):
    """The roadpp agent label of a vType / vehicle type id "<class>__<k>" (ego: "Car__ego")."""
    return type_id.split("__", 1)[0]


def _vtype(type_id, cls, rng):
    vclass, _share, length, width, height, vmax, accel, decel = VEHICLE_CLASSES[cls]
    attrs = {
        "id": type_id, "vClass": vclass, "length": length, "width": width, "height": height,
        "maxSpeed": vmax, "accel": round(accel * rng.uniform(0.8, 1.2), 2),
        "decel": round(decel * rng.uniform(0.9, 1.1), 2), "sigma": round(rng.uniform(0.2, 0.5), 2),
        "tau": round(rng.uniform(0.8, 1.6), 2), "minGap": round(rng.uniform(1.5, 3.0), 2),
        "speedFactor": round(min(1.25, max(0.75, rng.gauss(1.0, 0.1))), 3),
        "lcAssertive": round(rng.uniform(0.8, 1.5), 2),
    }
    return "<vType " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in attrs.items()) + "/>"


# Grids (long videos): traffic per junction, generated for the whole long clip; every vehicle drives a
# random walk (`scenario.random_walk`, which also applies R4), the ego a long one from a boundary arm.
GRID_DEFAULTS = {
    "vehicle_rate_per_junction": 0.15,  # vehicles per s and junction, departing on random edges into junctions
    "person_rate_per_junction": 0.08,   # pedestrians per s and junction, walking across one junction
    "warmup": 90.0,                     # s before the ego departs (the grid fills)
    "max_hops": (1, 5),                 # junctions a vehicle passes (uniform), then it leaves at the first chance
    "ego_tries": 2000,                  # random walks drawn until one stays inside for the clip
    "ego_route_share": 0.6,             # the ego's route: clip x speed limit x this (+100 m); shorter
}                                       # (stops make the drive longer) biases the turns less towards left
                                        # (0.8: P(L | L) ~0.6, R4 lift ~1.5 in sumo_long_test; 0.6: ~0.4)


def write_routes(route_file, rng, params=None, spec=None, clip_s=None):
    """Writes the route file of one simulation on the junction spec (`scenario`, default: the v0-v3
    junction) or grid spec (then clip_s: the long clip the ego's route must fill); returns
    {"ego_route": edges, "ego_depart": s}. The vehicle rate is per four arms (a T junction gets 3/4 of it)."""
    if scenario.is_grid(spec):
        if DEFAULTS.get("ego_straight"):
            raise ValueError("--ego_straight: junction layout only")
        return _write_grid_routes(route_file, rng, params, spec, clip_s)
    p = {**DEFAULTS, **(params or {})}
    arms = len((spec or scenario.DEFAULT_SPEC)["arms"])
    vehicle_rate = p["vehicle_rate"] * arms / 4
    end = p["warmup"] + p["duration"]
    classes = list(VEHICLE_CLASSES)
    shares = [VEHICLE_CLASSES[c][1] for c in classes]
    all_routes = scenario.routes(spec)
    types, items = [], []

    t, k = 0.0, 0
    while vehicle_rate > 0:                 # 0: no other vehicles (the ego alone; curriculum L0j, 2026-12-07)
        t += rng.expovariate(vehicle_rate)
        if t >= end:
            break
        cls = rng.choices(classes, shares)[0]
        type_id = f"{cls}__{k}"
        types.append(_vtype(type_id, cls, rng))
        a, b = rng.choice(all_routes)
        items.append((t, f'<vehicle id="v{k}" type="{type_id}" depart="{t:.1f}" departLane="random" '
                         f'departSpeed="max"><route edges="{a} {b}"/></vehicle>'))
        k += 1

    ped_kind = p.get("ped_scene")
    if ped_kind == "mix":
        ped_kind = rng.choice(["cross", "cross", "side", "turn"])
    bike_kind = p.get("bike_scene")
    if bike_kind == "mix":
        bike_kind = rng.choice(["along", "cross", "hook"])
    if ped_kind in ("cross", "side"):       # the pedestrian on the ego's path: the ego drives straight
        ego_route = rng.choice(ego_routes(all_routes, True))
    elif p.get("confound") is not None:    # the confounding pair: straight; on a priority junction main / side 50:50
        straight = ego_routes(all_routes, True)
        sp_ = spec or scenario.DEFAULT_SPEC
        if sp_.get("control") == "priority" and sp_.get("main"):
            on_main = [r for r in straight if r[0][:-2] in sp_["main"]]
            on_side = [r for r in straight if r[0][:-2] not in sp_["main"]]
            pedped_ = p.get("confound_kind") in DET_KINDS
            pool_ = (on_main if pedped_ or rng.random() < 0.5 else on_side) or straight
        else:
            pool_ = straight
        ego_route = rng.choice(pool_)
    elif ped_kind == "turn" or bike_kind == "hook":     # the ego turns right (else left, without a right turn)
        rights = [r for r in all_routes if turn_deg(spec, r) < -45]
        lefts = [r for r in all_routes if turn_deg(spec, r) > 45]
        ego_route = rng.choice(rights or lefts or all_routes)
    else:
        ego_route = rng.choice(ego_routes(all_routes, p.get("ego_straight")))
    types.append(_vtype("Car__ego", "Car", rng))
    if p.get("confound") is not None and p.get("confound_kind") in DET_KINDS:
        # (2026-12-10) do-pairs of B1 / B1b: an extra person shifts SUMO's random number stream, so the ego's
        # dawdling (sigma) and its drawn speed factor (speedDev) differed between the arms: in 13 of 44 B1 pairs
        # with a brake the brake count changed (conf2: 0 of 100; its stop brakes do not depend on timing). The
        # ego drives deterministically here (the values are still drawn, so the rng sequence is unchanged).
        types[-1] = re.sub(r'sigma="[^"]*"', 'sigma="0"', types[-1]).replace("/>", ' speedDev="0"/>')
        if p.get("confound_kind") == "tlveh":       # V2: the speed tlv_items plans with
            types[-1] = re.sub(r'speedFactor="[^"]*"', f'speedFactor="{p["tlv"]["speed_factor"]}"', types[-1])
        if p.get("confound_kind") in VEH_KINDS:     # V1: the ego as fast as the lead car (no closing in by speed)
            types[-1] = re.sub(r'speedFactor="[^"]*"', 'speedFactor="0.9"', types[-1])
            # and a long headway (small run 1: car following braked the ego right at the lead car's brake, before
            # R3's 0.5-1.5 s lag, so the truck's Brake label preceded only 0.49 of the brakes; as the shift ego)
            types[-1] = re.sub(r'tau="[^"]*"', 'tau="2.0"', types[-1])
    lane = "best" if p.get("lead_only") or scripted(p) else "random"
    if p.get("confound") is not None and p.get("confound_kind") in VEH_KINDS:
        lane = "1"                                  # V1: the ego in the right lane, behind the lead car
    items.append((p["warmup"], f'<vehicle id="ego" type="Car__ego" depart="{p["warmup"]:.1f}" departLane="{lane}" '
                                f'departSpeed="max"><route edges="{ego_route[0]} {ego_route[1]}"/></vehicle>'))
    leads = p.get("leads") or (0, 0)
    if p.get("lead_only") and max(leads) == 0:
        leads = (1, 1)
    n_lead = rng.randint(*leads) if max(leads) > 0 else 0
    t0 = p["warmup"]
    same = [r for r in all_routes if r[0] == ego_route[0]]
    for i in range(n_lead):             # vehicles ahead in the same direction, each 1.5-5 s before the one behind
        route = ego_route if rng.random() < p["lead_same_route"] or not same else rng.choice(same)
        lc = rng.choices(LEAD_CLASSES, [VEHICLE_CLASSES[c][1] for c in LEAD_CLASSES])[0]
        vid = "lead" if i == 0 else f"lead{i + 1}"          # "lead": the nearest (the lead scene's candidate)
        types.append(_vtype(f"{lc}__{vid}", lc, rng))
        t0 -= rng.uniform(*p["lead_gap_s"])
        items.append((t0, f'<vehicle id="{vid}" type="{lc}__{vid}" depart="{t0:.1f}" departLane="best" '
                          f'departSpeed="max"><route edges="{route[0]} {route[1]}"/></vehicle>'))
    cross = p.get("cross") or (0, 0)
    n_cross = rng.randint(*cross) if max(cross) > 0 else 0
    others = [r for r in all_routes if r[0] != ego_route[0]]
    for i in range(n_cross if others else 0):   # vehicles on the other arms, reaching the junction near the ego
        route = rng.choice(others)
        lc = rng.choices(LEAD_CLASSES, [VEHICLE_CLASSES[c][1] for c in LEAD_CLASSES])[0]
        vid = f"cross{i + 1}"
        types.append(_vtype(f"{lc}__{vid}", lc, rng))
        tc = p["warmup"] + rng.uniform(*p["cross_t"])
        items.append((tc, f'<vehicle id="{vid}" type="{lc}__{vid}" depart="{tc:.1f}" departLane="best" '
                          f'departSpeed="max"><route edges="{route[0]} {route[1]}"/></vehicle>'))

    if ped_kind:
        items.append(ped_item(rng, p, spec, ego_route, ped_kind))
    if bike_kind:
        vt_, it_ = bike_item(rng, p, all_routes, ego_route, bike_kind)
        types.append(vt_)
        items.append(it_)
    conf = None
    if p.get("confound") is not None:
        sp_ = spec or scenario.DEFAULT_SPEC
        pedped = p.get("confound_kind") in ("pedped", "pedwait")      # B1 / B1b: the cause is pedc
        vehveh = p.get("confound_kind") in VEH_KINDS                   # V1: the cause is the lead car's brake
        graded = p.get("confound_kind") == "vehvehg"
        tlv = p.get("confound_kind") == "tlveh"
        g_ = None
        if tlv:         # V2: C = the ego's light turns red at the trigger (else it stays green); keyed by the seed
            cause = rng.random() < p["tlv"]["p_cause"]
            d0_, lead_ = rng.uniform(*p["tlv"]["d0"]), rng.uniform(*p["tlv"]["lead_m"])
        elif graded:      # V1g: E = the lead car brakes AND is close (the ego's R3 fires only within r3_max_gap_m)
            lb_ = rng.random() < p["v1g"]["p_lead_brake"]
            close_ = rng.random() < p["v1g"]["p_close"]
            vt_c, item_c = vehc_item(rng, p, ego_route, lb_, p["v1g"]["close_s"] if close_ else p["v1g"]["far_s"])
            cause = lb_ and close_
            g_ = {"lead_brakes": bool(lb_), "close": bool(close_)}
            types.append(vt_c)
            items.append(item_c)
        elif vehveh:
            cause = rng.random() < 0.5
            vt_c, item_c = vehc_item(rng, p, ego_route, cause)
            types.append(vt_c)
            items.append(item_c)
        elif pedped:              # B1: the cause is a crossing pedestrian, drawn (before the distractor) with p = 0.5
            cause = rng.random() < 0.5
            item_c = pedc_item(rng, p, spec, ego_route)     # drawn either way: the same draws in both do arms
            types.append('<vType id="ped_bold" vClass="pedestrian" jmIgnoreFoeProb="1" jmIgnoreFoeSpeed="100" '
                         'speedDev="0"/>')        # (speedDev 0: the same walking speed in both do arms)
            if cause:
                items.append(item_c)
        else:
            cause = sp_.get("control") == "allway_stop" or (sp_.get("control") == "priority" and bool(sp_.get("main"))
                                                             and ego_route[0][:-2] not in sp_["main"])
        did_ = "pedd" if pedped else "vehd" if vehveh or tlv else "ped"
        d_item = waiter_item if p.get("confound_kind") == "pedwait" else distractor_item
        if vehveh:
            def d_item(rng_, p_, spec_, ego_route_, pid_, _t=item_c[0], brakes=None):
                vt_d, it_d = vehd_item(rng_, p_, ego_route_, _t, pid_, brakes)
                if vt_d not in types:
                    types.append(vt_d)
                return it_d
        if p.get("confound_kind") == "pedwait":     # a pedestrian that crosses only with a 20 s gap: it waits
            types.append('<vType id="ped_wary" vClass="pedestrian" jmTimegapMinor="20" impatience="0"/>')
        role = p.get("confound_role") or "train"
        pc, pn = confound_probs(float(p["confound"]), role)
        if graded or tlv:
            ps_ = p.get("confound_ps")
            pc, pn = confound_probs_g(float(p["confound"]), float(p["confound"] if ps_ is None else ps_), role,
                                      p["tlv"]["p_cause"] if tlv else v1g_event_p(p))
        dist = rng.random() < (pc if cause else pn)
        do_ = p.get("confound_do")
        if tlv:         # V2: the oncoming car is in every video; D = its light turns red with the ego's trigger.
            if p.get("confound_do_cause") is not None:      # do(the ego's light): forced red / green, after D was
                cause = bool(p["confound_do_cause"])         # drawn from the source's C (D is the same in both arms)
            vt_d, item_d, dd_ = tlv_items(p, spec, ego_route, d0_, lead_, did_)     # do(): red and present / gone
            types.append(vt_d)
            if do_ is not None:
                dist = bool(do_)
            if do_ is None or do_:
                items.append(item_d)
            light_d = bool(dist) if do_ is None else True    # do(gone): its light red as in the on arm (not visible)
            par_ = {"tlv_c": int(cause), "tlv_d": int(light_d), "tlv_d0": round(d0_, 2)}
            k_ = next(i for i, (_t, x) in enumerate(items) if x.startswith('<vehicle id="ego"'))
            items[k_] = (items[k_][0], items[k_][1].replace("</vehicle>", "".join(
                f'<param key="{k}" value="{v}"/>' for k, v in par_.items()) + "</vehicle>"))
            g_ = {"d0": round(d0_, 1), "dd": round(dd_, 1), "t_vehd": round(item_d[0], 1),
                  "do_cause": p.get("confound_do_cause")}
        elif graded:      # V1g: the truck is in every video (no count shortcut); D = it brakes; do(): it brakes / is gone
            item_ = d_item(rng, p, spec, ego_route, did_, brakes=bool(dist) if do_ is None else True)
            if do_ is None or do_:
                items.append(item_)
            if do_ is not None:
                dist = bool(do_)
        elif do_ is not None:     # do(distractor) (2026-12-09, run.py --do_from): forced on / off; its position is drawn
            item_ = d_item(rng, p, spec, ego_route, did_)  # drawn either way, so both arms use the same draws
            dist = bool(do_)
            if dist:
                items.append(item_)
        elif dist:
            items.append(d_item(rng, p, spec, ego_route, did_))
        conf = {"role": role, "cause": bool(cause), "distractor": bool(dist), "rho": float(p["confound"]),
                "do": do_, "kind": p.get("confound_kind") or "stop"}
        if graded or tlv:
            conf.update(g_, ps=p.get("confound_ps"), p_d=[round(pc, 4), round(pn, 4)])
    edges = [e for r in all_routes for e in r]
    edges = sorted(set(edges))
    t, k = 0.0, 0
    while p["person_rate"] > 0:             # 0: no pedestrians
        t += rng.expovariate(p["person_rate"])
        if t >= end:
            break
        a, b = rng.sample(edges, 2)
        items.append((t, f'<person id="p{k}" depart="{t:.1f}" departPos="random">'
                         f'<walk from="{a}" to="{b}" arrivalPos="random"/></person>'))
        k += 1

    items.sort(key=lambda x: x[0])
    route_file.write_text("<routes>\n  " + "\n  ".join(types) + "\n  "
                          + "\n  ".join(x for _t, x in items) + "\n</routes>\n")
    return {"ego_route": list(ego_route), "ego_depart": p["warmup"], "confound": conf}


def _vehicle_classes(rng):
    classes = list(VEHICLE_CLASSES)
    return rng.choices(classes, [VEHICLE_CLASSES[c][1] for c in classes])[0]


def _write_grid_routes(route_file, rng, params, spec, clip_s):
    """Routes of one simulation on a grid: random-walk vehicles, pedestrians crossing at one junction each,
    and the ego on a walk from a boundary arm that stays inside the grid for ego_route_share of the clip
    at the speed limit (an ego that leaves before the clip ends is dropped by `run.py`). Staying inside
    biases the ego's free turns towards left (rights followed by R4's left near the boundary fail): on
    random grids P(next labelled turn left | left) ~0.4 (0.6 with ego_route_share 0.8), vs 1 after a right."""
    p = {**GRID_DEFAULTS, **(params or {})}
    graph = scenario.grid_graph(spec)
    junctions = [k for k in spec["nodes"] if k.startswith("J")]
    into_junction = [e["id"] for e in spec["edges"] if e["to"].startswith("J")]
    duration = (clip_s or 120.0) + 120.0                    # the clip, the ego's insertion wait and a margin
    end = p["warmup"] + duration
    types, items = [], []

    t, k = 0.0, 0
    while True:
        t += rng.expovariate(p["vehicle_rate_per_junction"] * len(junctions))
        if t >= end:
            break
        walk = scenario.random_walk(spec, graph, rng, rng.choice(into_junction), max_hops=rng.randint(*p["max_hops"]))
        if walk is None:
            continue
        cls = _vehicle_classes(rng)
        type_id = f"{cls}__{k}"
        types.append(_vtype(type_id, cls, rng))
        items.append((t, f'<vehicle id="v{k}" type="{type_id}" depart="{t:.1f}" departLane="random" '
                         f'departPos="random" departSpeed="max"><route edges="{" ".join(walk[0])}"/></vehicle>'))
        k += 1

    starts = [e["id"] for e in spec["edges"] if e["from"].startswith("B")]
    min_m = (clip_s or 120.0) * spec["speed"] * p["ego_route_share"] + 100.0
    ego = None
    for _ in range(p["ego_tries"]):
        ego = scenario.random_walk(spec, graph, rng, rng.choice(starts), min_m=min_m)
        if ego is not None:
            break
    if ego is None:
        raise RuntimeError(f"no ego route of {min_m:.0f} m inside the grid in {p['ego_tries']} tries")
    types.append(_vtype("Car__ego", "Car", rng))
    items.append((p["warmup"], f'<vehicle id="ego" type="Car__ego" depart="{p["warmup"]:.1f}" departLane="random" '
                                f'departSpeed="max"><route edges="{" ".join(ego[0])}"/></vehicle>'))

    t, k = 0.0, 0
    while True:
        t += rng.expovariate(p["person_rate_per_junction"] * len(junctions))
        if t >= end:
            break
        j = rng.choice(junctions)
        a, b = rng.sample(graph["out"][j], 2)                 # two arms of one junction: a walk across it
        items.append((t, f'<person id="p{k}" depart="{t:.1f}" departPos="random">'
                         f'<walk from="{a}" to="{b}" arrivalPos="random"/></person>'))
        k += 1

    items.sort(key=lambda x: x[0])
    route_file.write_text("<routes>\n  " + "\n  ".join(types) + "\n  "
                          + "\n  ".join(x for _t, x in items) + "\n</routes>\n")
    return {"ego_route": ego[0], "ego_turns": ego[1], "ego_depart": p["warmup"]}
