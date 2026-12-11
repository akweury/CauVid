"""Rules of the synthetic drivers: rules injected through TraCI, whose form is known exactly (GT_RULES), and
rules SUMO's own driver model produces (NATURAL_RULES: their order is fixed, their timing depends on
distances and speeds the labels do not show).

An injected rule is defined on what the labels show, as the driver sees it, and fires at the onset of its
body: R1 and R3 look through the driver's own front camera (`observe`, the ego camera model), so for the
ego their bodies are exactly label rules. (sumo_junction_v0 used distances and speeds instead: no lift in
the labels.) p = 1 for E1 (clean data, deterministic rules); p is a sweep parameter later (E4).

Every rule is a behaviour of every driver of its classes (the ego included), so the ego is an ordinary
driver. The engine is stepped once per simulation step with the world state of `simulate.query_world`;
each trigger (body newly true) is logged, whether it fires (probability p) and whether the head could be
executed, so the exact hazard of the head is known from the log."""
import math
import random
import zlib

from src.exp_roadpp.synth.sumo import observe

SIG_RIGHT, SIG_LEFT, SIG_EMERGENCY = 1, 2, 4         # SUMO vehicle signal bits

MOTOR = ("Car", "MedVeh", "LarVeh", "Bus", "Mobike")
HAZARD_CLASSES = ("Car", "MedVeh", "LarVeh")

# The labels a rule reads, as `labels` gives them (approximately: the labels add hysteresis, smoothing)
MOV_SPEED = 0.5             # Mov: labels.STOP_OFF; not braking (MOV_ACC = labels.BRAKE_OFF)
MOV_ACC = -1.0
BRAKE_ON, BRAKE_OFF = -1.5, -1.0    # Brake: labels.BRAKE_ON / BRAKE_OFF on the mean acceleration of
ACC_WINDOW = 5                      # the last ACC_WINDOW steps (the labels: a centred mean)

# R1: a driver whose label is Mov brakes 1-2 s after it sees a pedestrian start to cross (Ped:Xing /
# XingFmLft / XingFmRht in its front camera); once per (driver, pedestrian, crossing).
R1 = {"lag_s": (1.0, 2.0), "p": 1.0, "min_speed": 1.5, "speed_drop": 5.0, "decel": 3.3}
# R2: a driver that turns on the hazard lights brakes to a stop 1-2 s later, stays 5-12 s. The lights
# start more often on vehicles the ego sees driving in its direction (rate_seen; oncoming ones leave the
# view within 1-2 s): that only places the events where the camera is, the rule is the same for all.
R2 = {"rate_per_s": 0.003, "rate_seen_per_s": 0.15, "lag_s": (1.0, 2.0), "p": 1.0, "decel": 3.0,
      "hold_s": (5.0, 12.0), "off_s": (4.0, 8.0), "min_ahead_m": 60.0, "min_speed": 3.0}
# R3: a driver whose label is Mov brakes 0.5-1.5 s after it sees the vehicle ahead in its own lane
# (VehLane) start to brake; once per (driver, vehicle ahead, brake onset). Brakes spread back a queue.
R3 = {"lag_s": (0.5, 1.5), "p": 1.0, "min_speed": 1.5, "speed_drop": 4.0, "decel": 3.5}

# R4 (grids, long videos): a driver that turned right turns left at the next junction (it goes round a
# block: a pure order rule, the lag is the drive to the next junction incl. waiting, ~10-60 s). Applied by
# the routes (`scenario.random_walk`), not by TraCI; for every vehicle on a grid, the ego included.
R4 = {"p": 1.0, "free_turns": "scenario.TURN_WEIGHTS"}
# R5' (grids, the ego only; generator sumo_grid_v3): the ego saw a pedestrian waiting at / on a crossing of
# the junction it drives to (Ped:Wait2X / Xing*, >= min_seen_frames in view); when the ego, moving, comes
# within d_trigger_m of it, while it is still there, the ego brakes after lag_s, whether the pedestrian is
# in view at that moment or not (once per (ego, pedestrian)). The body is the sighting; at the brake the
# pedestrian may be hidden (occluded, or out of the field of view) for seconds: those instances
# ("hidden at the trigger", logged) need memory, the visible ones do not. (sumo_grid_v2's R5 braked
# only for hidden pedestrians, which the rule language cannot say: it has no negation.)
# Ego only: every driver's view at every step would be too slow (R1 / R3 views are computed on triggers).
# V1 script (2026-12-11, confound_kind "vehveh"): not an injected rule but the scene's body events. Once per video,
# when the lead car "vehc" is lead_pos_m into the approach edge (>= min_to_end_m before the junction) and the ego is
# on the same edge (>= min_ego_pos_m in, <= max_gap_m behind), the lead car brakes (drop m/s at decel) if it is the
# cause (type id ends in "B"), and the truck "vehd" in the adjacent lane brakes at the same moment if present (the
# distractor). The ego brakes by R3 (it sees the lead car's brake onset); the truck is never in its lane. Draws keyed
# per video. Small run 1 (sumo_confv_t): R2 hazard stops of the lead car braked the ego in 70 of 112 videos without
# C or D (R2 is off in V1 now); the trigger on the ego's position fired in 0.62-0.94 of the videos on 80 m arms.
# Small run 2 (sumo_confv_t2): about half the ego's brakes fell in the clip's first 2 s (not evaluated: no history);
# the trigger is now tied to the junction (the lead car to_end_m before the edge's end), the clip's end is tied to the
# junction entry, and V1 uses longer arms (`traffic.set_scene`), so the brake falls mid-clip.
V1 = {"to_end_m": (45.0, 65.0), "min_to_end_m": 25.0, "min_ego_pos_m": 25.0, "max_gap_m": 70.0,
      "drop": (4.0, 7.0), "decel": 3.5}
# V1g (2026-12-11, confound_kind "vehvehg", graded V1): the same script, but the true rule needs two literals: the
# ego's R3 fires only if the braking lead car is within r3_max_gap_m (lead brakes AND close), so `lead brakes` alone
# has precision ~p_close. The lead car departs close (~25-35 m) or far (~55-75 m, `traffic.DEFAULTS["v1g"]`); the
# trigger allows gaps up to max_gap_m. The truck is in every video and brakes only if its type id ends in "B".
V1G = {"r3_max_gap_m": 50.0, "max_gap_m": 95.0}       # (small run 2: 45 m with close leads at ~29 m)
# V2 script (2026-12-11, confound_kind "tlveh"): the junction's signal is all green (no amber) from the first step;
# once per video, when the ego is tlv_d0 m (its <param>, `traffic.tlv_items`) before its stop line, its links turn red
# if tlv_c and the oncoming arm's links turn red if tlv_d (the rest stay green); the state is then held (the program
# no longer switches). The ego and the oncoming car "vehd" stop by SUMO's own driver model; lane changes off.
TLV = {"params": ("tlv_c", "tlv_d", "tlv_d0")}
R5 = {"min_seen_frames": 5, "d_trigger_m": 15.0, "lag_s": (0.3, 0.8), "p": 1.0,
      "min_speed": 2.0, "speed_drop": 4.0, "decel": 3.0}

# Shift benchmark (generator SHIFT_VERSION, run.py --shift; 2026-12-01, the user: show where rules beat the neural
# models: a spurious cue whose effect differs between the training environments and flips in a test environment,
# as Colored MNIST). R3 keeps its form; the vehicle ahead shows a cue at its brake onset (its left indicator,
# IncatLft, for cue_s; drawn with cue_p per brake onset, before anything else); the follower's firing probability
# depends on the cue by the environment of the video: (p if cue, p if no cue). In every environment
# P(fire | lead brakes) = cue_p * p_cue + (1 - cue_p) * p_nocue = 0.7: the rule "lead brakes -> brake" holds the
# same everywhere (invariant), "lead brakes & IncatLft -> brake" holds at 1.0 / 0.7 in A / B and at 0.4 in flip (v3).
# Spontaneous lead brakes (vehicles ahead of the ego in its lane slow down for a moment) give the ego enough R3
# instances; the same in every environment.
# sumo_shift_v2 (2026-12-02, after v1: in the labels the cue's effect nearly vanished, A +cue 0.68 / -cue 0.61,
# flip 0.66 / 0.71): (1) an R3 that did not fire still gave an AV-Brake by car following and dawdling (R3 control
# 0.24), so the ego keeps a long headway (ego_tau) and does not dawdle (ego_sigma 0), and the spontaneous lead
# brakes are milder and farther (the follower need not brake); (2) SUMO's own indicators (before turns) mixed into
# the cue (cue share 0.60), so the other vehicles' indicators are off: IncatLft is the cue only.
# sumo_shift_v3 (2026-12-02, after v2: label cue != log cue in ~25% (SUMO's indicators still in the recorded state,
# an earlier cue still on at a new onset) and A ~ B in the labels (+cue 0.59 / 0.60)): the recorded signals are the
# engine's (`_record_signals`), a new onset without a cue ends the earlier cue, and A / B differ more (B: the cue
# is irrelevant), so the per-environment invariance check has a difference to see.
R3_SHIFT = {"cue_p": 0.5, "cue_signal": SIG_LEFT, "cue_s": 2.0,
            "envs": {"A": (1.0, 0.4), "B": (0.7, 0.7), "flip": (0.4, 1.0)},
            "lead_brake_rate_per_s": 0.08, "lead_brake_min_m": 15.0, "lead_brake_max_m": 40.0,
            "lead_brake_min_speed": 4.0, "lead_brake_drop": 3.0, "lead_brake_decel": 2.5,
            "lead_brake_refractory_s": 8.0, "ego_tau": 2.0, "ego_sigma": 0.0, "natural_indicators": False}
SHIFT_ENVS = tuple(R3_SHIFT["envs"])

GT_RULES = [
    {"id": "R1", "exact": True, "form": "other -> self",
     "head": {"agent": "self", "label": "Brake", "av_label": "AV-Brake"},
     "body": [{"agent": "self", "label": "Mov", "av_label": "AV-Mov"},
              {"agent": "other", "class": "Ped", "label": "Xing / XingFmLft / XingFmRht",
               "where": "visible in the driver's front camera"}],
     "onset": "the first frame the driver sees the pedestrian on the crossing while Mov",
     "lag_s": list(R1["lag_s"]), "p": R1["p"], "classes": list(MOTOR),
     "notes": f"executed only at speed >= {R1['min_speed']:g} m/s (drop {R1['speed_drop']:g} m/s at "
              f"{R1['decel']:g} m/s^2)"},
    {"id": "R2", "exact": True, "form": "self -> self",
     "head": {"agent": "self", "label": "Brake"},
     "body": [{"agent": "self", "label": "HazLit"}],
     "onset": "the hazard lights turn on",
     "lag_s": list(R2["lag_s"]), "p": R2["p"], "classes": list(HAZARD_CLASSES),
     "notes": f"hazard lights start at random (rate {R2['rate_per_s']:g}/s per vehicle, "
              f"{R2['rate_seen_per_s']:g}/s if the ego sees it driving in its direction; not the ego, "
              f">= {R2['min_ahead_m']:g} m before the lane end); the brake ends in Stop for "
              f"{R2['hold_s'][0]:g}-{R2['hold_s'][1]:g} s"},
    {"id": "R3", "exact": True, "form": "other -> self",
     "head": {"agent": "self", "label": "Brake", "av_label": "AV-Brake"},
     "body": [{"agent": "self", "label": "Mov", "av_label": "AV-Mov"},
              {"agent": "other", "class": "vehicle", "label": "Brake", "location": "VehLane",
               "where": "ahead in the driver's lane, visible in its front camera"}],
     "onset": "the vehicle ahead starts to brake",
     "lag_s": list(R3["lag_s"]), "p": R3["p"], "classes": list(MOTOR),
     "notes": f"executed only at speed >= {R3['min_speed']:g} m/s (drop {R3['speed_drop']:g} m/s at "
              f"{R3['decel']:g} m/s^2)"},
]

GT_RULES_GRID = [
    {"id": "R4", "exact": True, "form": "self sequence (order, variable lag)",
     "head": {"agent": "self", "label": "TurLft", "av_label": "AV-TurLft"},
     "body": [{"agent": "self", "label": "TurRht", "av_label": "AV-TurRht", "when": "at the previous junction"}],
     "onset": "the right turn; the head is the next junction's turn (no turn label in between)",
     "lag_s": None, "p": R4["p"], "classes": "all vehicles (routes)",
     "notes": "lag = drive to the next junction incl. queues and red lights (~10-60 s); straight passes "
              "of junctions carry no label, so the next turn label after AV-TurRht is AV-TurLft"},
    {"id": "R5", "exact": True, "form": "other (seen earlier) -> self",
     "head": {"agent": "self", "label": "Brake", "av_label": "AV-Brake"},
     "body": [{"agent": "self", "label": "Mov", "av_label": "AV-Mov"},
              {"agent": "other", "class": "Ped", "label": "Wait2X / Xing / XingFmLft / XingFmRht",
               "where": "at the junction the ego drives to, seen by the ego (visible or not at the brake)"}],
     "onset": "the pedestrian's first frame in view; the brake comes when the ego is within "
              f"{R5['d_trigger_m']:g} m of it (lag: the approach)",
     "lag_s": None, "p": R5["p"], "classes": ["ego"],
     "notes": f"brake {R5['lag_s'][0]:g}-{R5['lag_s'][1]:g} s after reaching the distance; logged: whether the "
              "pedestrian is in view then (hidden: only memory tells); executed only at speed >= "
              f"{R5['min_speed']:g} m/s (drop {R5['speed_drop']:g} m/s at {R5['decel']:g} m/s^2)"},
]

GT_RULES_SHIFT = [
    {"id": "R3c", "exact": True, "form": "other -> self, with a spurious cue (shift benchmark)",
     "head": {"agent": "self", "label": "Brake", "av_label": "AV-Brake"},
     "body": [{"agent": "self", "label": "Mov", "av_label": "AV-Mov"},
              {"agent": "other", "class": "vehicle", "label": "Brake", "location": "VehLane",
               "where": "ahead in the driver's lane, visible in its front camera"}],
     "invariant_p": 0.7,
     "spurious_cue": {"agent": "other (the braking vehicle ahead)", "label": "IncatLft",
                      "p_cue_at_brake_onset": R3_SHIFT["cue_p"], "shown_s": R3_SHIFT["cue_s"],
                      "p_fire_by_env (cue, no cue)": {e: list(v) for e, v in R3_SHIFT["envs"].items()}},
     "lag_s": list(R3["lag_s"]), "classes": list(MOTOR),
     "notes": "replaces R3's p = 1; train / val / test_iid videos come from A and B, test_flip from flip "
              "(meta/envs.json, meta/shift_split_iid.json, meta/shift_split_flip.json); spontaneous lead brakes "
              f"at {R3_SHIFT['lead_brake_rate_per_s']:g}/s on vehicles <= {R3_SHIFT['lead_brake_max_m']:g} m ahead "
              "of the ego in its lane"},
]

NATURAL_RULES = [
    {"id": "N1", "exact": False, "form": "other -> self",
     "text": "<vehicle>:MovAway in VehLane (the vehicle ahead starts) while AV-Stop -> AV-Mov (queue discharge)"},
    {"id": "N2", "exact": False, "form": "self sequence (common cause: the route)",
     "text": "Mov -> MovRht -> TurRht (vehicles depart in a random lane and change to the turn lane)"},
    {"id": "N3", "exact": False, "form": "self sequence (causal chain)",
     "text": "AV-Mov, TL:Red -> AV-Brake -> AV-Stop"},
    {"id": "N4", "exact": False, "form": "other -> self",
     "text": "<vehicle>:Brake / Stop ahead in VehLane -> Brake / Stop (car following, weaker than R3)"},
    {"id": "N5", "exact": False, "form": "self -> self",
     "text": "IncatLft / IncatRht -> TurLft / TurRht or MovLft / MovRht (SUMO blinkers)"},
]


def is_waiting(ped):
    """Ped:Wait2X: standing on a walking area (where SUMO pedestrians wait for a crossing)."""
    return ped["road"].startswith(":") and "_w" in ped["road"] and ped["speed"] < 0.1


def on_crossing(ped):
    """Ped:Xing / XingFmLft / XingFmRht: on a pedestrian crossing."""
    return ped["road"].startswith(":") and "_c" in ped["road"]


def next_junction(road):
    """The junction a vehicle on `road` drives to (or is in): "C" or a grid junction "J..", else None
    (on an edge to the network boundary)."""
    node = road[1:].rsplit("_", 1)[0] if road.startswith(":") else road.split("2")[-1] if "2" in road else None
    return node if node and (node == "C" or node.startswith("J")) else None


def _at_junction(ped, node):
    """Ped:Wait2X / Xing*: on a walking area or a crossing of `node`."""
    return ped["road"].startswith(f":{node}_") and (is_waiting(ped) or on_crossing(ped))


def is_mov(v):
    """The driver's label is Mov (not Stop, not Brake; turning in the junction is not told apart here)."""
    return v["speed"] >= MOV_SPEED and v["acc"] > MOV_ACC


class RuleEngine:
    def __init__(self, traci, rng, extra_rules=(), env=None, keyed=False, script=None):
        """extra_rules: rules beyond R1-R3, e.g. ("R5",) on grids (R4 lives in the routes). env: the shift
        benchmark's environment of the video (R3_SHIFT["envs"]), None otherwise."""
        self.traci = traci
        self.rng = rng
        # keyed (2026-12-10, B1 / B1b do-pairs): R1 / R3 draw from an rng of their own per trigger key, seeded from
        # the engine's rng state (without consuming it), so an extra pedestrian cannot shift the cause's draws
        self.keyed = keyed
        self.key_seed = zlib.crc32(repr(rng.getstate()).encode())
        self.extra = set(extra_rules)
        self.script = script            # "vehveh" / "vehvehg": the V1 / V1g scene script (`_vehveh`)
        self.lc_off = set()             # V1: vehicles whose lane changes are switched off
        self.v1 = None                  # V1: the script's trigger (time, gap, who braked); V2: the lights' switch
        self.tlv = None                 # V2: (tls, the ego's params) once read
        if env is not None and env not in R3_SHIFT["envs"]:
            raise ValueError(f"shift environment {env!r}, known: {SHIFT_ENVS}")
        self.env = env
        self.cue = {}                   # (vehicle, brake episode) -> its cue was shown (shift)
        self.cue_until = {}             # vehicle -> time its cue goes off (shift)
        self.lead_brake_last = {}       # vehicle -> time of its last spontaneous brake (shift)
        self.lead_brakes = 0            # spontaneous lead brakes started (shift)
        # the signals after a rule's lights: SUMO's own (-1), or off (0: shift without natural indicators)
        self._signals_off = 0 if env is not None and not R3_SHIFT["natural_indicators"] else -1
        self.quiet = set()              # vehicles whose natural indicators are switched off (shift)
        self.ego_set = False            # the ego's driver set (shift: ego_tau, ego_sigma)
        self.r5_mem = {}                # pedestrian -> what the ego saw of it at its next junction
        self.log = []                   # every trigger
        self.pending = []               # log entries of fired, not yet executed triggers (R1, R3)
        self.seen = set()               # (rule, driver, body agent, body episode) already triggered
        self.crossing_episode = {}      # pedestrian -> number of its crossings so far
        self.crossing_before = set()
        self.acc_hist = {}              # vehicle -> its last ACC_WINDOW accelerations
        self.braking = set()            # vehicles in the Brake state
        self.brake_episode = {}         # vehicle -> number of its brake onsets so far
        self.events_r2 = {}             # driver -> state of its hazard event
        self.had_r2 = set()

    def step(self, t, world):
        crossing_new = self._crossings(world)
        brake_new = self._brake_onsets(world)
        if self.env is not None:
            self._shift_drivers(world)
            self._cues(t, world, brake_new)
        self._triggers(t, world, crossing_new, brake_new)
        self._execute(t, world)
        if self.script in ("vehveh", "vehvehg"):
            self._vehveh(t, world)
        elif self.script == "tlveh":
            self._tlveh(t, world)
        ego = world["veh"].get("ego")
        if self.env is not None and ego:
            self._lead_brakes(t, world, ego)
        seen = observe.visible(observe.Camera(ego), observe.scene_agents(world, "ego")) if ego else {}
        ahead = {vid for vid in seen if vid in world["veh"]
                 and abs((world["veh"][vid]["angle"] - ego["angle"] + 180.0) % 360.0 - 180.0) < 45.0}
        if self.script not in ("vehveh", "vehvehg", "tlveh"):     # V1 / V2: no hazard stops (braked without C, D)
            self._r2(t, world, ahead)
        if ego and "R5" in self.extra:
            self._r5(t, world, ego, seen)
        if self.env is not None and not R3_SHIFT["natural_indicators"]:
            self._record_signals(world)             # last: after R2 may have switched hazard lights on

    # -------------- body states --------------
    def _crossings(self, world):
        crossing = {pid for pid, p in world["ped"].items() if on_crossing(p)}
        for pid in crossing - self.crossing_before:
            self.crossing_episode[pid] = self.crossing_episode.get(pid, 0) + 1
        self.crossing_before = crossing
        return crossing

    def _brake_onsets(self, world):
        """Vehicles whose Brake state turns on in this step."""
        new = set()
        for vid, v in world["veh"].items():
            hist = self.acc_hist.setdefault(vid, [])
            hist.append(v["acc"])
            del hist[:-ACC_WINDOW]
            acc = sum(hist) / len(hist)
            if vid in self.braking:
                if acc > BRAKE_OFF or v["speed"] < MOV_SPEED:
                    self.braking.discard(vid)
            elif acc < BRAKE_ON and v["speed"] >= MOV_SPEED:
                self.braking.add(vid)
                self.brake_episode[vid] = self.brake_episode.get(vid, 0) + 1
                new.add(vid)
        for vid in set(self.acc_hist) - set(world["veh"]):
            del self.acc_hist[vid]
            self.braking.discard(vid)
        return new

    # -------------- R1, R3: triggers seen through the driver's camera --------------
    def _triggers(self, t, world, crossing, brake_new):
        agents, views = None, {}
        for vid, v in world["veh"].items():
            if v["cls"] not in MOTOR or not is_mov(v):
                continue
            cands = []
            for pid in crossing:
                key = ("R1", vid, pid, self.crossing_episode[pid])
                p = world["ped"][pid]
                if key not in self.seen and math.hypot(p["x"] - v["x"], p["y"] - v["y"]) <= observe.MAX_RANGE:
                    cands.append((key, pid))
            for lid in brake_new:
                lead = world["veh"][lid]
                if (lid == vid or lead["lane"] != v["lane"] or lead["lane_pos"] <= v["lane_pos"]
                        or lead["lane_pos"] - v["lane_pos"] > observe.MAX_RANGE):
                    continue
                key = ("R3", vid, lid, self.brake_episode[lid])
                if (self.script == "vehvehg" and vid == "ego"
                        and lead["lane_pos"] - v["lane_pos"] > V1G["r3_max_gap_m"]):
                    continue        # V1g: a far lead car's brake does not make the ego brake (E = brake AND close)
                if key not in self.seen:
                    cands.append((key, lid))
            if not cands:
                continue
            if agents is None:
                agents = observe.scene_agents(world, None)
            if vid not in views:
                views[vid] = observe.visible(observe.Camera(v), {k: a for k, a in agents.items() if k != vid})
            for key, body in cands:
                if body not in views[vid]:
                    continue
                self.seen.add(key)
                rule = key[0]
                spec = R1 if rule == "R1" else R3
                entry = {"rule": rule, "agent": vid, "body_agent": body, "t_body": t, "fired": False}
                p = spec["p"]
                if rule == "R3" and self.env is not None:       # shift: the firing depends on the lead's cue
                    cue = self.cue.get((body, key[3]), False)
                    p = R3_SHIFT["envs"][self.env][0 if cue else 1]
                    entry.update(cue=cue, env=self.env, p=p)
                r_ = random.Random(f"{self.key_seed}|{key}") if self.keyed else self.rng
                if r_.random() < p:
                    lag = r_.uniform(*spec["lag_s"])
                    entry.update(fired=True, lag=round(lag, 2), t_fire=round(t + lag, 1))
                    self.pending.append(entry)
                self.log.append(entry)

    def _execute(self, t, world):
        due = [e for e in self.pending if t + 1e-6 >= e["t_fire"]]
        self.pending = [e for e in self.pending if t + 1e-6 < e["t_fire"]]
        for entry in due:
            spec = {"R1": R1, "R3": R3, "R5": R5}[entry["rule"]]
            v = world["veh"].get(entry["agent"])
            entry["executed"] = bool(v and v["speed"] >= spec["min_speed"])
            if entry["executed"]:
                target = max(v["speed"] - spec["speed_drop"], 0.0)
                self.traci.vehicle.slowDown(entry["agent"], target, max(0.5, (v["speed"] - target) / spec["decel"]))

    # -------------- V1 (confound_kind vehveh): the lead car's and the truck's brake --------------
    def _vehveh(self, t, world):
        tv = self.traci.vehicle
        for vid in ("ego", "vehc", "vehd"):
            if vid in world["veh"] and vid not in self.lc_off:
                tv.setLaneChangeMode(vid, 0)            # nobody leaves its lane: the truck never becomes a lead
                self.lc_off.add(vid)
        ego, c = world["veh"].get("ego"), world["veh"].get("vehc")
        if self.v1 is not None or not ego or not c or c["road"] != ego["road"] or ego["road"].startswith(":"):
            return
        r_ = random.Random(f"{self.key_seed}|V1")
        d0, drop = r_.uniform(*V1["to_end_m"]), r_.uniform(*V1["drop"])
        gap = c["lane_pos"] - ego["lane_pos"]
        to_end = c["lane_len"] - c["lane_pos"]
        max_gap = V1G["max_gap_m"] if self.script == "vehvehg" else V1["max_gap_m"]
        if (to_end > d0 or to_end < V1["min_to_end_m"] or ego["lane_pos"] < V1["min_ego_pos_m"]
                or gap > max_gap):
            return
        cause = tv.getTypeID("vehc").endswith("B")
        truck = "vehd" in world["veh"]
        if truck and self.script == "vehvehg":      # V1g: the truck is always there; it brakes only if typed "B"
            truck = tv.getTypeID("vehd").endswith("B")
        self.v1 = {"t": round(t, 1), "gap": round(gap, 1), "cause": cause, "truck": truck,
                   "close": gap <= V1G["r3_max_gap_m"] if self.script == "vehvehg" else None}
        for vid, on in (("vehc", cause), ("vehd", self.v1["truck"])):
            if on:
                v = world["veh"][vid]
                target = max(v["speed"] - drop, 0.0)
                tv.slowDown(vid, target, max(0.5, (v["speed"] - target) / V1["decel"]))

    # -------------- V2 (confound_kind tlveh): the ego's and the oncoming arm's lights --------------
    def _tlveh(self, t, world):
        tl = self.traci.trafficlight
        tv = self.traci.vehicle
        if self.tlv is None:                        # first step: all green (before the oncoming car may arrive)
            tls = tl.getIDList()[0]
            tl.setRedYellowGreenState(tls, "G" * len(tl.getRedYellowGreenState(tls)))
            self.tlv = {"tls": tls}
        for vid in ("ego", "vehd"):
            if vid in world["veh"] and vid not in self.lc_off:
                tv.setLaneChangeMode(vid, 0)
                self.lc_off.add(vid)
        ego = world["veh"].get("ego")
        if self.v1 is not None or not ego or ego["road"].startswith(":") or not ego["road"].endswith("2C"):
            return
        if "c" not in self.tlv:
            par = {k: tv.getParameter("ego", k) for k in TLV["params"]}
            if not par["tlv_d0"]:
                raise RuntimeError("tlveh: the ego has no tlv_* params (traffic.write_routes)")
            self.tlv.update(c=par["tlv_c"] == "1", d=par["tlv_d"] == "1", d0=float(par["tlv_d0"]),
                            route=list(tv.getRoute("ego")))
        to_end = ego["lane_len"] - ego["lane_pos"]
        if to_end > self.tlv["d0"]:
            return
        ego_in = ego["road"]
        opp_in = self.tlv["route"][1][2:] + "2C"           # the ego goes straight: its exit arm is the oncoming arm
        tls = self.tlv["tls"]
        state = list(tl.getRedYellowGreenState(tls))
        for i, lk in enumerate(tl.getControlledLinks(tls)):
            e_ = lk[0][0].rsplit("_", 1)[0] if lk else None
            if (e_ == ego_in and self.tlv["c"]) or (e_ == opp_in and self.tlv["d"]):
                state[i] = "r"
        tl.setRedYellowGreenState(tls, "".join(state))
        d = world["veh"].get("vehd")
        self.v1 = {"t": round(t, 1), "to_end": round(to_end, 1), "cause": self.tlv["c"], "dist": self.tlv["d"],
                   "vehd": d is not None,
                   "vehd_to_end": (round(d["lane_len"] - d["lane_pos"], 1) if d and d["road"] == opp_in else None),
                   "vehd_road": d["road"] if d else None}

    # -------------- shift benchmark: the cue of R3 and spontaneous lead brakes --------------
    def _shift_drivers(self, world):
        """The ego keeps a long headway and does not dawdle (its brakes come from the rules, not from car
        following); the other vehicles' natural indicators are off (IncatLft is only the cue)."""
        tv = self.traci.vehicle
        if not self.ego_set and "ego" in world["veh"]:
            tv.setTau("ego", R3_SHIFT["ego_tau"])
            tv.setImperfection("ego", R3_SHIFT["ego_sigma"])
            self.ego_set = True
        if not R3_SHIFT["natural_indicators"]:
            for vid in world["veh"]:
                if vid != "ego" and vid not in self.quiet:
                    self.quiet.add(vid)
                    if vid not in self.events_r2 and vid not in self.cue_until:
                        tv.setSignals(vid, 0)

    def _record_signals(self, world):
        """v3: the recorded signals of the other vehicles (what the labels read) are the engine's own state:
        hazard lights while R2 holds them, the cue while it is shown, else none. (v2: setSignals(0) did not keep
        SUMO's own indicators out of the recorded state, the label cue disagreed with the log in ~25%.)"""
        for vid, v in world["veh"].items():
            if vid != "ego":
                v["signals"] = (SIG_EMERGENCY if vid in self.events_r2 else
                                R3_SHIFT["cue_signal"] if vid in self.cue_until else 0)

    def _cues(self, t, world, brake_new):
        """At a brake onset the vehicle shows the cue (IncatLft) with cue_p, for cue_s; not the ego (its own
        indicator would come with its own head) nor a vehicle whose signals R2 holds (hazard lights)."""
        tv = self.traci.vehicle
        for vid in sorted(brake_new):
            if vid == "ego" or vid in self.events_r2:
                continue
            cue = self.rng.random() < R3_SHIFT["cue_p"]
            self.cue[(vid, self.brake_episode[vid])] = cue
            if cue:
                tv.setSignals(vid, R3_SHIFT["cue_signal"])
                self.cue_until[vid] = t + R3_SHIFT["cue_s"]
            elif vid in self.cue_until:                     # v3: a new onset without a cue ends the earlier one
                tv.setSignals(vid, self._signals_off)
                del self.cue_until[vid]
        for vid, until in list(self.cue_until.items()):
            if vid not in world["veh"]:
                del self.cue_until[vid]
            elif t + 1e-6 >= until:
                if vid not in self.events_r2:
                    tv.setSignals(vid, self._signals_off)   # off (shift: no natural indicators)
                del self.cue_until[vid]

    def _lead_brakes(self, t, world, ego):
        """Vehicles ahead of the ego in its lane (<= lead_brake_max_m) brake for a moment at a rate: the bodies
        of R3 for the ego (its cue is drawn at the brake onset, `_cues`)."""
        s = R3_SHIFT
        for vid, v in world["veh"].items():
            if (vid == "ego" or vid in self.events_r2 or v["cls"] not in MOTOR or v["lane"] != ego["lane"]
                    or not s["lead_brake_min_m"] <= v["lane_pos"] - ego["lane_pos"] <= s["lead_brake_max_m"]
                    or v["speed"] < s["lead_brake_min_speed"]
                    or t - self.lead_brake_last.get(vid, -1e9) < s["lead_brake_refractory_s"]):
                continue
            if self.rng.random() < s["lead_brake_rate_per_s"] * world["dt"]:
                self.lead_brake_last[vid] = t
                target = max(v["speed"] - s["lead_brake_drop"], 0.0)
                self.traci.vehicle.slowDown(vid, target, max(0.5, (v["speed"] - target) / s["lead_brake_decel"]))
                self.lead_brakes += 1           # not in the rule log: a body source, not a rule

    # -------------- R5': a pedestrian the ego saw at the junction ahead --------------
    def _r5(self, t, world, ego, seen):
        node = next_junction(ego["road"])
        if node is None:
            return
        for pid, p in world["ped"].items():
            if not _at_junction(p, node):
                continue
            m = self.r5_mem.get(pid)
            if m is None or m["junction"] != node:
                m = self.r5_mem[pid] = {"junction": node, "seen": 0, "first_seen": None, "last_seen": None,
                                        "done": False}
            if pid in seen:
                m["seen"] += 1
                m["last_seen"] = t
                if m["first_seen"] is None:
                    m["first_seen"] = t
        if not is_mov(ego) or ego["speed"] < R5["min_speed"]:
            return
        for pid, m in self.r5_mem.items():
            if m["done"] or m["junction"] != node or m["seen"] < R5["min_seen_frames"]:
                continue
            p = world["ped"].get(pid)
            if (p is None or not _at_junction(p, node)
                    or math.hypot(p["x"] - ego["x"], p["y"] - ego["y"]) > R5["d_trigger_m"]):
                continue
            m["done"] = True
            visible = pid in seen
            entry = {"rule": "R5", "agent": "ego", "body_agent": pid, "t_body": m["first_seen"],
                     "t_last_seen": m["last_seen"], "t_trigger": t, "visible_at_trigger": visible,
                     "hidden_s": 0.0 if visible else round(t - m["last_seen"], 1), "fired": False}
            if self.rng.random() < R5["p"]:
                lag = self.rng.uniform(*R5["lag_s"])
                entry.update(fired=True, lag=round(t + lag - m["first_seen"], 2), t_fire=round(t + lag, 1))
                self.pending.append(entry)
            self.log.append(entry)

    # -------------- R2 --------------
    def _r2(self, t, world, seen_by_ego):
        tv = self.traci.vehicle
        dt = world["dt"]
        for vid, v in world["veh"].items():
            if (vid == "ego" or vid in self.had_r2 or v["cls"] not in HAZARD_CLASSES
                    or v["road"].startswith(":") or v["speed"] < R2["min_speed"]
                    or v["lane_len"] - v["lane_pos"] < R2["min_ahead_m"]):
                continue
            rate = R2["rate_seen_per_s"] if vid in seen_by_ego else R2["rate_per_s"]
            if self.rng.random() < rate * dt:
                self.had_r2.add(vid)
                tv.setSignals(vid, SIG_EMERGENCY)
                entry = {"rule": "R2", "agent": vid, "body_agent": vid, "t_body": t, "fired": False}
                if self.rng.random() < R2["p"]:
                    lag = self.rng.uniform(*R2["lag_s"])
                    entry.update(fired=True, lag=round(lag, 2), t_fire=round(t + lag, 1))
                    self.events_r2[vid] = {"phase": "hazard", "entry": entry}
                else:
                    self.events_r2[vid] = {"phase": "lights", "until": t + self.rng.uniform(*R2["off_s"]),
                                           "entry": entry}
                self.log.append(entry)

        for vid, ev in list(self.events_r2.items()):
            v = world["veh"].get(vid)
            if v is None:
                if ev["entry"].get("fired") and "executed" not in ev["entry"]:
                    ev["entry"]["executed"] = False
                del self.events_r2[vid]
                continue
            if ev["phase"] == "lights" and t >= ev["until"]:
                tv.setSignals(vid, self._signals_off)
                del self.events_r2[vid]
            elif ev["phase"] == "hazard" and t + 1e-6 >= ev["entry"]["t_fire"]:
                ev["entry"]["executed"] = v["speed"] > 1.0
                if ev["entry"]["executed"]:
                    tv.slowDown(vid, 0.0, max(v["speed"] / R2["decel"], 0.5))
                    ev["phase"] = "braking"
                else:
                    tv.setSignals(vid, self._signals_off)
                    del self.events_r2[vid]
            elif ev["phase"] == "braking" and v["speed"] < 0.1:
                tv.setSpeed(vid, 0.0)
                ev.update(phase="stopped", until=t + self.rng.uniform(*R2["hold_s"]))
            elif ev["phase"] == "stopped" and t >= ev["until"]:
                tv.setSpeed(vid, -1)
                tv.setSignals(vid, self._signals_off)
                del self.events_r2[vid]
