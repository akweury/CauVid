# V1: lead car brakes vs a truck braking in the adjacent lane (design 2026-12-11)

Part of the 10-environment benchmark (`benchmark_envs.md`). The first vehicle-only environment; the cause and the
distractor share the agent class (veh) **and the atom family** (Brake). Only the selector (lead / centre vs largest
/ any) tells them apart, so it tests whether an atom-family ban keeps the cause's atoms, and binding.

## Design

| part | V1 |
|---|---|
| road | priority junctions (`CONTROLS = priority`), the ego straight on the main road; 2-3 lanes per direction (`scenario.LANES = {2: 0.6, 3: 0.4}`); no other traffic |
| ego | lane 1 (right), deterministic (sigma 0, speedDev 0), speedFactor 0.9 = the lead car's (no closing in by speed); lane changes off |
| cause C | lead car `vehc` (Car) in lane 1, 1.5-3 s ahead, in **every** video; with p = 0.5 (C) it brakes once (type id `Car__vehcB`, else `Car__vehcN`) |
| distractor D | truck `vehd` (LarVeh) in lane 2, departing with the lead car (+-0.5 s), present with P(D \| C) = rho (train), lane changes off; when present it brakes at the same moment as the lead car would |
| trigger | rule engine `_vehveh` (`rules.V1`), once per video: ego >= 15-40 m into its approach edge, lead car 8-50 m ahead, >= 25 m before the junction; drop 4-7 m/s at 3.5 m/s^2; draws keyed per video (same in both do arms) |
| ego's brake | R3 (it sees the lead car's brake onset in its own lane) + car following; the truck is never in its lane |
| do-pairs | do(vehd): `__ped1` / `__ped0` arms (the generic naming), the truck drawn either way; `--pr_int_agent vehd --pr_int_class veh` |
| CS | `--pr_cs_cause_agent vehc` (delete the lead car's boxes) |
| refs | `configs/hyp/audit_confv.json` (true: `veh.lead:Brake`, `veh.centre:Brake`; shortcut: `veh.largest:Brake` (the truck is taller), two vehicles in view; ambiguous: `veh.any:Brake`); `trace_confv.json` |

What makes V1 hard:
- Deleting the truck's boxes changes `veh.any:Brake` and `veh.largest:Brake` (in frames where only the truck
  brakes, or the truck is the largest). With the atom-family ban (stem scope), `veh.any:Brake` and
  `veh.largest:Brake` are banned. The true rule survives only via `veh.lead:Brake` / `veh.centre:Brake`.
- If the description atoms include `veh.lead:Brake` (e.g. a box-overlap effect), the ban removes the cause: the
  method fails. That would be a real finding about stem bans under a shared atom family.

## Code (2026-12-11)

- `traffic.py`: `CONF_KINDS` (+ "vehveh"), `DET_KINDS`, `_vtype_det`, `vehc_item`, `vehd_item`; `set_scene` sets
  priority-only control and 2-3 lanes; the ego in lane 1 with speedFactor 0.9.
- `rules.py`: `V1` parameters, `RuleEngine(script=...)`, `_vehveh` (lane changes off, the one-off trigger).
- `simulate.py`: keyed draws for every `DET_KINDS`; `script="vehveh"`; returns `v1` (trigger time, gap, cause,
  truck). `run.py`: `--confound_kind` choices from `traffic.CONF_KINDS`; the result's `confound.v1`.
- `conf_check.py`: 5th argument = the distractor's cue label (V1: `Brake`); vehicles found in the world's `veh`;
  "V1 script triggered" share.
- `exp_config/sumo_confv_{100,90}[_flip].json`.
- Local check (routes only, no SUMO): the lanes / types are right; train rho 1 gives C = D; flip swaps; the do arms
  differ only in the truck's lines.

## Small-run acceptance criteria (scene only, before the full run)

1. The script triggers in >= 0.9 of the videos.
2. Truck-only videos (no C, D): about 0 ego brakes (the truck's brake must not reach the ego).
3. Cause videos: an ego brake in most of them (target >= 0.8), the lead car's box before >= 0.9 of the brakes.
4. Cause + truck videos: the truck's `Brake` label in [o-2 s, o-0.5 s] before >= 0.6 of the brakes (the timing
   confounding).
5. Neither C nor D: about 0 brakes.

## Small run 1 (`sumo_confv_t`, 300 videos, rho 0.9; gallus 2026-12-11)

| criterion | result |
|---|---|
| 1 script triggered | 0.62-1.00 per cell (train C+D 0.86): **fail** |
| 2 truck-only brakes | train 7 brakes / 11 videos, flip 5 / 8: **fail** |
| 3 cause videos brake, lead box before | yes; box 1.00 (uninformative: the lead car is in every video) |
| 4 truck Brake in [o-2 s, o-0.5 s] (C + D) | 0.49 (train), 0.50 (ind): **fail** |
| 5 neither C nor D | train 70 brakes / 112 videos: **fail** |

Causes and fixes:
- **R2 hazard stops**: the lead car (and the truck) turned on hazard lights and stopped (R2, rate_seen 0.15/s on
  vehicles ahead); the ego braked behind the lead car without C or D. HazLit appears in the truck's labels too.
  Fix: R2 is off in V1 (`RuleEngine.step`: no `_r2` when script = vehveh).
- **Car following before R3**: the ego braked right at the lead car's brake (headway too short), so the window
  before the ego's onset mostly preceded both vehicles' Brake labels. Fix: the ego's tau 2.0 s (as the shift
  benchmark's ego), the lead car departs 2.5-4 s ahead (was 1.5-3).
- **Trigger on the ego's position**: often never met on 80 m arms. Fix: trigger when the lead car is 35-55 m into
  the edge (>= 20 m before the junction) and the ego is on the same edge, >= 5 m in, <= 70 m behind.
- conf_check: NameError in `_report_extra` (the cue label) fixed.

## Small run 2 (`sumo_confv_t2`, 300 videos, rho 0.9; after the fixes of run 1)

| criterion | result |
|---|---|
| 1 script triggered | 0.88-1.00 (train 0.98): pass |
| 2 truck-only brakes | 0 (train 11 videos, flip 8, ind 8): pass |
| 4 truck Brake in [o-2 s, o-0.5 s] (C + D) | train 0.72, ind 0.80; first truck Brake a median 0.9 s before the onset (range -1.9 .. -0.3 s): pass |
| 5 neither C nor D | 0 brakes in 121 videos: pass |
| 3 cause videos brake | **only 47 evaluated brakes in 111 train C + D videos** (gen log: R3 for the ego fired 118 times) |

- Criterion 3: about half the ego's brakes fell in the clip's first 2 s (conf_check and prim_rules skip onsets
  before frame 20: no history). On 8-11 s arms the lead car reached its trigger soon after the ego departed.
- Fix: V1 arms 12-16 s of driving (>= 130 m; `scenario.APPROACH_S`, `MIN_ARM` in `set_scene`); the trigger is tied to
  the junction (the lead car 45-65 m before the edge's end, >= 25 m left; the ego >= 25 m into the edge, <= 70 m
  behind). The clip ends 1.5-5 s after the junction entry, so the brake falls mid-clip.
- conf_check: a column "brakes in the first 2 s (skipped)".

## Small run 3 (`sumo_confv_t3`, 300 videos, rho 0.9; longer arms, trigger tied to the junction): all criteria pass

| criterion | result |
|---|---|
| 1 script triggered | 1.00 in every cell |
| 2 truck-only brakes | 0 |
| 3 cause videos brake | one brake per cause video (train C + D 112 / 111, C only 11 / 11; ind 10 / 10, 8 / 8; flip 11 / 11); 0 in the first 2 s; R3 for the ego 120 / 120 executed and seen, lag median 1.0 s |
| 4 truck Brake in [o-2 s, o-0.5 s] (C + D) | train 0.76, ind 0.90; first truck Brake a median 0.9 s before the onset |
| 5 neither C nor D | 0 brakes in 121 videos |

Next: the full benchmark (conf_bench, rho 1 / 0.9), do-pairs, CS, frozen method, no-int ablation, baselines.

## Baseline: old defaults, no interventions (`sumo_confv_{100,90}/sync/20261211-162451_conf_bench`)

eps 0 (no perception noise). P / R / FA/min at every budget (0.25-1.5 identical):

| rho | test | R (rule) | R + timing | GBM (val thr.) |
|---|---|---|---|---|
| 1 | independent | `veh.any:hw>=2.4 & veh.largest:Brake@[0-5)` | 0.660 / 1.000 / 0.77 | 0.545 / 0.529 / 0.67 |
| 1 | **flipped** | same | 0.485 / 1.000 / **1.59** | **0.000 / 0.000 / 1.53** |
| 0.9 | independent | `veh.lead:Brake@{[0-5),[5-10)}` (the true rule) | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 |
| 0.9 | flipped | same | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 |

- **rho 1: both are fooled.** The rules take "the largest vehicle brakes" (the truck is the largest whenever it is
  there). It is a *binding* shortcut: without the truck, `largest` binds the lead car, so the rule still detects
  every brake (recall 1.0), but every truck-only brake is a false alarm (flipped FA 1.59). The GBM is fooled
  completely: flipped recall 0 at its val threshold (and at its test threshold up to budget 1).
- **rho 0.9: no confounding left.** The 10% decorrelated train videos (C without D, D without C: 116 + 112) are
  enough for both: the rules find `veh.lead:Brake`, the GBM is perfect too. V1's confounding is all or nothing
  between rho 1 and 0.9 (unlike B1b). A dial between (0.95, 0.98, 0.99) would show where it breaks.
- Next (running on gallus, `v1all`): frozen settings with interventions, no-int, GBM / former baselines, CS.
