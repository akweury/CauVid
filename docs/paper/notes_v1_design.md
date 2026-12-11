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
