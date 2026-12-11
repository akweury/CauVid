# V2: red light vs oncoming vehicles stopping (design draft 2026-12-11)

Part of the 10-environment benchmark (`benchmark_envs.md`). The third confounded environment after E1 and V1.

## Lesson from B1 / B1b (why the design starts from CS)

After the ranking fix, B1 / B1b have CS 0.00-0.07: the distractor's cue (pacing / waiting pedestrian) also appears
far from any brake, so the observational data already refutes the shortcut (alone tp/fp 69/501 and 3/289). A
confounded environment needs:
1. **cue => event in train**: the distractor's cue never occurs without the ego's brake (P(cue | no brake) ~ 0);
2. **event => cue in train**: at rho 1, every brake has the cue in its detection window;
3. the cue in [o-2 s, o-0.5 s] before the onset (it must be usable by a detector).

E1 and V1 meet these. V2 is designed for them and checked by a sixth scene criterion (below) before the full run.

## Idea

Under the default signal program, opposite approaches share a phase: when the ego's light turns red, the oncoming
traffic also gets red and stops at its stop line, at the same time. "The cars across the junction stop" is a
real-world shortcut ("others stop, so I stop"). The confounding comes from the signal program (a common cause), not
from a scripted brake: the oncoming cars stop because of their own red.

- Train: the shared phase (C = ego red, D = oncoming red, D = C with prob. rho).
- Counterexamples / flipped test: a split program (leading / lagging green): ego red with oncoming green (C, not D:
  oncoming cars drive through), ego green with oncoming red (D, not C: oncoming cars stop, the ego drives on).

## Design

| part | V2 |
|---|---|
| road | one 4-arm `traffic_light` junction (`CONTROLS = traffic_light`), 2 lanes per direction; arms 12-16 s (as V1) |
| ego | straight, deterministic (sigma 0, speedDev 0), lane changes off; **no lead car** (no car following) |
| cause C | the ego's link turns amber -> red once, when the ego is 35-60 m before its stop line (p = 0.5); else it stays green |
| distractor D | 1-2 oncoming cars `vehd` (straight only, no turns), timed to be 30-60 m before their stop line at the trigger; their link turns amber -> red with C (train: P(D \| C) = rho, P(D \| not C) = 1 - rho), else green; when green they drive through |
| other traffic | none (no cross traffic, no pedestrians): no other reason to stop |
| script | rule engine `_tlveh`: at the trigger, per-link states via `setRedYellowGreenState` (ego link and oncoming links set independently, the rest red), amber 3 s, then held (the program stops switching); keyed draws per video (same in both do arms) |
| ego's brake | SUMO's own reaction to amber / red (no rule-engine brake) |
| oncoming brake | the same, for their own red; `Brake` labels from the speed drop |
| do-pairs | remove the oncoming cars (`remove_vehicle`, arms `__ped1` / `__ped0`), `--pr_int_agent vehd --pr_int_class veh` |
| CS | `--pr_cs_cause_agent` = the ego's signal head (TL tube); `--pr_cs_exclude bk:must_yield` |
| refs | true: `tl.largest:Red`, `bk:must_yield`; shortcut: `veh.any:Brake`, `veh.centre:Brake` (oncoming cars sit near the image centre), `veh.any:v_obj<0.5` (stopped); ambiguous: `veh.count>=1` |

What V2 tests, compared with E1 and V1:
- **Natural common cause** (the signal program) instead of an injected co-occurrence; simultaneous timing (as V1).
- **Different class** (tl / bk vs veh): the ban can be class-level (as E1). Since there is no lead car, every veh
  atom describes the distractor.
- A plausible shortcut that human drivers use too.

## Open choices (decide before coding)

1. **Noise eps on the cause**: `--pr_bk_noise` only flips stop signs today. For V2 it must flip the perceived red,
   both `bk:must_yield` (from `tl_red`) and the TL box's `Red` label, for the whole video with prob. eps. Proposal:
   `--pr_tl_noise eps` (a missed red: red -> green in bk and labels).
2. **Rule-search access to the light**: `tl.largest:Red` exists (GROUPS["tl"], selector largest). Check in the small
   run that it is in the atoms and fires before the onsets.
3. **Amber**: both see amber first. Keep amber 3 s (realistic); the cue (oncoming Brake) and the cause (Amber / Red)
   then start at the same moment.

## Small-run acceptance criteria (scene only)

1. The script triggers in >= 0.9 of the videos.
2. D without C: about 0 ego brakes (the oncoming stop must not reach the ego).
3. C videos: an ego brake in >= 0.8 of them, outside the first 2 s, the TL box's `Red` / `Amber` before >= 0.9.
4. C + D: oncoming `Brake` in [o-2 s, o-0.5 s] before >= 0.6 of the brakes.
5. Neither C nor D: about 0 brakes.
6. **(new, the B1 lesson)** Train: oncoming `Brake` labels with no ego brake within 3 s: about 0 at rho 1 (no
   refuting cue occurrences).

## Code plan

- `traffic.py`: `CONF_KINDS` + `"tlveh"`; `set_scene`: one TL junction, 2 lanes, long arms; `vehd_item` variant for
  oncoming cars (opposite arm, straight); the ego straight, no lead car, no other demand.
- `rules.py`: `TLV` parameters, `_tlveh` (trigger, per-link states, amber then red, hold).
- `simulate.py` / `run.py`: keyed draws for `tlveh`, `meta.confound.tlv` (trigger time, C, D, links).
- `prim_rules.py`: `--pr_tl_noise` (open choice 1).
- `conf_check.py`: criterion 6; cue label `Brake`, cause label `Red`.
- configs: `sumo_conftl_{100,90}[_flip].json`, `configs/hyp/audit_conftl.json`, `trace_conftl.json`.
