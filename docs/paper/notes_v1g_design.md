# V1g: graded V1, a partial shortcut against a two-literal true rule (2026-12-11)

Why: `notes_experiments_plan.md` sec. 13-13c. In E1 / V1, the shortcut is perfect in train and the true rule has one
literal. In B1 / B1b, the shortcut is refuted. V1g sits between the two, which is the realistic case:
- the true rule needs two literals, and each parent alone is weak;
- the shortcut is partly predictive (P_s, R_s about 0.6-0.8);
- shortcut combinations ("truck brakes & lead close", "truck brakes & lead brakes") compete with the true rule in the
  search.

Questions:
- Does the no-int search find the true rule, or certify that it is tied (13a)?
- Is it ever lost by the unsafe beam steps (13c; `--pr_trace`)?
- Do interventions recover it?
- How do the GBM / former degrade?

## Design (`--confound_kind vehvehg`; everything else as V1)

| part | V1g |
|---|---|
| lead car `vehc` | in every video; brakes with p 0.6 (`DEFAULTS["v1g"]["p_lead_brake"]`); departs **close** (2.0-2.8 s before the ego, ~25-35 m) with p 0.7, else **far** (4.5-6.0 s, ~55-75 m) |
| ego's brake | R3 only if the braking lead car is <= 45 m ahead (`rules.V1G["r3_max_gap_m"]`). Event E = lead brakes AND close, P(E) = 0.42 |
| truck `vehd` | **in every video** (no `veh.count>=2` shortcut), lane 2, lane changes off; brakes at the trigger only if typed `LarVeh__vehdB`. D = it brakes |
| shortcut strength | train: P(D \| E) = R_s = `--confound`, P(E \| D) = P_s = `--confound_ps` (default R_s); P(D \| not E) = R_s P(E) (1 - P_s) / (P_s (1 - P(E))) (`traffic.confound_probs_g`); ind: (0.5, 0.5); flip: (1 - a, 1 - b) |
| grid | `sumo_confg_<R_s>` with P_s = R_s: 60, 80, 100 (100 = V1's rho 1 with the two-literal truth) |
| trigger | as V1; max gap at the trigger 95 m (far leads) |
| do-pairs | do(truck): `__ped1` = the truck present and braking, `__ped0` = no truck |
| meta | `confound`: cause = E, distractor = D, `lead_brakes`, `close`, `ps`, `p_d`; `confound.v1`: gap and close at the trigger |
| refs | `configs/hyp/audit_confg.json`, `trace_confg.json`. True: `veh.lead:Brake & veh.lead:hw<4`. Shortcut: `veh.largest:Brake`, `& veh.lead:hw<4`, `& veh.lead:Brake`. Parents: `veh.lead:Brake`, `veh.lead:hw<4`. **The hw cut names are the defaults; check them against the atoms after the small run (quantile cuts)** |

Expected in train at (0.6, 0.6), from P(E) 0.42:
- truck brakes alone: P about 0.6;
- `truck brakes & lead brakes`: P about 0.83;
- `truck brakes & lead close`: P about 0.76;
- `lead brakes` alone: P 0.7;
- the true rule: P 1.

## Local check (routes only, 3000 draws per cell)

| (R_s, P_s) | train P(D \| E) / P(E \| D) | flip | p_d |
|---|---|---|---|
| (1, 1) | 1.000 / 1.000 | 0.000 / 0.000 | (1, 0) |
| (0.6, 0.6) | 0.614 / 0.578 | 0.416 / 0.291 | (0.6, 0.290) |
| (0.8, 0.8) | 0.813 / 0.778 | 0.198 / 0.140 | (0.8, 0.145) |

Other checks:
- P(E) is 0.415 in every role.
- The departure gaps are close 2.0-2.8 s and far 4.5-6.0 s.
- The do arms differ only in the truck's line.
- V1 (`vehveh`) routes are unchanged (rho 1: 250 / 250 C = D).

## Small-run acceptance criteria (scene only)

1. The script triggers in >= 0.9 of the videos, in the far cells too (the trigger window is tighter for far leads).
2. Lead brakes & close: an ego brake in >= 0.8 of the videos, outside the first 2 s.
3. **Lead brakes & far: about 0 ego brakes** (no car-following brake after the far lead slows down). This is the
   new risk of V1g.
4. Lead does not brake: about 0 ego brakes; the truck's brake alone: about 0.
5. E + D: the truck's `Brake` in [o-2 s, o-0.5 s] before >= 0.6 of the brakes.
6. The gap at the trigger: close cells <= 45 m in >= 0.95, far cells > 45 m in >= 0.95.
7. Cue onsets without an ego brake in 3 s, train: about (1 - P_s) of the truck's brakes (here they are intended:
   P_s < 1).
