# Benchmark environments: design and progress tracker

Living table (agreed with the user on 2026-12-11). **Update it after every experiment**: a step is ✅ done, 🔄
running / in progress, ⚠️ done with a problem (see the note), ❌ failed, ⬜ not started, — not applicable. The
design discussion is in `notes_experiments_plan.md` sec. 10; per-environment details in the notes linked in the last
column.

Common protocol: head AV-Brake (ego; A1: agent head), rho 1 / 0.9, eps 0 / 0.1 / 0.3 on the cause, independent and
flipped test, do-pairs on the distractor (k = 2, frozen settings of `notes_confounding_noise.md`), thresholds on val
at fixed FA/min budgets. An environment is accepted only by the method-free checks (scene checks + strongest-shortcut
CS), never by the method's results.

## 1. Design

| id | cause | distractor | class relation | shortcut differs by | confounding from | plausible shortcut | tests |
|---|---|---|---|---|---|---|---|
| E1 | junction control, must yield (bk, not an agent) | pedestrian on the sidewalk | different (bk vs ped) | agent class | injected rho | no | the simplest case: a class-level ban suffices |
| B1 | pedestrian crossing (ped) | pedestrian pacing at the curb (ped) | same group | action family (xing vs Mov) | injected rho | weak | ban scope must be the atom family, not the class |
| B1b | pedestrian crossing (ped) | pedestrian waiting at the curb, timed with the event (ped) | same group | action family + earlier | injected, timed | yes | interventions are necessary |
| V1 | lead vehicle brakes (R3; car) | truck in the adjacent lane brakes at the same time (veh) | same group, same family (Brake) | role / selector (lead vs any) | injected rho | yes | binding: the true rule must survive via `veh.lead:Brake` |
| V2 | red traffic light (tl) | oncoming vehicles stopping (veh) | different (tl vs veh) | agent class | natural common cause (signal phase) | yes | confounding the simulator makes by itself |
| V3 | cyclist entering the ego's lane (Cyc) | motorbike in the adjacent lane (Mobike) | same group (cyc), other subclass | role / position + speed | injected rho | yes | the cyc group; subclasses inside a group |
| V4 | pedestrian stepping out behind a stopped bus (occluded at the brake) | the stopped bus (Bus) | different (ped vs veh) | visibility over time | natural (occlusion) + injected rho | yes | memory: cause in the past, shortcut in the present |
| M1 | pedestrian crossing OR lead vehicle brakes | waiting pedestrian (correlated with the pedestrian cause only) | mixed | action family | injected rho | yes | a disjunctive truth: keep both true rules |
| M2 | pedestrian crossing (ped) | waiting pedestrian + cyclist at the curb, both timed | mixed | class + family | injected, timed | yes | two intervention targets |
| A1 (optional) | lead car brakes for a pedestrian in front of it (R1 of another driver) | pedestrian on the other side | different | class + position | injected rho | yes | an agent head (Car:Brake) |

Dials on B1b (not environments; x-axis = CS): timing strength (old B1c), lead-time variance (old B1d), P(cue
without an event) (old B1e).

## 2. Progress

Columns:
- gen: generator code + data;
- scene: scene checks (`conf_check.py`);
- do: do-pairs with unchanged brakes;
- CS: strongest-shortcut confounding strength;
- method: frozen settings;
- no-int: ablation without interventions;
- GBM: plain GBM;
- GBM+int: `--pr_gbm_int` data / balance / ban;
- former: `--pr_baseline_model former` (none / ban).

| id | gen | scene | do | CS | method | no-int | GBM | GBM+int | former | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | ✅ | ✅ | ✅ | ✅ 0.49-0.66 (rho 1), 0.03-0.52 (rho 0.9) | ✅ | ⬜ | ✅ | 🔄 (felis, `_gban/_gdata/_gbalance`) | ⬜ | `notes_confounding_noise.md` |
| B1 | ✅ | ✅ | ✅ 0 / 40 changed | 🔄 rerun after the ranking fix (`_cs2`) | ✅ | ⬜ | ✅ | ⬜ | ⬜ | `notes_b1_design.md` sec. 1-9, 14 |
| B1b | ✅ | ✅ | ✅ 2 / 46 changed | 🔄 rerun after the ranking fix (`_cs2`) | ✅ | ✅ flipped FA 0.13-0.56 | ✅ | 🔄 (felis) | ⬜ | `notes_b1_design.md` sec. 10-17 |
| V1 | ✅ (felis; 3009 videos, train 2040 / val 360 / ind 281 / flip 327) | ✅ small run 3 | ✅ 0 / 100 changed (200 pairs, ego deviation 0) | 🔄 | 🔄 `_frozen` | 🔄 `_noint` | ✅ rho 1 fooled (flipped R 0.00, FA 1.53); rho 0.9 perfect | 🔄 `_gban/_gdata` | 🔄 `_fnone/_fban` | `notes_v1_design.md` |
| V2 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| V3 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| V4 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| M1 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| M2 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| A1 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | optional |

## 3. Headline numbers (flipped test @ 0.25 FA/min, P / R / FA/min; filled as results come)

| id | rho / eps | method | no-int | GBM | GBM+ban | GBM+data | former | former+ban |
|---|---|---|---|---|---|---|---|---|
| B1b | 1 / 0.1 | 1.000 / 0.799 / 0.00 | 0.484 / 0.780 / 0.56 | 0.674 / 0.805 / 0.27 | | | | |

## Log

- 2026-12-11: `--pr_counterex N` (counterexample curve) implemented; V1 curve queued.
- 2026-12-11: V1 baseline (old defaults, no int): rho 1 rules take `veh.largest:Brake` (binding shortcut, flipped FA 1.59), GBM fully fooled (flipped recall 0); rho 0.9 both perfect.
- 2026-12-11: V1 full data + do-pairs on felis (0 / 100 pairs with a brake changed); all runs queued on felis (screen v1all). Note: felis and gallus storage are separate.
- 2026-12-11: V1 small run 3: all five scene criteria pass; full generation next.
- 2026-12-11: V1 small run 2: criteria 1, 2, 4, 5 pass; half the brakes in the first 2 s; fixed (longer arms, trigger tied to the junction).
- 2026-12-11: V1 small run 1: brakes without C or D (R2 hazard stops), truck Brake before only 0.49 of the brakes; fixed (R2 off, ego tau 2, trigger on the lead car).
- 2026-12-11: V1 generator (`--confound_kind vehveh`), configs and conf_check support written; routes checked locally.
- 2026-12-11: table created; E1 / B1 / B1b filled from the earlier notes; CS rerun and GBM+int running on felis.
