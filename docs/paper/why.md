# C2 grounded: does the system name the object that caused the brake? (SUMO why datasets)

Per SUMO why dataset (the ego's AV-Brake onsets of the test videos with the candidate objects and their causes): does the
system name the object that caused the brake? Each candidate taken out of the input (its boxes deleted, every atom
recomputed), the alarms in the 2 s before the onset compared. Rules only = the main system (R alone or the ranked list,
budgets_list_pure); GBM = the reasoner swapped for a GBM on the same atoms, the rest of the system unchanged (a
component swap, not a race).
Main measure, the system-level but-for (strict), on the single-cause events the system detects at budget 1:
  nec    removing the cause leaves no alarm in the window (the alarm depends on the cause)
  spec   removing another candidate keeps the alarm (it does not depend on non-causes)
  top-1  the candidates whose removal leaves no alarm = G: |G & cause| / |G| (0 if G is empty)
  random 1 / candidates on the same events; both: the events both detect, rules - GBM [95 % bootstrap]
Graded (secondary, the old why_eval style): blamed = the candidate whose removal removes the most alarm frames, ties by
the score drop - rewards any small dependence (a GBM's P moves with every object: with 1-2 candidates per event a free
hit); score level = every event, the largest drop of the window's mean score (a rule system without firing rules has no
score: 'none').
Truths: injected (the agents of the generator's injected rules R1 / R3 that fired toward the brake; exact) and but-for
(the brake is gone in the re-simulation without the object; noisier).

Runs: `why_<exp>` (scripts/why_c2.sh). Red light: runs before the fix of 2026-12-23 evening (no 'tl_edit' in the JSON) turned it green only (invisible without colour labels), later ones delete the signal head's boxes; 'causes in input' counted dropped atoms before the fix.

## Truth: injected causes

Strict (system-level but-for), budget 1.0; cells: n / nec / spec / top-1.

| dataset | events (single) | causes in input | rules only | GBM | both: n, rules - GBM top-1 | random (rules / GBM events) | @0.25 top-1: rules / GBM (n) | tl edit |
|---|---|---|---|---|---|---|---|---|
| sumo_ped_l1 | 66 (62) | 1.00 | 17 / 0.65 / 0.90 / 0.65 | 32 / 0.75 / 0.81 / 0.72 | 14, +0.11 [-0.18, +0.39] | 0.75 / 0.72 | 0.75 / 0.75 (12 / 16) | green |
| sumo_ped_l0s | 39 (35) | 1.00 | 10 / 0.80 / 1.00 / 0.80 | 14 / 0.79 / 0.83 / 0.75 | 6, +0.17 [+0.00, +0.50] | 0.90 / 0.81 | 0.83 / 0.88 (6 / 8) | green |
| sumo_ped_l0 | 50 (49) | 1.00 | 22 / 0.41 / 0.82 / 0.39 | 17 / 0.59 / 0.78 / 0.56 | 10, +0.05 [+0.00, +0.15] | 0.77 / 0.75 | - / 0.33 (0 / 6) | green |
| pooled | 155 | | 49 / 0.57 / 0.87 / 0.56 | 63 / 0.71 / 0.81 / 0.68 | 30, +0.10 [-0.05, +0.27] | | | |

Graded and score level (secondary), budget 1.0:

| dataset | rules: det / top-1 (none) | GBM: det / top-1 (none) | score level rules / GBM (rules none) | lead first / nearest / random (all events) | rules expl names a cause |
|---|---|---|---|---|---|
| sumo_ped_l1 | 18 / 0.67 (0.28) | 33 / 0.94 (0.00) | 0.18 / 0.86 (0.80) | 0.65 / 0.64 / 0.75 | 0.67 |
| sumo_ped_l0s | 11 / 0.82 (0.18) | 17 / 0.88 (0.00) | 0.26 / 0.85 (0.74) | 0.77 / 0.77 / 0.82 | 0.82 |
| sumo_ped_l0 | 23 / 0.74 (0.09) | 18 / 0.89 (0.00) | 0.62 / 0.88 (0.24) | 0.80 / 0.80 / 0.80 | 0.75 |

By cause kind (sumo_ped_l1, injected causes, strict, budget 1.0):

| kind | events | in input | rules only: n / nec / spec / top-1 | GBM: n / nec / spec / top-1 |
|---|---|---|---|---|
| pedestrian | 54 | 1.00 | 16 / 0.62 / 0.90 / 0.62 | 22 / 0.64 / 0.71 / 0.59 |
| lead | 12 | 1.00 | 1 / 1.00 / - / 1.00 | 10 / 1.00 / 1.00 / 1.00 |

## Truth: but-for causes

Strict (system-level but-for), budget 1.0; cells: n / nec / spec / top-1.

| dataset | events (single) | causes in input | rules only | GBM | both: n, rules - GBM top-1 | random (rules / GBM events) | @0.25 top-1: rules / GBM (n) | tl edit |
|---|---|---|---|---|---|---|---|---|
| sumo_ped_l1 | 89 (79) | 0.97 | 12 / 0.67 / 0.85 / 0.67 | 51 / 0.73 / 0.87 / 0.69 | 10, +0.00 [+0.00, +0.00] | 0.58 / 0.61 | 0.83 / 0.66 (6 / 28) | green |
| sumo_ped_l0s | 58 (53) | 0.97 | 10 / 0.60 / 0.71 / 0.60 | 25 / 0.28 / 0.78 / 0.28 | 8, +0.00 [+0.00, +0.00] | 0.68 / 0.69 | 0.71 / 0.30 (7 / 15) | green |
| sumo_ped_l0 | 41 (37) | 0.96 | 26 / 0.15 / 0.81 / 0.15 | 20 / 0.25 / 0.71 / 0.23 | 18, -0.03 [-0.17, +0.08] | 0.72 / 0.68 | - / 0.29 (0 / 7) | green |
| pooled | 188 | | 48 / 0.38 / 0.81 / 0.38 | 96 / 0.51 / 0.82 / 0.48 | 36, -0.01 [-0.08, +0.04] | | | |

Graded and score level (secondary), budget 1.0:

| dataset | rules: det / top-1 (none) | GBM: det / top-1 (none) | score level rules / GBM (rules none) | lead first / nearest / random (all events) | rules expl names a cause |
|---|---|---|---|---|---|
| sumo_ped_l1 | 13 / 0.69 (0.15) | 57 / 0.77 (0.09) | 0.10 / 0.73 (0.88) | 0.89 / 0.83 / 0.64 | 0.69 |
| sumo_ped_l0s | 10 / 0.60 (0.10) | 29 / 0.34 (0.28) | 0.11 / 0.33 (0.83) | 0.90 / 0.90 / 0.76 | 0.60 |
| sumo_ped_l0 | 27 / 0.30 (0.33) | 20 / 0.25 (0.35) | 0.27 / 0.44 (0.44) | 0.88 / 0.88 / 0.70 | 0.34 |

By cause kind (sumo_ped_l1, but-for causes, strict, budget 1.0):

| kind | events | in input | rules only: n / nec / spec / top-1 | GBM: n / nec / spec / top-1 |
|---|---|---|---|---|
| lead | 40 | 1.00 | 6 / 1.00 / 1.00 / 1.00 | 29 / 0.93 / 0.94 / 0.90 |
| junction_vehicle | 23 | 0.87 | 2 / 0.50 / 0.67 / 0.50 | 9 / 0.89 / 0.73 / 0.78 |
| pedestrian | 19 | 1.00 | 3 / 0.33 / 0.75 / 0.33 | 3 / 0.67 / 0.80 / 0.67 |
| red_light | 18 | 1.00 | 1 / 0.00 / - / 0.00 | 10 / 0.00 / 0.83 / 0.00 |

## AV-Brake detection of the same runs (test recall / FA per min)

| dataset | rules only @1 | GBM @1 | rules only @0.25 | GBM @0.25 | system @1 / @0.25 |
|---|---|---|---|---|---|
| sumo_ped_l1 | 0.23 / 0.56 | 0.61 / 0.79 | 0.13 / 0.18 | 0.31 / 0.21 | list / list |
| sumo_ped_l0s | 0.18 / 0.77 | 0.46 / 1.11 | 0.09 / 0.26 | 0.18 / 0.25 | R+list / list |
| sumo_ped_l0 | 0.55 / 0.94 | 0.50 / 0.95 | 0.00 / 0.00 | 0.22 / 0.42 | R+list / none |

## Examples (sumo_ped_l1, first budget; the rules of one alarm frame, each with the objects whose removal stops it)

- sumo_00139 @ 56: injected -; but-for lead:v17; rules blame lead:v17; GBM blames lead:v17 (9 alarm frames)
  - `tl.any:h<0.04@[0-5) & veh.v:{latm<2.5@[5-20) & latm<9.9@[0-20) & z<57}` -> lead:v17
- sumo_00168 @ 54: injected -; but-for lead:v6; rules blame lead:v6; GBM blames lead:v6 (3 alarm frames)
  - `veh.any:in_lane@[20-40) & ped.any:closing>9.3@[0-5)` -> lead:v6
- sumo_00210 @ 57: injected pedestrian:p0; but-for -; rules blame pedestrian:p0; GBM blames pedestrian:p0 (4 alarm frames)
  - `veh.any:in_lane@[20-40) & ped.any:closing>7.1@[0-5)` -> pedestrian:p0, lead:v7
- sumo_00595 @ 86: injected -; but-for lead:v6; rules blame lead:v6; GBM blames lead:v6 (8 alarm frames)
  - `veh.any:off<0.025@[20-40) & ped.any:ttc<3.4` -> lead:v6

