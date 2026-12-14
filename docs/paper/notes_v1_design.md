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

## Full results (2026-12-11; frozen settings, `sumo_confv_{100,90}/sync/20261211-16*_conf_noise_*` / `-17*`)

Reading note: `summary.md` of conf_noise printed form A's rules, but in precise mode (`--pr_r_mode precise`) R is the
precise cover ("Precision-first R ... chosen rule"). The baseline section above quotes form A
(`veh.any:hw>=2.4 & veh.largest:Brake`); the R that was actually evaluated is listed below. Fixed in
`scripts/conf_noise.sh` (prints R's rules in precise mode).

Rule R actually evaluated (flipped test):

| rho / eps | frozen (with interventions) | no-int |
|---|---|---|
| 1 / 0 | `veh.centre:Brake` | `veh.centre:Brake` (val tie with `veh.largest:Brake`: both 184/184, P 1.00; won by order) |
| 1 / 0.1 | `veh.centre:Brake@[5-20)` | `veh.largest:Brake & ego:speed<0.1` (the shortcut) |
| 1 / 0.3 | `veh.centre:Brake@[0-5)` | `veh.largest:Brake & ego:speed<0.1` (the shortcut) |
| 0.9 / 0 | `veh.centre:Brake@[0-5)` | same |
| 0.9 / 0.1 | `veh.centre:Brake@[0-5)`; `ego:speed>0.05 & bk:dist_junction<100@[0-20)` | `veh.centre:Brake@[0-5)`; `veh.largest:Brake@[0-5) & !veh.count>=2` |
| 0.9 / 0.3 | same as 0.1 | `veh.any:hw>=2.6 & veh.largest:Brake@[0-5)`; `veh.largest:Brake@[0-5) & !veh.count>=2` |

Interventions (rho 1, every eps): 2 informative do-pairs, 0 changed brakes -> the truck's atom families banned with
stem scope (127 stems), among them `veh.any:Brake` and `veh.largest:Brake`; `veh.lead:Brake` and `veh.centre:Brake`
are **not** banned (only the lead car's non-Brake stems the truck disturbs, e.g. `veh.lead:Jun`). **The binding test
passes**: the selector separates cause and distractor inside one atom family.

Strongest-shortcut CS (cause removed): rho 1: 1.00 at every eps (`veh.any:Brake`); rho 0.9: 0.00 (eps 0), 0.01
(eps 0.1), 0.79 (eps 0.3: `veh.any:z>=16 & veh.largest:Brake@[0-5)`, noise on the cause makes the truck look causal).

Flipped test at budget 0.25 FA/min (val thresholds; P / R / FA/min):

| rho / eps | method | no-int | GBM | GBM+ban | GBM+data | former | former+ban |
|---|---|---|---|---|---|---|---|
| 1 / 0 | **1.000 / 1.000 / 0.00** | 1.000 / 1.000 / 0.00 (tie luck) | 0.000 / 0.000 / 1.53 | 1.000 / 1.000 / 0.00 | 0.217 / 0.204 / 1.13 | 0.124 / 0.153 / 1.61 | 0.994 / 1.000 / 0.01 |
| 1 / 0.1 | **1.000 / 0.611 / 0.00** | 0.455 / 0.904 / 1.61 | 0.000 / 0.000 / 1.71 | 0.877 / 0.904 / 0.19 | 0.417 / 0.777 / 1.63 | 0.098 / 0.121 / 1.66 | 0.882 / 0.904 / 0.18 |
| 1 / 0.3 | **1.000 / 0.694 / 0.00** | 0.391 / 0.694 / 1.61 | 0.011 / 0.013 / 1.74 | 0.624 / 0.694 / 0.64 | 0.379 / 0.662 / 1.63 | 0.134 / 0.172 / 1.72 | 0.686 / 0.694 / 0.47 |
| 0.9 / 0 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 0.924 / 1.000 / 0.12 | 0.924 / 1.000 / 0.12 |
| 0.9 / 0.1 | 0.827 / 0.911 / 0.28 | 0.911 / 0.911 / 0.13 | 0.655 / 0.911 / 0.72 | 0.899 / 0.911 / 0.15 | 0.676 / 0.911 / 0.66 | 0.614 / 0.911 / 0.85 | 0.911 / 0.911 / 0.13 |
| 0.9 / 0.3 | 0.873 / 0.701 / 0.15 | 0.742 / 0.713 / 0.37 | 0.554 / 0.720 / 0.90 | 0.674 / 0.720 / 0.54 | 0.504 / 0.720 / 1.08 | 0.458 / 0.720 / 1.28 | 0.716 / 0.720 / 0.44 |

Findings:
1. **rho 1: both neural baselines are fooled completely** (GBM flipped recall 0.00-0.01, former 0.12-0.17, FA/min
   1.5-1.7). The method keeps precision 1.00 and 0 FA/min at every eps.
2. **No-int rules are fooled once there is noise** (eps 0.1 / 0.3: R = the truck rule, flipped FA 1.61). At eps 0
   they are right only by the order of a val tie (`centre` vs `largest`, both perfect on val; CS 1.00 says the data
   cannot tell them apart). The paper should not count eps 0 no-int as a success.
3. **Our ban transfers to the baselines**: GBM+ban and former+ban recover (eps 0 perfect; eps 0.1 P 0.88, R 0.90).
   So the gain is from the intervention verdict (which atom families to drop), and it is model-agnostic. Do-pair
   rows alone (`data`) barely help: 200 pairs vs 2040 train videos (GBM flipped R 0.20 at eps 0).
4. **Method vs GBM+ban under noise**: the method has higher precision (FA 0.00 vs 0.19 / 0.64), lower recall at eps
   0.1 (0.611 vs 0.904). The recall loss is the rule's window (`@[5-20)` chosen at eps 0.1, val recall 0.707); with
   10% of the videos missing the lead car the ceiling is about 0.9. Open: why plain `veh.centre:Brake` (val recall 1.00
   at eps 0) was not kept at eps 0.1.
5. rho 0.9: no confounding (CS 0.00-0.01) except at eps 0.3 (CS 0.79); there no-int rules take the truck rules
   (FA 0.37) and the method stays at 0.15.

Counterexample curve (eps 0, rho 0.9 data thinned, `_cx<N>` with interventions, `_cxn<N>` without): the rules are
perfect at every N, with or without interventions (the `centre` tie again), so **at eps 0 the curve only measures the
GBM**: flipped P / R / FA: N 0: 0.256 / 0.363 / 1.65; 5: 0.486 / 1.000 / 1.58; 10: 0.766 / 1.000 / 0.46; 20: 0.870
/ 0.898 / 0.20; 50: 0.902 / 0.987 / 0.16. Next: the curve at eps 0.1, where the no-int rules fail.

### Counterexample curve at eps 0.1 (`sumo_confv_90`, thinned; `_cx1_<N>` with interventions, `_cxn1_<N>` without; gallus 2026-12-11)

Flipped test, budget 0.25, P / R / FA/min (the GBM is the same in both, it does not use interventions):

| N | eff. rho | method | no-int | GBM | no-int R |
|---|---|---|---|---|---|
| 0 | 1.000 | **1.000 / 0.904 / 0.00** | 0.483 / 0.911 / 1.45 | 0.086 / 0.096 / 1.51 | `veh.any:size_steady & veh.largest:Brake@[0-20)` |
| 5 | 0.999 | **1.000 / 0.904 / 0.00** | 0.514 / 0.911 / 1.28 | 0.474 / 0.911 / 1.51 | `veh.any:size_steady & veh.any:Brake` |
| 10 | 0.996 | **1.000 / 0.904 / 0.00** | 0.917 / 0.911 / 0.12 | 0.610 / 0.911 / 0.87 | `veh.any:Brake & veh.largest:size_steady` |
| 20 | 0.992 | **1.000 / 0.904 / 0.00** | 0.917 / 0.911 / 0.12 | 0.486 / 0.911 / 1.44 | `veh.any:Brake@[0-20) & veh.largest:size_steady` |
| 50 | 0.978 | 0.979 / 0.911 / 0.03 | 0.688 / 0.898 / 0.61 | 0.673 / 0.911 / 0.66 | `veh.any:closing>0.076 & veh.any:Brake@[0-5)`; `veh.largest:v_obj<11 & veh.largest:Brake@[0-5)` |
| 100 | 0.956 | 0.872 / 0.911 / 0.20 | 0.535 / 0.879 / 1.14 | 0.615 / 0.911 / 0.85 | as N 50 + `bk:dist_junction<83` |

Method's R: `veh.centre:Brake` (N 0: unwindowed; else `@[0-5)`). From N 50 on, a second rule is added:
`ego:speed>0.05 & bk:dist_junction<100@[0-20)` ("moving near a junction").

Findings:
1. **With interventions, the method is flat and perfect up to eff. rho 0.992** (P 1.00, FA 0). The recall of 0.90 is
   the noise ceiling (the lead car missing in 10% of the videos).
2. **The GBM never recovers at eps 0.1 within this range** (FA 0.66-1.51 for every N <= 100, eff. rho >= 0.956). At
   eps 0 it recovered by N 20 (FA 0.20). Noise on the cause makes the truck worth more to it.
3. **No-int rules: not monotone.** They are fooled at N 0-5 (FA 1.3-1.5), fine at N 10-20 (FA 0.12), and worse
   again at N 50-100 (FA 0.61 / 1.14).
   - They always pick `veh.any:Brake` (lead OR truck). In the noisy videos (lead car not perceived) they also pick a
     truck rule (`veh.largest:Brake & ...`).
   - One seed per point. The non-monotone part may be variance or the hp choice on val; seeds needed.
4. **The method's weak point: the "near junction" rule.** From N 50 on, R adds
   `ego:speed>0.05 & bk:dist_junction<100`, which explains the noisy videos' brakes by nothing about the scene.
   - It costs FA 0.03 / 0.20, and it is the same rule that gave the frozen rho 0.9 eps 0.1 run its FA 0.28 (worse
     than no-int there).
   - This contradicts "few concise rules; imprecision is blamed on missing predicates, not patched with weak rules"
     (`concise-rules-imperfect-predicates`). The precise cover accepts it on its val precision.
   - To fix: require a rule to name a scene agent or event, or test that it is stable across the val envs
     (`--pr_envs`), or count it as a missing-information onset instead.

#### The "near junction" rule (`ego:speed>0.05 & bk:dist_junction<100@[0-20)`): not a val-overfit, a confounded proxy (2026-12-11)

User's question: why would "moving and entering 100 m of the junction -> brake" be wrong? It is not wrong as a rule
type. The test is whether it holds. In V1 the ego drives straight on a priority main road, and no junction mechanism
brakes it.
- It is not the winner's curse: 14 candidates, 53 / 54 val onsets.
- Adding it costs R FA on the *independent* test too: 0 -> 0.18; flipped 0 -> 0.34.
- The new FAs fall almost only in videos without a brake: ind 16 videos (13 without an onset), flip 36 (34 without).
  There are more on flip, where D-only videos are more frequent. So the rule's firing correlates with the truck's
  brake (D) by some mechanism, unverified; a guess is clip timing or the ego's speed profile.
- Why val cannot catch it: after `--pr_counterex` thinning, val has the same confounding as train (by design). Any
  proxy of D passes val. More val splits, a larger val or a smaller train do not change this (the user's objection
  to the "split val in two" proposal, which is withdrawn).
- Why the interventions do not catch it: the entity intervention re-reads the do arm with the truck's boxes deleted
  and bans the atoms that change. This rule uses ego / bk atoms, which do not change, so it is never tested.
  A D-proxy that does not read the distractor's own boxes is a gap of the entity mode.
- Next: `scripts/fp_by_cell.py` on the server (FA per (cause, distractor) cell, N 20 vs N 100) confirms the cell.
  Then find the mechanism, and test the rule's *firing* in the re-simulated do arms (do(truck) present vs absent),
  not only the truck's atoms.

## 2026-12-14: hypothesis files in language p7

`audit_confv.json` / `trace_confv.json` rewritten without ranking selectors: lead brakes = `veh.v:{Brake@w & in_lane}`, truck brakes = `veh.v:{Brake@w & out_lane}` (same vehicle); the `veh.centre:` hypotheses dropped (no p7 form); new H3u unbound `veh.any:Brake & veh.any:in_lane` (two vehicles; the binding's control). All p6 V1 results (selectors `veh.lead` / `veh.largest`) must be rerun in p7; data and do-pairs stay. Also `audit_conf.json` (E1): `ped.largest:latm<14` -> `ped.any:latm<14`.

## 2026-12-14: V1 in p7, grid eps 0 / 0.1 / 0.3 (felis, /storage-02; `sumo_confv_{100,90}/sync/20261214-13*_conf_noise_*`), flip, budget 0.25

frozen / noint / gban ran with the old budget table (R alone not a candidate); the numbers below for the rules are "R (rules alone)", GBM columns unaffected. fban (former + ban, GPU) rho 1 done; rho 0.9 running.

| rho | eps | frozen R | noint R | GBM | GBM+ban | former+ban |
|---|---|---|---|---|---|---|
| 1 | 0 | 1.000 / 1.000 / 0.00 | 0.849 / 1.000 / 0.27 | 0.000 / 0.000 / 1.51 | 0.781 / 0.994 / 0.42 | 0.883 / 1.000 / 0.20 |
| 1 | 0.1 | 1.000 / 0.904 / 0.00 | 0.455 / 0.904 / 1.61 | 0.006 / 0.006 / 1.70 | 0.567 / 0.904 / 1.04 | 0.441 / 0.904 / 1.71 |
| 1 | 0.3 | 0.872 / 0.694 / 0.15 | 0.391 / 0.694 / 1.61 | 0.000 / 0.000 / 1.68 | 0.500 / 0.694 / 1.05 | 0.404 / 0.694 / 1.59 |
| 0.9 | 0 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 0.874 / 1.000 / 0.22 | 0.878 / 1.000 / 0.21 | running |
| 0.9 | 0.1 | 0.960 / 0.911 / 0.06 | 0.500 / 0.911 / 1.36 | 0.688 / 0.911 / 0.62 | 0.865 / 0.911 / 0.22 | running |
| 0.9 | 0.3 | 0.924 / 0.694 / 0.09 | 0.421 / 0.694 / 1.42 | 0.487 / 0.720 / 1.15 | 0.676 / 0.720 / 0.55 | running |

- **p7 passes V1 without selectors**: frozen R = `veh.v:{Brake@[0-5) & hw>=2.4 & off<0.025}` (rho 1, eps 0): the braking vehicle is the one with a small lateral offset (in my lane), bound to the same vehicle. Do arms invariant (eps 0: 1.000 / 1.000; eps 0.3: 0.710 / 0.700).
- noint: rho 1 partly fooled at eps 0 (FA 0.27) and fully at 0.1 / 0.3 (`veh.v:{Brake@[0-20) & size_steady}`, the truck: FA 1.61). rho 0.9: correct at eps 0 (10 % decorrelation suffices), fooled at eps 0.1 / 0.3 (FA 1.36 / 1.42): **the noise turns a partial confounder back into a working shortcut**.
- Mechanism (noise table, rho 1): H1 lead brakes onset recall 1.00 -> 0.90 -> 0.66 (val), precision 1.00; truck H3 1.00 at every eps.
- To do: rerun frozen / noint with the current budget table for the final table (cheap; the gban / fban GBM columns stay).
