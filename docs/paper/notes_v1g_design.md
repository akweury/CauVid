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

## Small run 1 (`sumo_confg_t`, 400 videos, R_s = P_s = 0.6; gallus 2026-12-11)

| criterion | result |
|---|---|
| 1 trigger | 1.00 in every cell: pass |
| 2 lead brakes & close -> ego brake | train 0.98, ind / flip 1.00, none in the first 2 s: pass |
| 3 lead brakes & far -> no ego brake | train 0.23, ind 0.14 of the videos braked: **fail** |
| 4 lead does not brake -> no brake | 0: pass |
| 5 truck Brake in [o-2 s, o-0.5 s] (E + D) | **0.00-0.01**; first truck Brake a median 0.3 s before the onset: **fail** |
| 6 gap at the trigger | close cells <= 45 m: 1.00; far cells: 14-30% <= 45 m: **fail** |
| 7 shortcut strength | P_s about 77 / (77 + 58) = 0.57, R_s about 77 / 130 = 0.59 (target 0.6): pass |

Causes:
- Criterion 3 is criterion 6. The ego braked exactly in the far videos whose lead was <= 45 m at the trigger (0.23 /
  0.14 = the "gap <= r3_max_gap" share), so the brakes are R3 at the real gap: the truth works. The event label E,
  drawn at the departure, is wrong in those videos.
- Criterion 5: with a close gap of about 26 m (2.0-2.8 s), car following brakes the ego about 0.3 s after the lead
  slows, before R3's lag. Neither the truck's nor the lead's Brake label is in the usable window (as in V1 small
  run 1).

Fix: close_s 2.5-3.3 s (about 28-38 m, like V1's validated 2.5-4.0); far_s 5.3-6.5 s (about 58-72 m, inside the 80 m
view). The R3 gate stays 45 m. Small run 2 next.

## Small run 2 (`sumo_confg_t2`; close 2.5-3.3 s, far 5.3-6.5 s, gate 45 m)

| criterion | result |
|---|---|
| 1 trigger | 1.00: pass |
| 2 lead brakes & close -> ego brake | 1.00 in every role: pass |
| 3 lead brakes & far -> no ego brake | train 0.02, ind / flip 0.00: pass |
| 4 lead does not brake -> no brake | train (F, T) 0 brakes in 62 videos; (F, F) 1 in 128: pass |
| 5 truck Brake in [o-2 s, o-0.5 s] (E + D) | train 0.43, ind 0.44; first truck Brake a median 0.5 s before (range -1.1 .. -0.2 s): **fail** (target 0.6; V1 0.76, median -0.9 s) |
| 6 gap at the trigger | close about 29 m, all <= 45; far about 58-66 m, <= 45 m in 0.00-0.05: pass |
| 7 D-only: truck brakes without an ego brake | 62 / 62: as designed (P_s < 1) |

Criterion 5: at about 29 m, car following still brakes the ego about 0.5 s after the lead. The lead's own Brake label
has the same timing (same trigger), so the *true* rule is limited too, not only the shortcut. Fix: close 3.0-3.8 s
(about 33-42 m), R3 gate 50 m, far 5.8-7.0 s (about 63-77 m, inside the 80 m view). Small run 3 next.

## Small run 3 (`sumo_confg_t3`; close 3.0-3.8 s, far 5.8-7.0 s, R3 gate 50 m): passes

| criterion | result |
|---|---|
| 1 trigger | 1.00: pass |
| 2 lead brakes & close -> ego brake | 1.00 in every role: pass |
| 3 lead brakes & far -> no ego brake | train 0.06 (3 / 53), ind 1 / 7, flip 0. The gap at the trigger was > 50 m in these videos, so they are car-following brakes after the far lead slowed down (E label false): accepted as label noise of about 5% |
| 4 lead does not brake -> no brake | 0: pass |
| 5 truck Brake in [o-2 s, o-0.5 s] (E + D) | train 0.97, ind 0.78; first truck Brake a median 0.9 s before (range -1.8 .. -0.5 s), as V1: pass |
| 6 gap at the trigger | close 33-35 m (all <= 50), far 63-71 m (<= 50 m in 0.00-0.05): pass |
| 7 D-only: truck brakes without an ego brake | 60 / 60: as designed |

The reference distance literal is now `veh.lead:z<50` (default Z_CUTS; close ~33-42 m, far ~63-77 m), not `hw<4`.
Next: the full grid `sumo_confg_{60,80,100}` (conf_bench), do-pairs, frozen / no-int / baselines, `--pr_trace`.

## Full grid, conf_bench default runs (2026-12-11; `sumo_confg_{100,80,60}/sync/*_conf_bench`)

Default prim_rules (no audit, no interventions, R = form A), 2389 train / 422 val / 325 ind / 384 flip videos per
dataset. Events, budget 0.25 FA/min, thresholds on val (R + timing vs GBM):

| R_s = P_s | test | R + timing P / R / FA | GBM P / R / FA |
|---|---|---|---|
| 1.0 | ind | 0.979 / 1.000 / 0.03 | 0.712 / 0.879 / 0.50 |
| 1.0 | flip | 0.951 / 1.000 / 0.07 | 0.538 / 0.699 / 0.88 |
| 0.8 | ind | 0.993 / 0.993 / 0.01 | 0.897 / 1.000 / 0.16 |
| 0.8 | flip | 0.983 / 1.000 / 0.02 | 0.885 / 0.994 / 0.19 |
| 0.6 | ind | 0.979 / 0.993 / 0.03 | 0.864 / 1.000 / 0.23 |
| 0.6 | flip | 0.977 / 1.000 / 0.03 | 0.876 / 0.994 / 0.21 |

The R rule (one rule each):
- 1.0: `veh.lead:Brake@{[0-5),[5-10)} & veh.largest:out_lane` (val P 0.98). Form B `veh.lead:Brake@[0-5)` alone:
  val 0.80, flipped test event P 0.69 (= the parent "lead brakes" without the distance, ~p_close as designed).
- 0.8: `veh.lead:Brake@{now,[5-10)} & 3 of {veh.largest:out_lane, veh.centre:Brake@[0-5), veh.centre:z<43,
  veh.centre:closing>...}`.
- 0.6: `veh.lead:Brake@[0-20) & 3 of {veh.any:out_lane, veh.centre:Brake@[0-5), veh.centre:z<43,
  veh.lead:closing>0.47}`.

Reading:
1. The GBM is fooled only at R_s = P_s = 1 (truck brake shortcut: flipped P 0.54, FA 0.88); at 0.8 / 0.6 the data
   refute the shortcut enough (P 0.86-0.90, FA 0.16-0.23). Rules: FA 0.01-0.07 everywhere, no shortcut literal
   `veh.largest:Brake` in R. The beam was **not** filled by truck combinations; `veh.lead:Brake` survives.
2. **But at 1.0 the distance literal is taken by the truck**: `veh.largest:out_lane` (the largest box is outside the
   ego's lane) replaces `veh.lead:z<50`. The truck departs with the lead car (+-0.5 s) and drives next to it, so its
   geometry carries the lead's distance (hypothesis: a far truck is not "out of lane" in the image / not the largest
   box; to verify with the trace H4 / H4b per (lead brakes, close) cell). A partial binding shortcut: one literal of
   the true rule bound to the distractor entity. At 0.8 / 0.6 the true literal `veh.centre:z<43` appears, still
   mixed with truck atoms in the m-of-n.
3. The flipped test cannot expose it: flip swaps only *whether the truck brakes*; the truck is in every test video,
   next to the lead. An entity intervention (truck removed) breaks it: the lead becomes the largest box, out_lane
   false -> the rule misses every brake. Evaluating R on the do-pair `__ped0` arms (truck gone) is a direct test.
4. Fits the find-or-prove stance: on train, `lead brakes & truck out of lane` and `lead brakes & lead close` are
   (nearly) tied; the audit must report the tie and request do(veh); the entity ban (stem scope) then removes
   `veh.largest:*` and must leave `veh.lead:z<50` / `veh.centre:z<43`.

Added: `audit_confg.json` shortcut "S lead brakes & truck out of lane"; `trace_confg.json` P10, H4, H4b.
Next: do-pairs `sumo_confg_{100,80,60}_do`, frozen / noint / GBM-ban / former runs with the trace, R on the truck-gone
arms.

### Evaluation on the do-pair arms (2026-12-11, prim_rules `--pr_do_eval`)

New: after the test evaluation, R (rules alone) and the GBM / former (at their val thresholds of the fixed budgets)
are evaluated on both arms of up to `--pr_do_eval_max` (200) pairs: ped1 = the truck present, ped0 = gone (the cause
unchanged). On by default with `--pr_int`; `--pr_do_eval_from <do dataset>` evaluates a run that did not learn from
the pairs (the no-int run). Report: `#### R and GBM on the do-pair arms` (P / R / FA per arm, R per source cause);
`conf_noise.sh` copies it into the summary. Expectation at R_s 1: the no-int R (`... & veh.largest:out_lane`) loses
its recall in ped0; the GBM (truck brake) loses recall too, the frozen method should keep it. The k = 2 pairs used for
learning are among the evaluated ones (negligible: 2 of ~200).

## R_s = P_s = 1, frozen / noint / GBM+ban / former+ban on /storage-02 (2026-12-12; `sumo_confg_100/sync/20261212-12*_conf_noise_*`)

Re-run on /storage-02 (01 hung). The flipped test is **missing** in all four (int_chain started the runs before the
_flip atoms existed; fixed: it now waits for both). Independent test (ind) at budget 0.25, and the new do-arm
evaluation (200 pairs; ped1 truck present, ped0 truck gone, the cause unchanged), event P / R / FA/min:

| eps | system | ind test | do ped1 | do ped0 |
|---|---|---|---|---|
| 0 | no-int R | 0.972 / 1.000 / 0.04 | 1.000 / 0.990 / 0.00 | **0.000 / 0.000 / 0.00** |
| 0 | frozen R (+ timing on ind) | 0.943 / 0.816 / 0.07 | 0.887 / 0.850 / 0.17 | 0.905 / 0.850 / 0.14 |
| 0 | GBM | 0.712 / 0.879 / 0.50 | 0.675 / 1.000 / 0.76 | 1.000 / 1.000 / 0.00 |
| 0 | GBM + ban | 0.960 / 1.000 / 0.06 | 0.972 / 1.000 / 0.05 | 0.972 / 1.000 / 0.05 |
| 0 | former + ban | 0.993 / 0.986 / 0.01 | 0.990 / 1.000 / 0.02 | 0.990 / 1.000 / 0.02 |
| 0.1 | no-int R | 0.697 / 0.965 / 0.56 | 0.664 / 0.990 / 0.78 | **0.000 / 0.000 / 0.00** |
| 0.1 | frozen R | 0.875 / 0.745 / 0.14 | 0.923 / 0.720 / 0.09 | 0.935 / 0.720 / 0.08 |
| 0.1 | GBM | 0.680 / 0.915 / 0.63 | 0.671 / 1.000 / 0.81 | 1.000 / 0.920 / 0.00 |
| 0.1 | GBM + ban | 0.824 / 0.929 / 0.29 | 0.817 / 0.960 / 0.36 | 0.943 / 0.920 / 0.09 |
| 0.1 | former + ban | 0.903 / 0.929 / 0.13 | 0.873 / 0.960 / 0.22 | 0.989 / 0.920 / 0.02 |

1. **The binding shortcut is real and the do-arm test exposes it**: the no-int R (`veh.any:out_lane & veh.centre:
   closing & veh.lead:Brake`; eps 0.1: `veh.any:out_lane & veh.any:closing & veh.any:Brake`) detects 0 of 100 brakes
   when the truck is gone, although nothing about the cause changed; the ind test (truck always next to the lead)
   shows recall 1.00. The plain GBM is the mirror image: false alarms from the truck's brake (ped1 FA 0.76), perfect
   without the truck.
2. The audit sees the tie (1 group, best = the out_lane rule, "1b nested: intervene do(veh)"), the entity
   intervention runs (2 pairs, 0 changed brakes -> no cause) and bans 2125 atoms (stem scope); the frozen R is
   invariant (ped1 = ped0 recall 0.85 / 0.72).
3. **But the frozen R lost recall (0.82 vs 1.00 at eps 0) and GBM / former + ban beat it at eps 0.** Why: the ban also
   removes `veh.any:z<43` and `veh.centre:*` (they change when the truck's boxes are deleted), and the lead-bound true
   rule `veh.lead:Brake & veh.lead:z<43` was never in the kept pool (its `veh.any` near-copy was kept instead). The
   ban only drops kept rules, it does not search again, so R falls back to the proxy `veh.lead:Brake &
   bk:dist_junction<100` (val P 0.92). The GBM + ban keeps all non-banned columns, `veh.lead:z<...` among them.
   A search failure after the ban (find-or-prove: a bug, not a limit).
4. Fix proposal: **re-search after the ban** - once the entity verdict bans atoms, run the candidate search again
   with them excluded from the start (generic: the interventions shape the vocabulary, then the pool is rebuilt).
5. The trace / audit could not test the true rule: `veh.lead:z<50` is no atom (default Z cuts ... 35, 43, ...);
   configs now use `z<43`.

## Re-search after the entity ban (2026-12-12, implemented; server rerun pending)

Problem (g100 above): the entity ban only dropped kept rules that use a banned atom. The pool had been built around `veh.any:z<43`, so the lead-bound true rule `veh.lead:Brake & veh.lead:z<43` was pruned as its near copy and never came back. R fell back to `bk:dist_junction<100`.

Fix (`prim_rules --pr_int_research True`, the default):
- after the ban, search again with the banned atoms forbidden (singles and children; the search cache key includes the forbidden set);
- rebuild the pool with the same chain: keep test, invariance, val events, near-copy pruning, trace (refactored into `_pool`);
- check the paired contrast again on the new kept rules, using the same do pairs (no new intervention);
- md: "Re-search without the N banned atoms", plus a table of each traced rule kept in the first search vs the re-search;
- `int_rep.research` in the JSON.

The audit stays the first-pass diagnosis. `--pr_int_research False` restores the old behaviour.

Expected: the lead-bound true rule enters the pool; frozen R recall about 1.0 and invariant on both do arms.

Next: on-demand specialisation of the flagged literals (any -> descriptors, at most 2), measuring the growth of the search space.

### Rerun with the re-search (2026-12-12, /storage-02; `sumo_confg_100/sync/20261212-13*_conf_noise_*`), budget 0.25, P / R / FA

| eps | test | frozen R | noint R | GBM | GBM+ban | former+ban |
|---|---|---|---|---|---|---|
| 0 | ind | 0.993 / 0.993 / 0.01 | 0.972 / 1.000 / 0.04 | 0.712 / 0.879 / 0.50 | 0.960 / 1.000 / 0.06 | 0.993 / 0.986 / 0.01 |
| 0 | flip | 0.972 / 0.988 / 0.04 | 0.951 / 1.000 / 0.07 | 0.538 / 0.699 / 0.88 | 0.941 / 0.994 / 0.09 | 0.988 / 0.988 / 0.02 |
| 0.1 | ind | 0.992 / 0.901 / 0.01 | 0.697 / 0.965 / 0.56 | 0.680 / 0.915 / 0.63 | 0.824 / 0.929 / 0.29 | 0.903 / 0.929 / 0.13 |
| 0.1 | flip | 0.975 / 0.913 / 0.03 | 0.559 / 0.925 / 1.01 | 0.572 / 0.867 / 1.01 | 0.766 / 0.919 / 0.42 | 0.860 / 0.925 / 0.21 |

- The re-search works. It ran without the 2125 banned atoms: 3003 candidates, 168 kept (12 before), 59 s.
  - `veh.lead:Brake & veh.lead:z<43` is the first kept rule.
  - The selected R is `veh.centre:hw<5.9 & veh.centre:closing>0.21 & veh.lead:Brake@[0-5)`, a lead-bound equivalent (val P 0.95).
- Do arms: frozen R is invariant (ped1 = ped0 = 0.96 / 0.99 / 0.06). noint still has ped0 recall 0.
- At eps 0.1, frozen beats every baseline at the same budget; former+ban is the closest.

## Language p7: no ranking selectors, same-agent binding (2026-12-13, the user; implemented, server run pending)

The user: no designed concepts like "the largest / the nearest / the centre one". `veh.largest:Brake` silently meant "the truck"; after its boxes were deleted it meant the lead, so no atom-level ban could be stable.

- **Language.** Every group (veh / ped / cyc / tl) has only `any` (some agent has the state). `select_index` stays for the diagnostics only.
- **Bound atoms** (`--pr_bind True`, default):
  1. A first search over the any atoms.
  2. Per candidate (best train bound first), its literals of one group (>= 2) are bound to one agent: `veh.v:{Brake@[0-20) & z<43}`.
  3. The `--pr_bind_ext` (20) best are each extended by one more state of the same agent: any current state of the group, e.g. `in_lane` / `out_lane` / `left_of_me` / `IncomLane`. At most `--pr_bind_size` (3) literals, at most `--pr_bind_max` (300) sets.
  4. A pass over the videos computes them; the second search runs with them.
- **Workers** read the bound atoms from `PR_BIND`, so every later pass (val events, interventions, do arms, timing) computes them too.
- **Search-space growth** is reported in the md header and in `bind` in the JSON: atoms before / after, candidates and seconds of pass 1 / pass 2.
- **Hypotheses are diagnosis only.** Bound atoms named only in `--pr_hyp / --pr_trace / --pr_audit_ref` are computed, but forbidden in the search and never GBM / residual / timing features. A traced bound rule therefore counts as a candidate only if the search requested the same atom itself.
- **Hypothesis files rewritten** (`audit/trace_confg`, `audit/trace_conftl`):
  - V1g:
    - true `veh.v:{Brake@[0-20) & in_lane & z<43}`;
    - truck `veh.v:{Brake@[0-20) & out_lane}`;
    - the unbound two-vehicle shortcut `veh.any:Brake & veh.any:z<43`.
  - V2:
    - `tl.any:Red` (only the ego's signal head is in view);
    - oncoming `veh.v:{Brake@[0-20) & IncomLane}`.
- **Not representable yet:** left / right arm of a junction (topology). It is for predicate invention, not a hand atom.
- **Toy check:** a braking off-centre truck and a centred lead that does not brake. The bound `Brake & off<0.05` is false; the any version would be true.

### p7 first run (2026-12-13 18:1x, /storage-02; `*/sync/20261213-18*_conf_noise_*`), budget 0.25

- **Language size.** Without selectors there are 4826 atoms (13243 before). Binding adds 2928 bound atoms, giving 7754:
  - 27 bound pairs; the rest are pairs extended by one descriptor;
  - 1788 hold on some train row;
  - pass 1: 1909 candidates in 7 s; pass 2: 5238 candidates in 31 s, 4533 of them with a bound atom.
- **g100 (V1g).**
  - frozen = noint: R = `veh.v:{Brake & closing>0.21 & z<43}` (val P 1.00).
    - ind 0.720 / 0.986 / 0.51, flip 0.613 / 0.988 / 0.87.
    - Do arms: ped1 FA 0.81 vs ped0 0.00, i.e. it fires on the truck when the truck brakes close by.
  - The true rule `veh.v:{Brake@[0-20) & in_lane & z<43}` (hypothesis H1) is now expressible and on test is 0.99 / 0.99 / 0.02. But the search never kept an in_lane version: with rho 1, in train / val it covers the same onsets as the no-lane version, so near-copy pruning keeps one of them.
  - The intervention ran: do(veh) requested, 110 of 205 kept rules dropped, 1583 atoms banned (all `{... & out_lane}` atoms: share 1.0).
    - `{Brake & z<43}` / `{Brake & closing & z<43}` describe mostly the lead and only sometimes the truck, so their share is < 0.5 and they are not banned.
    - The k = 2 pair contrast does not catch them either.
  - Conclusion: an atom-level ban cannot handle an atom that sometimes means the distractor. This needs the rule-level deletion check, run before the near-copy pruning.
- **tl100 (V2).**
  - noint eps 0 now finds the light by itself (`tl.v:{Red & tau<6 & tau<6@[0-20)}`, 1.0 everywhere).
  - noint eps 0.1 is fooled (`veh.v:{Brake & h<0.08 & z>=47}`, flip 0.00).
  - frozen eps 0.1: 0.913 / 0.926 / 0.14, invariant on the do arms. GBM+ban is still better: 1.000 / 0.912 / 0.00.
- **Bug.** tl100 frozen eps 0 ind and gban eps 0.1 flip crashed with a JSONDecodeError again. Cause: the audit's cause-deletion files `cs_drop_*` (360 val videos) and the own split.json were written non-atomically into folders shared by the parallel runs. Fixed with `_atomic_write`.

### Rule-level deletion check (2026-12-13, implemented; server run pending)

`--pr_int_rule_check True` (default), `--pr_int_rule_frac 0.2`.
- **Data.** The describe videos (all 200 ped1 arms of the do pairs, with and without the distractor's boxes) also store every atom's frames, bit-packed (about 40 MB per side).
- **When it runs.** In the re-search after the intervention, only when the intervention says "no cause" (entity mode). Each candidate that passes the keep test gets the share of its frames (with or without the distractor) that change. Rules with share >= 0.2 are rejected **before** the near-copy pruning, so a near copy that does not use the distractor survives, e.g. `veh.v:{Brake & in_lane & z<43}` vs `veh.v:{Brake & z<43}`.
- **Report** (md and `int_rep.research.rule_check`): checked / rejected, a histogram of the shares, the share of each hypothesis (H1 vs H1n: is the threshold between them?), the rejected rules, and the passing rules with the highest share.
- **Toy check:** an unchanged rule has share 0; a rule half of whose frames come from the distractor has share 0.5.
- **Possible small share of the true rule:** the horizon is fitted from all car boxes, so deleting the truck can shift the lead's estimated depth slightly. Hence a threshold of 0.2, not 0.

### Rule check, first run (2026-12-13 22:2x; `*/sync/20261213-22*_conf_noise_*`), budget 0.25

- **Shares on 200 describe videos (eps 0):**
  - H1 true `{Brake & in_lane & z<43}` 0.01; H1q lead close 0.04; H1p lead brakes 0.18;
  - H1n no lane `{Brake & z<43}` 0.45; H5 unbound 0.45; truck rules 1.00.
  - The criterion separates true from shortcut. 2194 of 3307 passing candidates were rejected at 0.2.
- **g100 frozen improved but is not solved.** R = `veh.v:{Brake & h<0.16 & z<43}`.
  - eps 0: flip 0.784 / 0.988 / 0.38 (was 0.613); ind (gban run) 0.818 / 0.986 / 0.30.
  - Do arms: ped1 FA 0.23 vs ped0 0.00.
  - eps 0.1: ind 0.882 / 0.957 / 0.17, flip 0.849 / 0.913 / 0.23. GBM 0.705 / 0.965 / 0.56; GBM+ban 0.690.
  - Why it is not solved:
    - R's share is below 0.2 (most of its frames are the lead), but in C=False videos all its alarms are the truck's.
    - Near-copy pruning ranked by the val bound only, so it kept `{Brake & h<0.16 & z<43}` over the in-lane version (tied on the observational data).
- **tl100: unchanged.** frozen eps 0.1 is 0.913 / 0.926 / 0.14 (flip 0.876 / 0.898 / 0.19); GBM+ban is 1.000 / 0.912 / 0.00.
  - At the same FA budget R has the higher recall (0.926 vs 0.912). The GBM's precision is higher only because it uses less of the budget.
- **Crash:** FileNotFoundError on os.replace. Every container's process is pid 1, so two runs used the same tmp name. Now a uuid.
- **Changes (2026-12-13):**
  - `--pr_int_rule_frac` default 0.05 (H1 0.01, H1q 0.04 pass);
  - in the re-search, near copies are ranked by (bound - share), so the one least dependent on the distractor wins;
  - the md lists every kept rule with its share.

### Rule check at 0.05 + share ranking (2026-12-13 23:0x; `*/sync/20261213-230*_conf_noise_*`), budget 0.25

| g100 | test | frozen R | noint (18:19 run) | GBM | GBM+ban |
|---|---|---|---|---|---|
| eps 0 | ind | 0.891 / 0.986 / 0.16 | 0.720 / 0.986 / 0.51 | 0.682 / 1.000 / 0.66 | 0.698 / 1.000 / 0.59 |
| eps 0 | flip | **0.940 / 0.988 / 0.09** | 0.613 / 0.988 / 0.87 | 0.590 / 0.994 / 1.01 | 0.575 / 0.994 / 1.05 |
| eps 0.1 | ind | 0.927 / 0.901 / 0.10 | 0.693 / 0.943 / 0.56 | 0.705 / 0.965 / 0.56 | 0.690 / 0.965 / 0.58 |
| eps 0.1 | flip | **0.952 / 0.913 / 0.06** | 0.564 / 0.913 / 0.98 | 0.584 / 0.913 / 0.92 | 0.583 / 0.913 / 0.91 |

- **R** = `veh.v:{Brake & off<0.025 & z<43}`: one vehicle near the image centre line, braking, < 43 m (`off` = horizontal offset of the box centre; a lane-like descriptor the search chose itself, share 0.00).
- **Do arms:** ped1 = ped0 = 1.000 / 1.000 / 0.00 (eps 0), 1.000 / 0.920 / 0.00 (eps 0.1). Invariant; the truck no longer matters.
- **Rule check:** 2795 of 3307 rejected at 0.05. Every kept rule has share 0.00. Hypotheses: H1 0.01, H1n 0.45.
- **Open: ind FA 0.16 at eps 0**, vs 0.02 for the hand H1 (`in_lane`). The do arms have FA 0, so it is not the truck of the do pairs. To check: which ind videos (D only? curved roads where `off<0.025` catches another car?), and R alone vs R + timing.
- **Search-space growth:** 4826 -> 7754 atoms; pass 1 7 s, pass 2 31 s (see p7 first run).
- **tl100: unchanged.** The light rule has no vehicle literal, so the rule check changes nothing. frozen eps 0.1: 0.913 / 0.926 / 0.14 vs GBM+ban 1.000 / 0.912 / 0.00.
- g100 fban (former+ban) was not in the sync (still running or not synced).

### 2026-12-14: budget-table threshold tie-break (g100 ind FA/min 0.16)

g100 frozen, ind test, budget 0.25: R alone 0.993 / 0.986 / 0.01, R + timing at its default threshold 1.000 / 0.972 / 0.00, but R + timing in the budget table 0.891 / 0.986 / 0.16 (the same at every budget). Cause: `timed_budgets.pick` ranks (val detections, -val FA/min); val FA/min was 0 for many thresholds, the ascending scan kept the first = loosest one, which adds false alarms on test. Fix: on a full tie the strictest threshold (also for the GBM's val / test thresholds). Not a shortcut problem; the rule itself has FA/min 0.01.

### 2026-12-14: cause vs shortcut per eps (scripts/noise_table.py, appended to every conf_noise summary)

Question: does a noisier cause make the shortcut look better in the data? From the existing runs (eps 0 / 0.1; eps 0.3 added to int_chain's default):
- g100 (frozen 12-13 23:07): the noise lowers the true cause's onset recall, not its precision. H1 train / val P stays 1.00, but recall 0.98 / 0.99 -> 0.89 / 0.90. H3 truck brakes stays at 1.00, recall 0.97 / 0.96. So at eps 0.1 the shortcut covers more train onsets than the true rule at equal precision.
- tl100 (noint 12-13 18:14): red already has a low rule precision at eps 0 (0.51; red is on long after the brake), oncoming brakes 0.97; eps 0.1 lowers red's recall 1.00 -> 0.89. noint switches from `tl.v:{Red & tau<6 & ...}` (eps 0) to `veh.v:{Brake & h<0.08 & z>=47}` (eps 0.1; do arm ped0 recall 0.00, flip 0.00 / 0.00 / 1.65).
- Two points only, one seed; the monotone claim needs eps 0.3.

### 2026-12-14: g100 former+ban never finished on the CPU

12 g100 prim_rules containers from 12-13 (18:xx, 22:xx, 23:xx; the fban runs whose results were "missing from the sync") were still running on gallus after 14-19 h, mostly at 100 % CPU (one thread), plus the 3 fban jobs of 12-14. The former baseline (baselines/prim_former.py) trained on the CPU only. Now it uses the GPU when the container has one: `FBAN_GPU=0` in int_chain -> `GPU=0` in conf_noise -> `run_roadpp_docker.sh --gpu 0`. frozen / noint / gban of the 12-14 grid finished (12:03-12:06).

### g100 p7 grid with the new budget table (2026-12-14 13:45; `sumo_confg_100/sync/20261214-13451*_conf_noise_{frozen,noint}`), flip, budget 0.25

| eps | frozen (R alone chosen) | noint | GBM | ind frozen |
|---|---|---|---|---|
| 0 | 1.000 / 0.988 / 0.00 | 0.613 / 0.988 / 0.87 | 0.590 / 0.994 / 1.01 | 0.993 / 0.986 / 0.01 |
| 0.1 | 0.988 / 0.913 / 0.02 | 0.594 / 0.913 / 0.87 | 0.584 / 0.913 / 0.92 | 0.992 / 0.901 / 0.01 |
| 0.3 | 1.000 / 0.699 / 0.00 | 0.504 / 0.711 / 0.97 | 0.529 / 0.763 / 1.03 | 0.990 / 0.709 / 0.01 |

- frozen R = `veh.v:{Brake & off<0.025 & z<43}` at every eps; do arms invariant. The ind FA 0.16 is gone (R alone wins on val).
- noint is fooled at every eps: eps 0 / 0.1 `veh.v:{Brake & closing>0.21 & z<43}` (no lane: the truck also matches), eps 0.3 `veh.any:out_lane & veh.v:{Brake@[0-5) & h<0.32 & z<57}` (do arm ped0 recall 0).
- Noise table: H1's onset recall 0.98 -> 0.89 -> 0.70, precision 1.00; truck H3 0.97 at every eps. Same monotone mechanism as tl100.
