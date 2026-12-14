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

## Decisions (user, 2026-12-11)

- One oncoming car (not 1-2).
- No amber: the ego's and the oncoming link switch straight between green and red.
- Noise on the cause: yes, `--pr_tl_noise eps` (a missed red for the whole video: the TL box's Red label and
  `bk:must_yield` both read green).
- do-pairs on **both** sides: do(remove the oncoming car) and do(light green for the ego). The method picks the
  target from the tied set (notes_experiments_plan sec. 13d).
- P_s / R_s dial (as V1g): **yes** (`--confound_ps`; default P_s = R_s). R_s = P(D | C): with R_s < 1 the ego has red
  while the oncoming side has green (a lagging split phase); P_s = P(C | D): with P_s < 1 the oncoming side has red while
  the ego has green. (1, 1) = the perfect shortcut (only interventions separate it); (0.8, 0.8) / (0.6, 0.6) = the
  partial-shortcut regime of notes_experiments_plan sec. 13. Plan: (1, 1) and 0.9 first, then 0.8 / 0.6.

## Implementation (2026-12-11)

- `traffic.py`: `CONF_KINDS` / `DET_KINDS` + `tlveh`, `SCRIPT_KINDS`; `set_scene`: traffic_light only, 2 lanes, arms
  12-16 s (>= 130 m); `DEFAULTS["tlv"]` (d0 45-65 m, lead_m 8-22 m, min_dd 25 m, p_cause 0.5, speed factor 0.9);
  `tlv_items` (the oncoming car `vehd`, a Car, deterministic driver, from the ego's exit arm, departure planned from
  the edge lengths so that it is dd = max(d0 - lead_m, 25) m before its stop line at the switch: SUMO's drivers brake
  late, at ~v^2 / 2b, so the one closer to its stop line brakes first, ~0.7-2 s before the ego). C, d0, lead_m, D
  drawn in this order from the seed; the engine reads C, D, d0 from the ego's `<param>`s (tlv_c, tlv_d, tlv_d0).
  The P(D | C), P(D | not C) of the dial: `confound_probs_g` with P(E) = p_cause.
- do-pairs: `confound_do` (distractor: arm 1 the car present and its light red, arm 0 the car gone) and
  `confound_do_cause` (cause: arm 1 the ego red, arm 0 green; forced after D was drawn from the source's C, so D is
  the same in both arms). `run.py --do_from ... --do_target distractor|cause`; the arms keep the names `__ped1` /
  `__ped0`, so `prim_rules --pr_int` reads both (cause side: `--pr_int_agent __tl__`; the signal head's tube id).
- `rules.py`: `TLV`, `RuleEngine._tlveh`: all links "G" from the first step (before the oncoming car arrives); when
  the ego is d0 before its stop line, its approach's links -> "r" if C, the oncoming approach's -> "r" if D; held
  (no release). R2 off. Record in `meta.confound.v1`: t, ego / oncoming m to the stop line, C, D.
- `run.py`: clip mode `depart` only for tlveh (the red is held: a junction clip would wait 150 s); the switch then
  falls ~3-13 s into the clip, the ego's brake ~1-3 s later.
- `prim_rules.py --pr_tl_noise eps`: per source video with prob. eps the red is missed for the whole video (the
  signal head's Red / Amber -> Green in the boxes; bk red -> green, so `bk:must_yield` off, `bk:has_priority` on).
- `scripts/conf_check.py`: a V2 table per (role, C, D): triggered, ego brake, TL Red in [o-2 s, o], oncoming Brake
  in [o-2 s, o-0.5 s], distances at the switch, and the oncoming Brake onset - ego onset offsets.
- Configs: `sumo_conftl_{100,90,80,60}[_flip].json`, `configs/hyp/audit_conftl.json`, `trace_conftl.json` (only
  one vehicle in view: veh.any / centre / largest are all the oncoming car).
- Local route-file check (no SUMO): train (1, 1) -> P(D | C) 1.000, P(C | D) 1.000; (0.6, 0.6) -> R_s 0.605, P_s
  0.587; ind ~0.5; flip as specified. do(distractor) arms differ only in the oncoming car's line; do(cause) arms only
  in tlv_c.

Risk to check in the small run: the camera's MAX_RANGE is 80 m. At the oncoming car's brake onset the two cars are
~65-85 m apart (ego ~30-40 m + junction ~15-20 m + oncoming ~21 m), so its Brake may start out of view; the window
[o-2 s, o-0.5 s] should still see it (~55-75 m). If criterion 4 fails: smaller lead_m or a lower decel of the
oncoming car (it then brakes earlier, but farther away).

## Small run (`sumo_conftl_t`, gallus, rho 1, 320 videos): passes all six criteria

| criterion | result |
|---|---|
| 1 script triggers | 1.00 in every cell |
| 2 D without C: no ego brake | 0 of 17 videos (ind 8, flip 9) |
| 3 C: ego brake, not in the first 2 s, TL Red before | 1.00 / 0 early / Red in [o-2 s, o] 1.00 (163 brakes) |
| 4 C + D: oncoming Brake in [o-2 s, o-0.5 s] | 1.00 (train 131, ind 10); oncoming onset - ego onset median -1.4 s (10-90%: -2.1 .. -0.9) |
| 5 neither: no brake | 0 of 140 videos |
| 6 train (rho 1): cue onsets without an ego brake in 3 s | 0 / 131 (the D-only test cells: 9 / 9 flip, 8 / 8 ind - the counterexamples, as designed) |

- At the switch: ego 54-56 m, oncoming 39-43 m before their stop lines (the oncoming car closer in 1.00).
- The oncoming car is in view before the brakes of every C video, also without D (C-only: MovTow 0.68-0.73, the
  rest no box): its presence is no shortcut; only its Brake is. The 80 m range risk did not materialise (no box
  0.10-0.15 of the window frames in C + D).
- Next: full grid rho 1 / 0.9 (diagonal P_s = R_s), then do-pairs on both sides, then 0.8 / 0.6.

## conf_bench default runs, rho 1 / 0.9 (2026-12-12, /storage-02; `sumo_conftl_{100,90}/sync/20261212-12*_conf_bench`)

| rho | test | R + timing P / R / FA (budget 0.25) | GBM (val thr.) | R |
|---|---|---|---|---|
| 1 | ind | 0.487 / 0.566 / 0.91 | 1.000 / 1.000 / 0.00 | `veh.largest:Brake & veh.largest:hw<5.2` |
| 1 | flip | 0.000 / 0.000 / 1.65 | 1.000 / 1.000 / 0.00 | same |
| 0.9 | ind | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | `tl.largest:Red & bk:a_req_stop>=2.2` (true) |
| 0.9 | flip | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | same |

- At rho 0.9, 10 % decorrelation is enough: the rules find the true rule, and both methods are perfect.
- At rho 1, the outcome is the opposite of V1g: **the rules are fooled and the GBM is not**.
  - In the precise mode, R takes the oncoming car's brake (val P 1.00; it brakes about 1.4 s before the ego onset).
  - The light rule in the pool is `tl.largest:Red@[20-40)` with val P 0.80. `tl.largest:Red & bk:a_req_stop>=2.2` is not kept; it is probably pruned as a near copy of `bk:a_req_stop>=2.2 & veh.largest:Brake` (no trace in conf_bench, unconfirmed).
  - The GBM (rows) picks Red, which covers the whole detection window; the car brake covers only its last ~1.4 s.
- So V2 at rho 1 tests the rule method, not the GBM. Next: the int chain on conftl_100, i.e. do(vehd) + ban + the 12-12 re-search, with audit / trace. The question is whether the light rule comes back.

### tl100 int chain with the re-search (2026-12-12; `sumo_conftl_100/sync/20261212-13*_conf_noise_*`), budget 0.25

| eps | test | frozen R + T | noint | GBM | GBM+ban | former+ban |
|---|---|---|---|---|---|---|
| 0 | ind | 1.000 / 1.000 / 0.00 | 0.487 / 0.566 / 0.91 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 0.895 / 1.000 / 0.18 |
| 0 | flip | 1.000 / 1.000 / 0.00 | 0.000 / 0.000 / 1.65 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 0.872 / 1.000 / 0.22 |
| 0.1 | ind | 0.789 / 0.934 / 0.38 | 0.487 / 0.566 / 0.91 | 0.611 / 0.934 / 0.91 | 0.723 / 0.919 / 0.54 | 0.638 / 0.934 / 0.81 |
| 0.1 | flip | 0.705 / 0.898 / 0.57 | 0.000 / 0.000 / 1.65 | 0.453 / 0.892 / 1.65 | 0.628 / 0.904 / 0.81 | 0.507 / 0.911 / 1.36 |

- At eps 0, the re-search recovers the light: R = `tl.largest:tau<6@[5-10) & bk:must_yield & bk:a_req_stop>=2.2`, perfect and invariant on the do arms.
- At eps 0.1 (red missed in 10 % of videos), the first rule alone still has recall 0.91, P 1.00, FA 0.00. hp_select adds two noise-patch rules:
  - `veh.lead:Brake@[0-5) & tl.largest:Green & bk:a_req_stop>=1.3` (7 val onsets);
  - `tl.largest:tau<6@[5-10) & bk:t_junction<1.3 & !veh.any:Jun` (val P 0.90).
  - They describe the oncoming car through selectors and states the ban missed.
- The ban came from only k = 2 pairs. Its 65 stems are veh.any:* and veh.largest:*; veh.lead:* and veh.any:Jun are not covered, because in those 2 pairs the car was never "lead" and never in the junction.
  - Result: R is no longer invariant on the do arms. FA on the C=False sources: ped1 1.35 vs ped0 0.45.
- Proposed fix: decide which atoms describe the entity from many box-deletion videos (perception only, no re-simulation), and keep k = 2 pairs for the causal contrast.
- 2026-12-12, implemented: `--pr_int_desc_n` (default 0 = all pairs of the int split; -1 = only the k pairs, the old behaviour). The "which atoms describe the distractor" test now runs on the ped1 arms of all do pairs with its boxes deleted (perception only, compared in chunks of 16). The causal contrast still uses k = 2 pairs. md / JSON: `drop_videos`, `desc_pairs`. Rerun of frozen / gban / fban for tl100 and g100 pending.

### Describe test over all 200 deletion videos (2026-12-13; `*/sync/20261212-23*_conf_noise_*`), budget 0.25

| env | eps | frozen (k-pair describe) | frozen (200 videos) | GBM+ban (200) | former+ban (200) |
|---|---|---|---|---|---|
| tl100 ind | 0.1 | 0.789 / 0.934 / 0.38 | **0.913 / 0.926 / 0.14** | 1.000 / 0.912 / 0.00 | 0.674 / 0.956 / 0.71 |
| g100 ind | 0 | 0.993 / 0.993 / 0.01 | **0.915 / 0.979 / 0.12** | 0.683 / 0.993 / 0.63 | 0.644 / 1.000 / 0.75 |
| g100 ind | 0.1 | 0.992 / 0.901 / 0.01 | 0.878 / 0.858 / 0.16 | 0.636 / 0.929 / 0.72 | 0.692 / 0.901 / 0.54 |

**tl100:** the veh.lead patch rule is gone, and frozen is invariant on the do arms (ped1 = ped0 = 0.85 / 0.86 / 0.24). GBM+ban is now better (P 1.0).

**g100 regressed.** Over 200 videos, deleting the truck changes every selector at least once. The ban covered 138 stems / 4294 atoms (any / largest / centre / lead), including `veh.lead:Brake` and `veh.lead:z<`, so the true rule became impossible. "Changed in >= 1 video" depends on the number of videos: 2 videos under-ban, 200 over-ban.

**Fix (implemented 2026-12-13): `--pr_int_desc_frac` (default 0.5).**
- An atom describes the distractor when at least this share of its holding frames (with or without the distractor) change on deletion. The share is independent of the number of videos.
- md: a per-selector table (atoms changed / described / median and max share) and stems ranked by share.
- Rerun of g100 + tl100 frozen / gban / fban pending.

### Share criterion --pr_int_desc_frac 0.5 (2026-12-13; `*/sync/20261213-11*_conf_noise_*`)

- g100 frozen eps 0 (ind) crashed with a JSONDecodeError. Cause: the parallel runs (frozen / gban / fban) write the same `int_drop_*` files, and with 200 files one run read a half-written one. Fixed: atomic writes (tmp + os.replace).
- g100 frozen, budget 0.25:
  - eps 0 flip 0.535 / 0.803 / 0.97, **fooled**: R = `veh.largest:Brake & bk:dist_junction<100`. `veh.largest:Brake` has share 0.45 < 0.5, so it is not banned.
  - eps 0.1 ind 0.984 / 0.894 / 0.02, flip 0.935 / 0.919 / 0.09, good: here the share is 0.52, so it is banned.
  - The decision sits on the threshold edge, so it is fragile.
- Why the share fails for selectors:
  - After the truck is deleted, `largest` re-resolves to the lead car, which also brakes. The atom then stays true and does not count as changed, so `largest:Brake` gets a low share although it means the truck.
  - Conversely, `veh.lead:z<` has share 0.97 (the max over its cuts; a small cut changes) and its whole stem is banned.
  - The atom-level ban is the wrong unit for selector atoms.
- tl100 is unchanged, and the share of 1.0 everywhere is correct: the scene has only the one oncoming car. frozen eps 0.1: 0.913 / 0.926 / 0.14 (flip 0.876); GBM+ban 1.000 / 0.912 / 0.00.
- Proposal: a rule-level deletion check instead of an atom ban. Each candidate that passes the keep test is evaluated on the 200 ped1 arms with and without the distractor's boxes. A rule whose alarms change is rejected before the near-copy pruning, so an invariant near copy (the lead-bound true rule) survives.

### tl100 full grid eps 0 / 0.1 / 0.3, p7 (2026-12-14, /storage-02; `sumo_conftl_100/sync/20261214-1[12]*_conf_noise_*`), budget 0.25, P / R / FA

| eps | test | frozen R alone | frozen R + T (budget table) | noint | GBM | GBM+ban | former+ban |
|---|---|---|---|---|---|---|---|
| 0 | ind | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 |
| 0 | flip | - | 1.000 / 1.000 / 0.00 | 1.000 / 0.981 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 |
| 0.1 | ind | 0.913 / 0.926 / 0.14 | 0.913 / 0.926 / 0.14 | 0.475 / 0.566 / 0.96 | 0.435 / 0.566 / 1.13 | 1.000 / 0.912 / 0.00 | 0.925 / 0.912 / 0.11 |
| 0.1 | flip | 0.876 / 0.898 / 0.19 | 0.876 / 0.898 / 0.19 | 0.000 / 0.000 / 1.72 | 0.033 / 0.045 / 1.97 | 1.000 / 0.860 / 0.00 | 0.870 / 0.892 / 0.20 |
| 0.3 | ind | 0.894 / 0.743 / 0.14 | 0.616 / 0.743 / 0.71 | 0.487 / 0.566 / 0.91 | 0.487 / 0.566 / 0.91 | 0.766 / 0.721 / 0.34 | 0.969 / 0.699 / 0.03 |
| 0.3 | flip | 0.835 / 0.643 / 0.19 | 0.465 / 0.643 / 1.12 | 0.000 / 0.000 / 1.65 | 0.006 / 0.006 / 1.70 | 0.658 / 0.643 / 0.51 | 0.925 / 0.631 / 0.08 |

- frozen R (every eps): `tl.any:Red & bk:t_junction<2@[0-5)` (val P 1.00), at eps > 0 plus `tl.any:tau<6@[5-10) & bk:t_junction<1.3@[0-20) & !veh.any:Jun` (val P 0.90, 28 onsets). Do arms invariant (eps 0.3: 0.821 / 0.690 / 0.24 with and without the car).
- noint: eps 0 the light (`tl.v:{Red & tau<6 & tau<6@[0-20)}`); eps 0.1 and 0.3 the oncoming car (`veh.v:{Brake & h<0.08 & z>=47}`, ped0 recall 0, flip 0.00). GBM fooled at 0.1 / 0.3 (flip FA 1.7-2.0).
- Noise table (mechanism): red's onset recall 1.00 -> 0.89 -> 0.69 (val), its precision unchanged (0.51); oncoming brakes 0.97 / 1.00 at every eps. Monotone: supports "a noisier cause makes the shortcut cover relatively more".
- **Problem 1, budget table at eps 0.3**: the timing threshold chosen on val is theta 0 (= alarm whenever R fired in the last 6 s) at every budget; on test this gives FA 0.71 (ind) / 1.12 (flip), far above the 0.25 budget, while R alone has 0.14 / 0.19. Same theta 0 as in g100 (12-14), where it cost only 0.16.
- **Problem 2, the second rule's `!veh.any:Jun`** (no vehicle in the junction): under the confounding the oncoming car stops at red, so "no vehicle in the junction" is a state of the distractor that equals its absence. do(remove the car) cannot reveal it (describe share 0.00, the rule check passes it); it costs FA 0.14 -> 0.19 on flip. Needs an intervention on the distractor's state or the cause side (do(ego light green)), not removal.

### 2026-12-14: budget table fix + cause-side intervention do(ego light green)

- Budget table (the user agreed): R + timing's candidates are the corrector's thresholds above its lowest armed score (theta 0 = R's alarms held 6 s, not a corrector) plus R alone (preferred on a full tie; marked "(R alone)" in the table). Changes g100's 0.16 too.
- Cause side: `run.py --do_target cause` existed (arm `__ped1` = ego red, `__ped0` = ego green, the oncoming car's light as in the source). New `--pr_int_mode cause` (auto when do_pairs.json says target cause): a kept rule that has a false episode in the cause-off arm of >= `--pr_int_pairs` (2) of the pairs whose on arm has more brakes is dropped. No describe / ban / re-search (nothing to delete). Expected: `tl.any:Red & ...` silent in the green arm; the oncoming-brake rules and the `!veh.any:Jun` patch rule (problem 2) alarm there.
- int_chain: `DO_TARGET=cause` -> do-pairs `<name>_docause`, summaries `*_conf_noise_<run>_cause`; new run `gdata` (GBM with the do-pair rows, the fair baseline for a cause-side intervention: a ban is empty here).

### 2026-12-14 13:40: tl100 rerun + first do(green) run

- Distractor side with the new budget table: frozen flip eps 0.3 now 0.835 / 0.643 / 0.19 (R alone chosen; was 0.465 / 0.643 / 1.12). noint fooled at 0.1 / 0.3 (flip 0.00 / 0.00 / 1.65).
- do(green), first run: ran (audit requested do(tl, veh); class tl), 2 pairs, 0 rules dropped: same R as noint (shortcut at eps 0.1 / 0.3). Cause: the k = 2 pairs had one source with the cause (D red) and one without (D green: the oncoming car drives through, nothing alarms in the green arm); the shortcut alarmed in the green arm of 1 pair, threshold 2. On all 200 pairs the evidence is clear (shortcut R: green-arm FA 1.50; sources with C: 3.00).
- Fix: in cause mode the brakes-first order counts the brakes of the source video (turn the cause off where the effect happened), not of the arms (every red arm brakes).

### 2026-12-14 evening: do(green) rerun with source-brake ordering, and the cause-side threshold
- Pairs now informative (H1 red: follows 2 / alarms with the cause off 0; H3 oncoming brakes: 0 / 2); 63 of 199 kept rules dropped. But `veh.v:{Brake@[5-20) & hw<7.1@[5-20) & hw>=5.2}` alarmed in the green arm of < 2 pairs, survived and entered R: flip R + T 0.420 / 0.892 / 1.87 (eps 0.1), 0.360 / 0.580 / 1.57 (0.3). gdata (GBM + do rows): 1.64 / 1.66.
- Fix: `--pr_int_cause_pairs` (default 1) replaces `--pr_int_pairs` in cause mode. The cause-off arm has no brake by construction, so one alarm there is a certain counterexample. Rerun tlc100 frozen + gdata pending.
- 2026-12-14 15:32 rerun with `--pr_int_cause_pairs 1` (`sumo_conftl_100/sync/20261214-153224_conf_noise_{frozen,gdata}_cause`, on /storage-01): eps 0 R = `tl.v:{Red & tau<6 & tau<6@[0-20)}`, flip 1.000 / 1.000 / 0.00. eps 0.1: 101 of 199 rules dropped (was 63), 93 silent on the 2 pairs; R = red + 2 oncoming-brake variants never seen on the pairs (`veh.v:{Brake@[5-20) & off>0.025@[5-10)}`, `... & lat_in>1.4`), flip 0.513 / 0.892 / 1.29 (was 1.87); eps 0.3: R = red + 4 such variants, 0.396 / 0.631 / 1.46. On all 200 do arms R's green-arm FA 1.06 / 1.36, so more pairs would refute them. gdata (GBM + do rows) unchanged, 1.64 / 1.66.
- Diagnosis: a rule-level test only refutes the rules that fire on the k pairs (the atom-scope problem of the distractor side, section 2026-12-10). Proposal: generalise the cause-side verdict to atom families as the distractor side does: stems that occur mostly in dropped rules (and not in rules that follow the cause) are banned, then re-search.
- Implemented 2026-12-14 (`--pr_int_cause_family`, default True): a family = agent group + primitive (selector, cut, window ignored; a bound atom has one per literal, `veh.v:{Brake & hw<7.1}` -> `veh:Brake`, `veh:hw`). Implicated if a dropped rule uses it; acquitted if a rule that follows the cause (on-arm alarm, no off-arm alarm) needs it (without that family's atoms the rest no longer follows, or is empty). Implicated and not acquitted -> banned, kept rules with a banned atom dropped, re-search without them (the re-search now applies the cause-side test). Toy: red kept, `veh:Brake` / `veh:hw` banned, the silent variant and `Brake & Red` dropped. md: "Cause families" section. Rerun tlc100 pending.
- 2026-12-14 15:56 rerun with cause families (`sumo_conftl_100/sync/20261214-1556*_cause`, storage-01): eps 0 R `bk:t_junction<2@[0-5) & !tl.any:Green`, flip 1.000 / 1.000 / 0.00. eps 0.1: banned 17 veh families (`veh:Brake` 100 dropped rules, `veh:hw` 38, ...; none acquitted), 3623 atoms; re-search 135 kept; R = `tl.any:tau<6@[5-20) & tl.v:{Red & bottom<0.7 & tau<6}` + 3; flip 0.821 / 0.904 / 0.30 (was 1.29). eps 0.3: flip 0.600 / 0.650 / 0.66 (was 1.46). The leftover rules use oncoming-car STATE families that no dropped rule of the first pass used (`veh:IncomLane`, `veh:Jun`, `veh:left_of_me`, `veh:v_obj`, `veh:MovTow`), so never implicated; the re-search's 36-39 contradicted rules are not turned into family bans. gdata unchanged (1.64 / 1.66).
- Next (proposed): iterate implicate -> ban -> re-search -> contrast until no rule is dropped (fixpoint, max 3 rounds), same 2 pairs.
- Implemented 2026-12-14 evening: `--pr_int_cause_rounds` (default 3). After each re-search the same 2 pairs test the new pool; the families of its contradicted rules are implicated, acquitted ones (needed by a rule that follows the cause; acquittal is sticky) are kept, the rest banned; kept rules with a newly banned atom are dropped and the search runs again, until a round bans no new family. md: "Round k" lines under "Cause families"; JSON `family.rounds`. Rerun tlc100 frozen + gdata pending.
