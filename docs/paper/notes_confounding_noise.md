# Paper notes: confounding + noisy perception → the learner picks "cause OR confounder"

Status: **observational part done** (2026-12-09). The intervention part is being designed (section 5).
Related: `notes_search_pruning.md`. That one is how the true rule survives the search; this one is what the
learner does with it.

## 1. Setting

- Benchmark `sumo_conf2_<rho>`. The cause of braking is the junction control: `bk:must_yield` (stop sign) together
  with being near the stop line. The distractor is a pedestrian on the sidewalk. In train / val the pedestrian is
  present at stop junctions with rate rho (rho = 1 or 0.9), so the two co-occur.
- Two test sets: `independent` (control and pedestrian independent) and `flip` (association swapped: pedestrians
  at main-road junctions, none at stop junctions). **Both test sets are off the confounded distribution**; only
  train / val are "observational" in the confounded sense.
- Perception noise eps (`--pr_bk_noise`): with probability eps a whole video's junction control is perceived wrong
  (stop ↔ main road; both atoms flip together). The draws are nested across eps. The noise applies to every split
  and to the GBM alike. The pedestrian is always perceived correctly.
- Search: strict dominance pruning (`--pr_child_dominate 1 --pr_child_dom_mode strict`), see the pruning notes.

## 2. Hypotheses compared (fixed rules, `--pr_hyp configs/hyp/trace_conf.json`)

| | rule |
|---|---|
| H1 cause | `must_yield & near@[0-5)` |
| H2 cause OR confounder | `(must_yield & near@[0-5)) OR (near@[0-5) & ped.count>=1)` |
| H3 confounder | `near@[0-5) & ped.count>=1` |
| H4 near only | `near@[0-5)` |

## 3. Results (rho = 1; rho = 0.9 nearly identical). Runs: `sumo_conf2_{100,90}/sync/2026120916562*_conf_noise_hyp`

| eps | val frame P (onsets / 177): H1 → H2 | independent test, event P / R / FA/min: H1 → H2 | flipped test: H1 → H2 |
|---|---|---|---|
| 0 | 1.00 (177) → 1.00 (177), **tie** | 1.00/1.00/0.00 → 0.86/1.00/0.39 | 1.00/1.00/0.00 → 0.84/1.00/0.51 |
| 0.1 | 0.93 (159) → **0.94 (171)** | **0.94/0.90/0.13** → 0.83/0.92/0.45 | **0.97/0.92/0.08** → 0.82/0.92/0.53 |
| 0.2 | 0.92 (142) → **0.93 (167)** | **0.92/0.76/0.17** → 0.81/0.82/0.48 | **0.94/0.81/0.13** → 0.80/0.81/0.53 |
| 0.3 | 0.89 (131) → **0.91 (163)** | **0.83/0.66/0.33** → 0.76/0.78/0.61 | **0.89/0.70/0.22** → 0.76/0.70/0.58 |

Learned system at eps 0.1 (R + timing, FA budget 0.25): independent 0.85 / 0.92 / 0.41, flipped 0.83 / 0.92 / 0.50,
i.e. ≈ H2. GBM on the same noisy atoms: 0.80 / 0.92 / 0.58 and 0.79 / 0.92 / 0.66. At eps 0, the learned R is H1
(R + T 1.00 / 0.99 / 0.00).

## 4. Claims these numbers support

1. **The observational optimum is "cause OR confounder".** For eps > 0, H2 covers more val onsets than H1 at an equal
   or higher precision. The noise hides the cause in eps of the stop videos, and the always-visible confounder fills
   part of that gap. Any learner that selects on observational data prefers H2.
2. **The learner finds that optimum faithfully.** The learned rules ≈ H2, and the GBM behaves the same way. The failure
   is in what observational data can identify, not in the learner.
3. **Off the confounded distribution, H1 wins clearly.** At about the same recall, it has 3-6x fewer false alarms
   (eps 0.1 flipped: 0.08 vs 0.53 FA/min), because pedestrians at main-road junctions trigger the OR-term.
4. **The deviation starts exactly at eps > 0.** At eps 0, H1 and H2 tie on val, and the learner picks H1. This is
   the clean starting point of the curve.
5. The recall H2 gains is small (+0.02 at eps 0.1, +0.12 at 0.3): only about 29% of the test stop onsets have a
   pedestrian in view. The false-alarm cost appears at every eps.
6. **Target for the intervention step:** move the selection from H2 to H1. At eps 0.1 (flipped), that means the
   same recall 0.92 with FA/min going from 0.53 to 0.08.

## 5. Intervention step: design (agreed 2026-12-09)

- **Use:** interventional data is used to **select among candidate rules** (the kept pool and the compressed sets).
  It is not used as extra training data.
- **Two tracks; report both, including whichever fails:**
  - *Simulator track* (synthetic only): true interventions do(pedestrian) by re-simulation.
  - *Real-world-feasible track* (also on ROAD++): no re-simulation. See the options in the conversation of
    2026-12-09; to be filled in once chosen.
- Pending: the results of both tracks; k-vs-false-alarm curves; GBM given the same k.

## 6. Route B (natural experiment, real-world feasible): negative on this benchmark (2026-12-09)

Test: H6 = `near & ped.count>=1 & !must_yield`, the term H2 adds to H1. Observational data alone can reject it only
if its train / val precision is low. Runs: `sumo_conf2_{100,90}/sync/2026120917332*_conf_noise_h6`.

| | eps 0.1 | eps 0.2 | eps 0.3 |
|---|---|---|---|
| rho 1: train / val precision | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| rho 0.9: train / val precision | 0.77 / 1.00 | 0.90 / 1.00 | 0.94 / 1.00 |
| test event precision (both rho) | 0.04-0.11 | 0.00-0.32 | 0.00-0.52 |

- At rho 1 the term is perfectly precise on observational data at every eps: route B cannot reject it.
- At rho 0.9 it is borderline only at eps 0.1 (train 0.77; val too small: 1.00). At eps >= 0.2 it looks precise again,
  because the noise hides more stop junctions among the videos with "a pedestrian and no stop sign seen".
  Rule of thumb: natural variation can identify the cause only when eps is clearly below 1 - rho.
- Decision: route B is reported as a negative result; no selection code for it.
- Caveat: the rho 0.9 flipped eps 0.3 cell of that run was overwritten by the eps 0.2 run (output folder clash, below).
  The train / val columns above are from the independent-test runs, which are intact.

## 7. Data integrity note (2026-12-09)

Two prim_rules runs that ended in the same second wrote into one output folder (`config.sync_dir` used
seconds-only names). Affected files (identical JSON):
- `sumo_conf2_100/sync/20261209-145650_conf_noise_domS`: independent eps 0.1 = eps 0.2. The strict-pruning numbers for
  those two cells in `notes_search_pruning.md` (e.g. "strict 0.83 / 0.92") may belong to the other eps. Rerun before
  quoting them.
- `sumo_conf2_90/sync/20261209-173323_conf_noise_h6`: flipped eps 0.2 = eps 0.3.
Fixed in `config.sync_dir` (a new folder per run, suffix `_2`, `_3`, ...). No other sweep folder has duplicates.

## 8. Route A, first valid run (k = 10, rho 1, eps 0.1) and a correction to section 4 (2026-12-09)

Run: `sumo_conf2_100/sync/20261209-175614_conf_noise_int10` (after the maps.json fix; the 17:41 run is invalid).

- The interventional data separates the hypotheses (20 videos, 18 onsets), event P / R / FA/min:
  H1 1.00 / 1.00 / 0.00; H2 0.95 / 1.00 / 0.18; H4 near only 0.90 / 1.00 / 0.35; H6 0.00 / 0.00 / 0.18.
- 30 of 336 kept rules were dropped (all pedestrian rules), **but the final R is unchanged**:
  independent 0.85 / 0.92 / 0.41, flipped 0.83 / 0.92 / 0.50, identical to the run without interventions.
- Reason: R never contained a pedestrian rule. R is one m-of-n rule,
  `t_junction<2.6@[0-20) & 2 of {must_yield, t_junction<2.6@[5-10), a_req_stop<4.2}`, val event P 0.71, test event
  P 0.72, which is essentially H4 (near only). All four compression targets give this same rule: it meets the m-of-n
  target on frame precision (0.86) and the val budget FA/min <= 1 (0.97), and it has the most val onsets (177 vs
  159 for H1). The timing corrector then removes most of its false alarms. The H2-like rule exists only in Form B
  (`near & [1.63 must_yield + 0.29 ped.hw + ...] >= 0.36`, test event 0.85), which was not chosen.
- **Correction to claims 1-2 (section 4):** "the learner picks H2" was a coincidence of the final numbers.
  With noise, the learner's selection moves to near-only (H4), not to the confounder. The pedestrian plays no role
  in R. The hypothesis comparison (H1 vs H2 on val) is still right; the learner simply does not reach H2 because its
  selection rule (most onsets at frame precision >= target, FA/min <= 1) prefers H4.
- Consequence: filtering the kept pool cannot move R. Next: a tighter selection budget (`--pr_select_budget 0.25`),
  with and without `--pr_int`, to see whether R then becomes H1 or H2.
- Budget 0.25 (runs `20261209-1807{53_conf_noise_b25,48_conf_noise_b25int10}`): no target meets it, and all four
  targets still give the same single m-of-n rule, with or without `--pr_int`; R and the test numbers are unchanged.
  The budget cannot help, because the m-of-n step itself produces only that rule. Mechanism: the m-of-n target is a
  *frame* precision. The near-only rule reaches 0.86 frame precision (event 0.72), because a car that stops spends
  many frames near the line, while a car on the main road passes in a few frames. Frame precision therefore
  over-weights the stop junctions. All default targets are <= 0.8, so the near-only rule always qualifies.
  Next: targets above 0.86 (`--pr_target_select 0.9:0.8,...`). Then H2 (train frame P 0.95, 1004 onsets) should
  beat H1 (0.95, 931 onsets).
- Targets 0.9-0.95 (runs `20261209-1818{37_conf_noise_t90,46_conf_noise_t90int10}`; the two are identical):
  0.95 / 0.8 is chosen. Its best val prefix is a single rule, `dist_junction>={13,28} & must_yield & near` (≈ H1;
  158 val onsets at FA/min 0.11; test event P 0.94 / 0.97 flipped). **But the final R keeps both rules.** The other
  one is `near & 1 of {ped.h>0.02, t_junction<4.5}`, which is near-only. So the test numbers are unchanged:
  0.83 / 0.91 / 0.45 and 0.82 / 0.91 / 0.53. The selection scores a prefix of R, but R is not cut to that prefix
  (a bug: `sel_score` vs the restore of `sel_best`). Again no H2-like m-of-n rule appears, and the interventions
  change nothing.
- After the prefix fix (runs `20261209-1829{45_conf_noise_cut,40_conf_noise_cutint10}`; identical): R is cut 2 -> 1
  (the H1-like rule). Then coverage completion (`--pr_complete`) adds `ped.any:hw<8.3 & near@[0-5)` (= H3; 12 new val
  onsets, 0 false, val precision 1.00). **So R = H1 + H3 = H2, and now for the stated reason.** Test: independent
  0.83 / 0.92 / 0.45, flipped 0.82 / 0.92 / 0.53, i.e. H2's numbers. The confounding claim holds for the learned
  model (supersedes the "coincidence" correction above).
- The interventions did not remove it: H3's interventional event precision is 0.88 (>= `--pr_int_prec` 0.7). Most of
  the interventional videos are stop junctions, where "near & pedestrian" is still a true alarm. Only the arms with
  a pedestrian added at a main-road junction expose it (H6: 0.00 precision, FA 0.18/min). A precision threshold
  is the wrong test. The right one is the paired contrast: a rule whose alarms change between the two arms of a pair
  while the brake does not is responding to the distractor. Perception noise is the same in both arms (keyed by the
  source video), so this test is not affected by eps.
- Implemented the paired contrast: `--pr_int_mode pair --pr_int_pairs m`. Per pair whose two arms have the same
  number of onsets, the rule's alarms per arm = detected onsets + false episodes. Count the pairs with more alarms in
  the arm with the distractor (up) and with more alarms in the arm without it (down). Drop the rule if
  |up - down| >= m. These are counts per arm, because the arms are not frame-aligned. The report gives up / down per
  hypothesis. The old precision test stays as `--pr_int_mode prec` (default).
