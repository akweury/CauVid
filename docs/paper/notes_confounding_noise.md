# Paper notes: confounding + noisy perception → the learner picks "cause OR confounder"

Status (2026-12-09, late): **first clean positive result.** Interventions (atom-family bans from paired
do(distractor) runs) plus a precision-first rule set give R = the true rule at rho 1, eps 0.1 (section 12). The
observational part is done (sections 1-4). Next: the robustness sweep (section 14) and the elimination framework
(section 13).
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

## 9. Paired contrast, first runs (rho 1, eps 0.1, k = 10 pairs), 2026-12-09

Runs: `sumo_conf2_100/sync/20261209-184233_conf_noise_pair10` (`--pr_int_mode pair --pr_int_pairs 2`) and
`.../20261209-184240_conf_noise_int95` (`--pr_int_mode prec --pr_int_prec 0.95`). Common flags: strict dominance,
`--pr_target_select 0.9:0.8,0.9:0.7,0.95:0.8,0.8:0.7 --pr_select_budget 0.5 --pr_int sumo_conf2_100_do --pr_int_k 10`.

The interventional data (20 videos, 18 onsets) separates cause from shortcut. Pairs with more alarms with / without
the pedestrian: H1 0 / 0; H3 `near & ped.count>=1` 8 / 0; H4 near only 0 / 0.

| run | flipped test @ FA budget 0.25: R / P / FA/min | final R |
|---|---|---|
| no interventions (sec. 8) | 0.91 / 0.82 / 0.53 | m-of-n with pedestrian options |
| prec >= 0.95 | 0.91 / 0.82 / 0.54 | 55 of 336 kept rules dropped; R still has `near & 1 of {ped.any:h>0.02, t_junction<4.5}` |
| **pair, >= 2 pairs** | **0.92 / 0.97 / 0.08** | 95 dropped; R = the carried true rule `dist_junction>={13,28} & must_yield & near` |
| GBM | 0.92 / 0.79 / 0.66 | |

- The precision test is the wrong test (as section 8 argued). The paired contrast is the right one.
- Caveat: in the pair run, the true rule survived the compression partly by luck. The other compressed candidate still
  had pedestrian atoms as m-of-n options, which the rule-level drop does not touch (section 10).

## 10. Atom-family bans (`--pr_int_mode family`), 2026-12-09

Idea: drop whole atom families, not single rules. Rule-level drops let pedestrian atoms back in as m-of-n options or
residual evidence.

Method:
- For each atom, compare the frames it holds in the two arms of every pair, **using only pairs whose brakes are
  unchanged**. In those pairs the distractor is no cause.
- Two-sided sign test, p < `--pr_int_atom_p` 0.05, over the non-tied pairs (at least 3).
- An atom is *not* banned if it also changes in pairs where the brakes changed (there the distractor is a cause).
- Only agent atoms (`veh. ped. cyc. tl.`) are banned. A flagged ego / bk atom is a measurement the distractor
  disturbs; it is reported only.
- Scope `--pr_int_ban_scope`: `stem` (the flagged atom's family: name without cut / window), `atom`, or `group`
  (every atom of the agent group, e.g. `ped.*`).
- Banned atoms leave the kept rules, the compression, the residual pool and the timing corrector features.

Results (rho 1, eps 0.1, k 10; flipped test @0.25, R / P / FA/min):

| run | outcome |
|---|---|
| `20261209-202346_conf_noise_fam10` (stem) | 1498 atoms flagged, 69 `ped.*` families (2124 atoms) banned, 270 kept rules dropped. **0.93 / 0.80 / 0.61.** One pedestrian atom survived (`ped.centre:h>0.01@[20-40)`: the centre selector is rarely in view, too few non-tied pairs to test). |
| `20261209-202358_conf_noise_fgrp10` | **invalid**: `$COMMON` was empty in that shell, so it ran without `--pr_int`. |
| `20261209-203558_conf_noise_fgrp10` (group) | **No pedestrian atom left in R.** Still 0.93 / 0.80 / 0.61: the main rule became `near@[5-10) & 1 of {must_yield, dist_junction>=28}`, plus a weighted residual rule with `has_priority` (+2.47). |

- Side finding: flagged but not banned were `ego:speed`, `bk:a_req_stop`, `ego:AV-Mov`. The pedestrian changes the
  ego's speed (SUMO slows vehicles near a crossing with a pedestrian next to it), though not its brake onsets. So
  the distractor is not fully inert in SUMO. Report this. If needed, place it farther from the crossing.
- The shortcut is gone; the remaining false alarms come from the learner covering the ~10% of brakes the noise hides
  with generic options (section 11).

## 11. Patching the compression: what was tried and did not work (2026-12-09)

All runs: rho 1, eps 0.1, k 10, family / group bans. Every patch closed one path; the false alarms came back through
the next one. All the paths have the same root: several steps of the pipeline try to cover *more* onsets, and ~10% of
the onsets cannot be explained under eps 0.1.

| patch | flag | run | result |
|---|---|---|---|
| precision drop δ / coverage gain γ: an invented rule may not replace a more precise carried rule unless it covers γ = 10% more | `--pr_comp_prec_drop 0.05` | `..._fgrpc10` | **no effect.** The generic rule covers 1/0.9 - 1 ≈ 11% more, just above γ. A fixed ratio is no criterion. |
| val recall × precision as the selection score | `--pr_select_metric rp` | `20261209-213514_conf_noise_rp10` | **no effect.** All four compression targets contain the same generic rule. |
| marginal precision: the invented rule's rows beyond the carried rule must have train precision >= 0.7 | `--pr_comp_marginal True` (+ rp) | `20261209-213930_conf_noise_rpm10` | **main rule fixed** (`must_yield & near@[5-10)`, P 0.94-0.97). But a weighted residual rule (`has_priority` +1.57, `ego:speed>0.1` +1.75, ...) still fires on main roads: it learns the noise pattern "brake at a perceived main road". Total still 0.92 / 0.80 / 0.61. |

Decision: stop patching the compression. Use the precision-first rule set (section 12).

## 12. Precision-first rule set (`--pr_r_mode precise`): first clean positive result, 2026-12-09

Idea (the user's): precision comes first.
1. Take the kept rules with val **event** precision >= `--pr_hp_prec` 0.9 that detect onsets in >= `--pr_hp_videos` 3 val videos.
2. Their union is the ceiling at this precision.
3. Greedy cover: add the rule with the most new val onsets, only while the union stays >= 0.9; at most `--pr_hp_max` 12 rules.
4. Merge rules that differ only in cuts / windows if the merged rule stays >= 0.9.
5. The coverage completion uses the same bar.

No compression and no residual rules: a rule that buys onsets with false alarms never qualifies.

Run `sumo_conf2_100/sync/20261209-220009_conf_noise_hp10` (rho 1, eps 0.1, k 10, family / group bans, strict dominance):

| | flipped test @0.25 (also @0.5, @1) | independent test |
|---|---|---|
| **R + T (precise + interventions)** | **0.917 / 0.951 / 0.13** | **0.908 / 0.944 / 0.13** |
| GBM | 0.917 / 0.791 / 0.66 | 0.916 / 0.795 / 0.58 |
| best compression patch (rpm10) | 0.917 / 0.802 / 0.61 | 0.916 / 0.805 / 0.54 |

- 25 of 47 kept rules are eligible. Ceiling: val recall 0.910, precision 0.947, FA/min 0.12. This is the bound set by
  the ~10% hidden stop signs.
- R has 2 rules:
  1. `must_yield & t_junction<2.6@[0-20)` (val P 0.95, 159 onsets): the true rule.
  2. `ego:AV-Mov@[20-40) & a_req_stop>=2.9 & near@[0-5)` (val P 0.91, 10 onsets): a kinematic cue ("still driving, close, must brake hard"), not a shortcut.
- Same recall as the GBM, precision 0.95 vs 0.79, 5x fewer false alarms; flipped ≈ independent, so the shortcut plays
  no role. The result is mechanistic, not the luck of section 9.
- Caveat: one setting, one seed. The merge branch was not triggered here (untested on real data).

## 13. Elimination framework (discussion, 2026-12-09; to be built)

The user's two points:
- (a) Search many local optima. Do not depend on one search tree; keep many candidates and summarise them.
- (b) The true rule may rank low even inside the top k; the top k may be all shortcuts or second-best rules. **The
  core of the method is how to merge, filter and eliminate rules robustly so that the true rule survives.**

Plan:
1. **Diverse candidate pool**: global beam search plus *seeded* search (per uncovered onset, search short-to-long
   among the atoms that hold before it, as in Progol / Aleph). Keep every candidate that passes a loose bar
   (e.g. P >= 0.7 on >= 2 videos); no top-k cut.
2. **Competing explanations**: group the rules that explain roughly the same onsets with different atoms
   (e.g. must_yield & near vs ped & near).
3. **Elimination, cheapest first:**
   1. multi-video reliability (event precision on several videos);
   2. **screening off** (observational): within a group, compare A & !B with B & !A; the cause screens off the
      shortcut;
   3. **paired interventions, only for the groups that step 2 cannot decide** (A and B always co-occur, e.g. rho 1).
      This is where the small intervention budget goes;
   4. simplicity: at equal coverage and precision, keep the more general rule.
4. **Summary**: the precision-first rule set (section 12).

Expected limit of step 3.2: under perception noise, screening off is fooled. In the videos with a missed stop sign,
the pedestrian is present and the car brakes, so "pedestrian & no cause seen" looks causal (route B, section 6, is
the same effect). The paper can show where observation suffices (rho < 1, small eps) and where interventions are
needed.

Search-side background (discussed): the beam ranks by the precision bound at every depth, but a short rule's value is
its *potential*. Alternatives: seeded search (above), or ranking parents by an optimistic estimate of their best
refinement (subgroup discovery, branch and bound). Strict dominance pruning (`notes_search_pruning.md`) already
removes the crowding by narrow, perfectly precise shortcut children.

## 14. Next runs (2026-12-09)

Robustness of section 12. Common flags: strict dominance, `--pr_int sumo_conf2_100_do --pr_int_mode family
--pr_int_ban_scope group --pr_r_mode precise --pr_hp_prec 0.9`.
- eps 0.1 / 0.2 / 0.3 at rho 1, k 10 (tag `_hpsweep`). rho 0.9 needs its own do(distractor) dataset.
- Intervention budget k = 1, 2, 5, seeds 0-2 (tags `_hpk<k>s<seed>`).
- Lead scene with `hp90` (`scripts/main_budgets.sh`): does precision-first keep the recall in an ordinary scene?
- Still missing: GBM given the same k interventional videos as training data (the fair baseline).

## 15. Refined plan and the candidate-pool audit (discussion and code, 2026-12-09)

The user's refinement of section 13:
- Seeded per-onset search is probably not the key. The key is that **the pool contains the true rule**. Many rules
  that merely co-occur with the positives rank ahead of it, so a top-k pool can miss it. We must measure how large
  the pool must be (and how stable that is across subsets of the training data).
- Competing explanations can have the same or similar recall and precision; statistically they cannot be told apart.
  **Never choose among them by rank or top-k: keep them all when unsure.**
- The first step of the elimination: find which rules can be eliminated **without** interventions, and which are
  statistically indistinguishable from the true rule. Only the latter go to the intervention step.
- Concept: the **Rashomon set** of a group of competing rules: the rules whose performance cannot be told apart from
  the best one's (cf. Semenova, Rudin & Parr on Rashomon sets; to cite properly).
- Teaching example: `example_horse_word.md` (horse image vs the word "horse": version A tie, version B the shortcut
  looks better, interventions, three kinds of rules).

Audit (`--pr_audit True --pr_audit_ref configs/hyp/audit_conf.json`; diagnosis only, changes nothing):
1. Reference rules (true / shortcut / other) in the pool: candidate? kept? rank by val bound, val precision and
   val onsets; rank by the bound inside each of `--pr_audit_folds` 3 train folds (videos shuffled). This tells how
   large a top-k pool must be.
2. Competing groups: the kept rules clustered by their train onsets (`cluster_rules`, overlap 0.6).
3. Rashomon set per group: paired bootstrap over val videos (200 samples) of val recall × event precision. A member
   is outside if it scores below the group's best in >= 95% of the samples (eliminable observationally).
4. Screening off: each Rashomon member against the anchors (the group's best and the true rule): val events of
   "A and not B" and "B and not A". Decided when both have >= 3 episodes; else "indistinguishable: needs an
   intervention".
5. The report gives the funnel (candidates → kept → groups → Rashomon → screened off → ambiguous) and where each
   reference rule ends up.

Smoke test (toy data): the true rule ranked 794 / 277 / 85 in the three train folds: the rank is unstable across
subsets of the training data, which supports keeping a large pool.

Planned runs: rho 1 and 0.9 × eps 0 / 0.1 / 0.2, without interventions, strict dominance.

Expected:
- At rho 1 the shortcut stays in the Rashomon set and is "indistinguishable".
- At rho 0.9 with a small eps, screening off removes part of it.
- With a larger eps, screening off is fooled (route B, section 6).

## 16. Robustness sweep of section 12 (2026-12-09)

Flags: strict dominance, `--pr_int sumo_conf2_100_do --pr_int_mode family --pr_int_ban_scope group --pr_r_mode
precise --pr_hp_prec 0.9`.

### Noise (rho 1, k = 10): `sumo_conf2_100/sync/20261209-222653_conf_noise_hpsweep`. Test @ FA budget 0.25: R / P / FA/min

| eps | ceiling (val R, P) | R + T independent | GBM independent | R + T flipped | GBM flipped |
|---|---|---|---|---|---|
| 0.1 | 0.91, 0.95 | 0.908 / 0.944 / 0.13 | 0.916 / 0.795 / 0.58 | 0.917 / 0.951 / 0.13 | 0.917 / 0.791 / 0.66 |
| 0.2 | 0.82, 0.91 | 0.779 / 0.919 / 0.17 | 0.840 / 0.786 / 0.56 | 0.815 / 0.926 / 0.18 | 0.815 / 0.770 / 0.66 |
| 0.3 | 0.70, 0.90 | 0.557 / 0.859 / 0.22 | 0.649 / 0.727 / 0.61 | **0.643 / 0.923 / 0.14** | **0.387 / 0.607 / 0.67** |

- Precision stays at 0.86-0.95 at every eps. Recall follows the ceiling, i.e. the share of stop signs that are seen.
  The shortcut never returns (3276 pedestrian atoms banned in each run).
- Flipped test: same recall as the GBM at eps 0.1 / 0.2 with 3.7-5x fewer false alarms. At eps 0.3 the rules are
  better on recall too (0.64 vs 0.39): the GBM leans on the pedestrian, which is gone at the flipped stop junctions.
- Independent test at eps 0.2 / 0.3: lower recall than the GBM (0.78 vs 0.84; 0.56 vs 0.65). The GBM recovers some
  hidden-stop brakes through the pedestrian, which is present at half of them there; this does not transfer
  (flipped). Report it as the price of refusing the confounder.
- rho 0.9: the run finished on the server but is not synced yet. Note: it used the rho 1 do(distractor) dataset.

### Intervention budget (rho 1, eps 0.1; k = 1, 2, 5; seeds 0-2): `..._conf_noise_hpk<k>s<seed>`. Flipped test @0.25

| k | seed 0 | seed 1 | seed 2 | onsets in the sampled pairs (s0 / s1 / s2) |
|---|---|---|---|---|
| 1 | 0.917 / 0.824 / 0.53 | same | same | 0 / 2 / 2 |
| 2 | 0.917 / 0.824 / 0.53 | 0.917 / 0.828 / 0.51 | 0.917 / 0.824 / 0.53 | 0 / 2 / 2 |
| 5 | 0.917 / 0.870 / 0.37 | 0.911 / 0.836 / 0.48 | 0.917 / 0.870 / 0.37 | 2 / 8 / 6 |
| 10 | 0.917 / 0.951 / 0.13 (sec. 12) | | | 18 |

- **For k <= 5, no atom is flagged, so no family is banned.** The two-sided sign test cannot reach p < 0.05 with
  fewer than 6 non-tied pairs (the smallest p is 2 · 0.5^n; for n = 5 it is 0.0625). Only the rule-level paired
  contrast acts (k = 5: 17 of 336 rules dropped), and pedestrian rules enter R (e.g. `ped.largest:h>0.02 & near`,
  val P 1.00). Hence the k <= 5 numbers are close to no interventions (0.82 / 0.53).
- Many sampled pairs contain **no brake at all** (0 onsets for k = 1, 2 with seed 0). A pair without a brake says
  nothing about whether the pedestrian causes braking.
- Conclusion: the family test is the right idea but the wrong statistics for small budgets. The intervention is
  (near-)deterministic: which atoms describe the removed pedestrian is not a statistical question.

Proposed fix (to discuss):
1. Identify the atoms that describe the removed entity **deterministically** within one pair: recompute the atoms of
   the with-distractor arm with that agent's boxes deleted. The atoms that change are its description;
   frame-aligned, no sign test.
2. Treat the causal question separately: in pairs **with brakes**, did the brakes stay? Count the informative pairs
   (with onsets) whose brakes are unchanged vs changed. Ban if >= m informative pairs and (almost) no change.
3. Sample the intervention pairs at brake events, so that every pair is informative.

## 17. Entity mode for interventions (`--pr_int_mode entity`), code 2026-12-10

Implements the fix proposed at the end of section 16. Code: `prim_rules.py`, the `--pr_int` block.

- **Which atoms describe the distractor (deterministic).** For every sampled pair, the with-distractor arm
  (`<vid>__ped1`) is read a second time with every box of the agent deleted (tube uid ending in
  `-<--pr_int_agent>`, default `ped`). The drop files go to `<cache>/int_drop_<pr_int>/gt/`. An atom "describes"
  the agent if it changes on any frame of any pair. No sign test, so this works for k = 1.
- **Is it a cause (separate count).** Only pairs with an onset of the head in either arm are informative. A pair is
  "changed" if its onsets differ between the arms. Verdict "no cause" if >= `--pr_int_min_inf` (2) informative
  pairs and <= `--pr_int_max_changed` (0) changed pairs. Then the describing atoms of the agent's group are
  banned with `--pr_int_ban_scope`, and the kept rules that use them are dropped.
- **Pairs with brakes first.** `--pr_int_brakes_first True` orders the seed-shuffled pairs by "has an onset of the
  head" before taking the first k. Section 16: with random pairs, k = 1, 2 often had 0 onsets.
- Changed atoms outside the agent's group are only listed, never banned (they are measurements the distractor
  disturbs, e.g. `ego:speed<` in the toy).
- Note: with the default `--pr_int_min_inf 2`, k = 1 can never ban. Run k = 1 with `--pr_int_min_inf 1` too.

### Smoke test (synthetic toy, scratchpad; not a result)

The toy has a pedestrian cause (R1, crossing pedestrian `p1`) and a distractor pedestrian `pw` on every frame.
`--pr_int_agent pw --pr_int_brakes_first True`:

| k | scope | informative / changed pairs | agent atoms changed | banned | R1 recall (test) |
|---|---|---|---|---|---|
| 2 | group | 2 / 0 | 553 | 2416 (all `ped.*`) | **0 / 9** |
| 2 | atom | 2 / 0 | 553 | 553 | 9 / 9 |
| 12 | group | 8 / 0 | 602 | 2416 | 0 / 9 |

- **Finding: the group scope is unsafe when the cause and the distractor are of the same class.** It bans every
  pedestrian atom, including those of the true pedestrian cause. In `sumo_conf2` the cause is the junction control,
  so the group scope did no harm there (section 12). But it would in a benchmark with a pedestrian cause. The
  verdict "this pedestrian is not a cause" does not justify "no pedestrian is a cause".
- The atom scope bans exactly what the deleted entity changes. Its risk is the other way round: with small k, cut
  or window variants that are not realised in the k pairs can leak through. Hence the server sweep compares the
  atom, stem and group scopes.

### Server runs (pending)

Flipped test @0.25 vs section 16 (family mode: k <= 5 = no ban). Tags `_ent<k><scope>s<seed>`, rho 1, eps 0.1.

## 18. rho 0.9: the true rule is never generated when eps > 0 (results 2026-12-10)

Runs: `sumo_conf2_90/sync/20261209-222653_conf_noise_hpsweep` (section 16 flags: strict dominance, k 10 family /
group bans from `sumo_conf2_100_do`, precise R) and `sumo_conf2_90/sync/20261209-233052_conf_noise_audit` (no
interventions, audit). The brakes are the same as at rho 1 (same seeds, the distractor causes no brake). The pedestrian
co-occurs less: H3 "near & pedestrian" train P 0.97, 710 onsets (rho 1: 1.00, 787).

Test @ FA budget 0.25, R + timing vs GBM (val thresholds), P / R / FA/min:

| eps | independent: R+T | GBM | flipped: R+T | GBM | R |
|---|---|---|---|---|---|
| 0.1 | 0.839 / 0.916 / 0.43 | 0.786 / 0.924 / 0.61 | 0.838 / 0.923 / 0.48 | 0.787 / 0.923 / 0.67 | `near & >= 1 of {a_req_stop<2.9, dist_junction>=28, must_yield}` (≈ near only) |
| 0.2 | 0.804 / 0.847 / 0.50 | 0.782 / 0.840 / 0.59 | 0.820 / 0.815 / 0.48 | 0.779 / 0.780 / 0.61 | same with `ego:speed>0.1` |
| 0.3 | 0.726 / 0.603 / 0.59 | 0.729 / 0.634 / 0.59 | 0.707 / 0.417 / 0.54 | 0.615 / 0.339 / 0.59 | `a_req_stop>=1.8 & >= 2 of {...}` |

For reference, rho 1, eps 0.1, flipped: R+T 0.917 / 0.951 / 0.13 (section 12). R+T still beats the GBM on the flipped
test, because the GBM uses the pedestrian. But R is a degenerate "near the junction" rule (event P ~0.78, FA/min
~0.5), not the true rule.

**Why: the search never generates the true rule.**
- Audit, rho 0.9: eps 0: H1 is a candidate, kept, rank 1. eps 0.1 and 0.2: H1 (all three windows) is **not a
  candidate**. The pool (9423 candidates, 555 kept) contains `must_yield & near & <pedestrian atom>` instead. With
  interventions, 549 of the 555 kept rules use a banned pedestrian atom, so only 5 "near only" rules remain. Precise R
  finds 0 rules with val P >= 0.9, and the fallback R is near-only.
- Audit, rho 1: H1 is a candidate at eps 0.1 / 0.2 (not kept in the audit run, which has no interventions).
- Likely mechanism (section 1 of `notes_search_pruning.md`): strict dominance removed the crowding at rho 1 *because*
  the pedestrian conjunctions had zero train false positives, so FP(g) ⊆ FP(r) held trivially and nested variants
  were pruned. At rho 0.9 the pedestrian also appears without the cause (P(D | not C) = 0.1). The pedestrian children
  have a few false positives, often different ones, so far fewer of them are dominated. The crowding of section 1
  returns and pushes `near & must_yield` out of the 150 children. To be confirmed with `--pr_trace` (command below).
- Consequence for the method: banning after the search comes too late. If the true rule is not generated, no
  selection or intervention can recover it.

**Proposed fix: use the interventions before the search.** The entity mode (section 17) decides "the distractor is
not a cause" from the pairs alone (informative pairs, brakes unchanged). It does not need any rule. So the describing
atoms can be removed from the atom set *before* the beam search. Then no child slot goes to the distractor, and the
search has no crowding. This is general (no head-specific knowledge): the agent is named by the intervention, the
atoms are found by re-reading.

Pending: trace run on rho 0.9 eps 0.1 (where is P1 = `must_yield & near` lost?).

### Audit, all settings (`sumo_conf2_{100,90}/sync/20261210-002735_conf_noise_audit`, a rerun identical to 20261209-2330xx)

No interventions. The train / val pool is the same for the independent and the flipped run. Ranking by val recall x
event precision, paired bootstrap over val videos.

| rho / eps | candidates / kept | H1 (true) candidate / kept | H3 (near & ped) | Rashomon members | group best (R x P) |
|---|---|---|---|---|---|
| 1 / 0 | 5305 / 241 | yes / yes, rank 1 | not a candidate | 3 (all H1 windows) | H1 [0-5) 1.00 |
| 1 / 0.1 | 6866 / 336 | yes / [0-20) kept | candidate, outside Rashomon | 2 | H1 [0-20) 0.86 = 0.90 x 0.95 |
| 1 / 0.2 | 7289 / 353 | yes / [0-20) kept | candidate, outside | 12 | H1 [0-20) 0.73 = 0.80 x 0.91 |
| 0.9 / 0 | 4458 / 235 | yes / yes, rank 1 | not a candidate | 3 (all H1) | H1 [0-5) 1.00 |
| 0.9 / 0.1 | 9423 / 555 | **no** | not a candidate | 4 | near only 0.71 |
| 0.9 / 0.2 | 9495 / 566 | **no** | not a candidate | 4 | near only 0.71 |

- **Wherever the true rule is in the pool, the observational stage already does the job.** At rho 1, eps 0.1 / 0.2, the
  Rashomon set's best rule is the true rule, and the single-atom shortcut H3 is outside it: recall 124/177 = 0.70
  at precision 1.00 is significantly below the true rule's 0.86. So the simple shortcut is eliminable without
  interventions. The interventions in section 12 were needed for the *later* stages (compression and m-of-n rules
  mixing cause and pedestrian), not for this choice.
- **At rho 0.9, eps > 0, stage 1 fails.** The true rule is missing, and so is H3. The pool holds 3-literal
  `must_yield & near & <pedestrian atom>` rules instead. So the best observational answer is "near only", and
  neither the audit nor interventions can recover the true rule. Next: the trace (section 18) and a search fix.

### Results of the entity sweep (2026-12-10): `sumo_conf2_100/sync/20261210-*_conf_noise_ent<k><scope>s<seed>`

Setup: rho 1, eps 0.1, strict dominance, `--pr_int sumo_conf2_100_do --pr_int_mode entity --pr_int_brakes_first True
--pr_r_mode precise --pr_hp_prec 0.9`. k = 1 runs use `--pr_int_min_inf 1`. Flipped test, FA budget 0.25,
R + timing **P / R / FA/min** (note: section 16 lists R / P / FA). GBM (val threshold): 0.791 / 0.917 / 0.66.

| k | atom (s0 / s1 / s2) | stem (s0 / s1 / s2) | group (s0 / s1 / s2) |
|---|---|---|---|
| 1 | 0.828/0.917/0.51 · 0.875/0.917/0.35 · 0.885/0.917/0.32 | 0.895/0.917/0.29 · **0.951/0.917/0.13** · **same** | **0.951 / 0.917 / 0.13** (all seeds) |
| 2 | 0.870/0.917/0.37 · 0.880/0.917/0.34 · 0.865/0.917/0.38 | **0.951/0.917/0.13** (all seeds) | **0.951 / 0.917 / 0.13** (all seeds) |
| 5 | 0.911/0.917/0.24 · 0.861/0.917/0.40 · 0.870/0.917/0.37 | **0.951/0.917/0.13** (all seeds) | **0.951 / 0.917 / 0.13** (all seeds) |

Independent test, same pattern: stem k >= 2 and group = 0.944 / 0.908 / 0.13 (GBM 0.795 / 0.916 / 0.58).

- **Group scope: 1 pair with a brake suffices**, on all seeds, for the same result as k = 10 with the family
  mode (section 12). **Stem scope: 2 pairs** (k = 1 fails on 1 seed of 3). Family mode at k <= 5: 0.824 / 0.917 /
  0.53 (no ban at all).
- Every verdict is "no cause"; no informative pair changed its brakes. Banned atoms: atom 967-2138, stem
  1867-3036, group 3276.
- In every run, R's first rule is the true rule `must_yield & near [0-20)`. The scopes differ only in the
  **pedestrian rules that leak into R** next to it:
  - Atom scope: cut or window variants that the k pairs never realised. For example
    `ped.largest:closing>8.8@[40-80) & a_req_stop>=1.1` and `ped.largest:latm<7.6 & near` (val P 1.00, 14-51
    onsets each) give 3-4 extra rules.
  - Stem k = 1, s0: `ped.any:latm<11 & near` and `ped.any:lateral_steady & ...`. One pair did not move these
    families.
  - Stem k >= 2 and group: R = the true rule + `AV-Mov & a_req_stop>=2.9 & near` (no pedestrian).
- Read: the deterministic description of the entity is right, but one re-read only covers the atoms the entity
  *actually changed in those pairs*. Generalising from atom to family (stem) closes the gap with 2 pairs. Group
  closes it with 1, but it is unsafe when the cause has the same class as the distractor (toy, above).
- **Default for the paper: stem scope, k = 2 pairs with brakes.** Group only as an ablation, with the same-class
  caveat. Still open: rho 0.9 (the true rule is not in the pool, section 18). Interventions after the search
  cannot fix that.

### Trace, rho 0.9, eps 0.1, strict dominance (`sumo_conf2_90/sync/20261210-003805_trace_lead`): crowding confirmed

| rule | train P (on) | search | undominated children / P1's rank among them |
|---|---|---|---|
| P1 `must_yield & near [0-5)` | 0.96 (931) | parent "near [0-5)" in beam; child rank 1204 / 2216 | **675**, rank 411 -> not among the 150 |
| P2 same, [0-20) | 0.94 (931) | child rank 1441 / 2353 | **1081**, rank 618 |
| P5 shortcut `near & ped.any:hw<6.3` | 0.96 (711) | child rank 1002 / 2353 | 1081, rank 449 (not chosen either) |

At rho 1 (eps 0.1): 40 undominated children, P1 rank 16, chosen (`notes_search_pruning.md`). The mechanism of
section 18 holds. At rho 0.9 the pedestrian children have a few false positives, scattered over different
negatives, so strict dominance (FP(g) ⊆ FP(r)) removes far fewer: 675 instead of 40 survive. `must_yield` alone is
no beam root (rank 1986 / 2387, lb 0.11), so "near" is the only path to the true rule.

Candidate fixes (observational; to compare with traces):
1. Relaxed dominance (`--pr_child_dominate 0.95`, onsets + bound): at rho 1 it left 9 children.
2. Strict dominance + at most 1 child per atom family (`--pr_child_family 1`): fewer cut / window copies.
3. Strict dominance + `--pr_children 700` (> 675): a test of whether the budget alone is the problem (slow).

**Defaults since 2026-12-10:** `--pr_int_mode entity`, `--pr_int_ban_scope stem`, `--pr_int_brakes_first True`
(only active with `--pr_int <do dataset>`). Older runs passed `--pr_int_mode family` explicitly, so they reproduce.

### How many clusters do the children form? (diagnosis code, 2026-12-10)

Discussion: cluster the children by the onsets they cover and give every cluster slots, so that ~675 pedestrian
variants cannot crowd out the true rule. Open questions from the user:
- Is the true rule guaranteed to span clusters? No. In multi-cause heads each true rule covers its own cluster.
- Is every spanning rule true? No. Proxies of the outcome span all causes.
- Are the rules outside a cluster's quota worthless? No. They are competing explanations, maybe the true rule.
  Hence the proposal: separate *evaluate* (every undominated child becomes a candidate) from *expand* (a few
  parents per cluster).

First step, agreed: **count the clusters** before designing the quota. `--pr_trace` now writes, for every beam
parent of a traced rule, a table of its undominated children (and those with train P >= 0.9) clustered by train
onsets. Three methods, from strict to loose:
- contain: `cluster_rules` (seed = the widest, members have >= t of their onsets inside it);
- jaccard: the same seeds, Jaccard >= t;
- link: connected components of Jaccard >= t.

Each at t = 0.95 / 0.9 / 0.8 / 0.6, with: the number of clusters, the singletons, the 3 largest (seed rule), and the
traced rule's cluster (size, seed or member, rank in it). Code: `child_clusters` in `prim_rules.py`.

Pending: run on sumo_conf2_90 eps 0.1 (P1 / P2 under "near") and on sumo_conf2_100 for comparison.

### The three search fixes, traced (rho 0.9, eps 0.1; `sumo_conf2_90/sync/20261210-0942..0950_trace_lead`)

| fix | undominated children of "near [0-5)" | P1 rank among them | P1 candidate / kept | candidates / kept pool | search s |
|---|---|---|---|---|---|
| strict (before) | 675 | 411, not chosen | no / no | 9423 / 555 | - |
| relaxed `--pr_child_dominate 0.95` | **58** | 53, chosen | yes / **yes** | 3127 / 315 | 65 |
| strict + `--pr_child_family 1` | 675 | 411, chosen (family cap) | yes / **yes** | 6287 / 538 | 96 |
| strict + `--pr_children 700` | 675 | 411, chosen | yes / **yes** | 14228 / 1238 | 103 |

- **All three put the true rule into the pool, and it is kept.** P2 ([0-20)) is kept under relaxed. Under the
  others it is pruned as a near copy of `must_yield & near [0-20) & AV-Mov` (same val P 0.93).
- 700 children costs little here (search 103 s vs 96 s), but the pool doubles (1238 kept).
- The shortcut P5 becomes a candidate too, and is pruned as a near copy of `must_yield & near & ped...` (higher
  bound). The near-copy pruning prefers the conjunction with the cause.
- Pending: the end-to-end runs (entity interventions k 2, precise R) per fix on rho 0.9, eps 0.1-0.3, and the lead
  scene regression check (`main_budgets.sh` variants `domSf1`, `domS700`; relaxed `dom` passed on 2026-12-09).

### Cluster counts of the children (results 2026-12-10)

Runs: `sumo_conf2_90/sync/20261210-102905_trace_lead`, `sumo_conf2_100/sync/20261210-103157_trace_lead` (eps 0.1,
strict dominance). Parent "near [0-5)". Numbers are clusters (the true rule's cluster).

| children | method | t 0.95 | 0.9 | 0.8 | 0.6 |
|---|---|---|---|---|---|
| rho 0.9, all undominated (675) | contain | 1 | 1 | 1 | 1 (seed: `near & dist_junction>=13`, P 0.72) |
| | jaccard | 276 | 253 | 215 | 131 |
| | link | 275 | 253 | 198 | 79 (one of size 409) |
| rho 0.9, train P >= 0.9 (634) | contain | **2** | 12 | **2** | **1** |
| | jaccard | 246 | 227 | 191 (true rule a singleton) | 116 |
| | link | 245 | 227 | 175 | 66 |
| rho 1, all undominated (40) | jaccard | 23 | 19 | 18 | 10 |
| rho 1, train P >= 0.9 (16) | contain / jaccard | 2 | 1-2 | 1-2 | 1 (seed: true rule) |

The precise children of rho 0.9 under containment:
- t 0.95: **2 clusters = the two competing explanations**. 609 children seeded by `near & ped.any:h>0.01` (a
  pedestrian in view, 710 onsets, P 0.97: the shortcut H3), and 25 children seeded by the true rule
  `near & must_yield` (931, P 0.96).
- t 0.8 / 0.6: the true rule is the seed of one cluster with 632 / 634 of the 634 children. Almost every
  pedestrian child has >= 80% of its onsets inside the true rule's.

Reading:
- **Jaccard and linkage give no compression** (634 -> 116-246 clusters). The pedestrian children are nested sets
  of very different sizes (65-400 onsets), and nested sets of different size have a low Jaccard. A quota per
  Jaccard cluster would cost hundreds of slots.
- **Containment among precise children gives 1-2 clusters** (12 at 0.9: the greedy seeding is not monotone in
  t). The seeds are exactly the candidate explanations: the true rule and the widest pedestrian rule. In the user's
  terms, the true rule "spans" the pedestrian clusters: it contains their onsets.
- So a cheap search fix: per parent, reserve one slot for each containment seed among the precise children (here
  1-2 slots), and keep the bound ranking for the rest. It cannot crowd: the number of seeds is small. It differs
  from the coverage slots (cc50) that regressed on the lead scene: cc50 took 50 slots for the widest children at
  bound >= 0.6.
- Caveat: the precision floor. At eps 0.3 the true rule's train P is 0.86 < 0.9. A floor relative to the parent
  (e.g. the parent's precision + a margin, or a significance test against the parent) would be more robust.

### Cluster-seed slots (`--pr_child_seeds k`), code 2026-12-10

Per beam parent, after strict dominance:
1. Take the precise children: Wilson bound >= the parent's train precision + `--pr_child_seed_gain` (0.1). This is
   relative to the parent, so eps 0.3 (true rule P 0.86, parent 0.72) still qualifies.
2. Cluster them by containment (`cluster_rules`, `--pr_child_seed_t` 0.95).
3. Each cluster's seed (the widest, then the bound) gets a reserved slot, for at most k clusters, the largest first.
4. The remaining slots go by the bound as before. Total slots stay `--pr_children`.

The log line per depth reports the seeds and how many of them would not have made the top by the bound. Off by
default (0). Smoke test (toy, 5 children): depth 2 reserved 23 seeds, 11 of them new; depth 3: 0 (parents already
precise). The lead-scene variant is `domSs` in `main_budgets.sh` (strict + 10 seeds). Results pending.

#### Trace results (rho 0.9, strict + `--pr_child_seeds 10`; `sumo_conf2_90/sync/20261210-112518_trace_lead` eps 0.1, `-112907_trace_lead` eps 0.3)

| eps | P1 rank among undominated | P1 seed? / candidate / kept | P5 shortcut | candidates / kept | search s |
|---|---|---|---|---|---|
| 0.1 | 411 / 675 | **seed / yes / yes** | seed, pruned as near copy of `must_yield & near & ped.any:hw` | 8321 / 584 | 96 |
| 0.3 | **633 / 675** (near the bottom) | **seed / yes / yes** (P2 kept too) | seed, kept | 9922 / 714 | 103 |

- The true rule is a cluster seed at both noise levels. This holds even at eps 0.3, where 632 children rank above it
  by the bound. The shortcut "near & pedestrian headway" is the other seed: both competing explanations reach the
  pool, as intended. At eps 0.3 both are kept for the audit / interventions.
- Search time does not change (96-103 s, as strict alone); the pool grows a little (555 -> 584 kept at eps 0.1).
- Pending: end-to-end (`seed90`), and the lead scene (`domSs`, on the machine with the full `sumo_lead_l0` split:
  felis has no `step_dataset_output/atoms/split.json` for it, so test had 0 videos).

## 19. Disagreement diagnosis: when to spend an intervention (code 2026-12-10, diagnosis only)

Discussion with the user: competing explanations may cover similar amounts of data but mean different things. They
may be two valid routes (殊途同归) or a true rule and a shortcut that the data cannot tell apart (真假难分). Spend an
intervention only where the val data are inconclusive or inconsistent.

Implementation: part of `--pr_audit`, which reports it in the section "Disagreement diagnosis".

**Pairs.**
- Per competing group: the group's best rule vs the best rule of each other semantic signature (a set of atom
  stems), up to `--pr_audit_reps` 10.
- Every true reference vs every other reference of `--pr_audit_ref`. These are computed even when they are not
  candidates.

**Measurements per pair A / B.**
- Val episodes where only A alarms, where only B alarms, and where both alarm (event counts, precision).
- The same on the train rows (frames, weighted precision).
- A video bootstrap of the verdict.

**Cases.** An exclusive region "holds" at precision >= `--pr_min_prec` with >= `--pr_audit_support` episodes:

| case | condition | action |
|---|---|---|
| 1 indistinguishable | neither alarms alone | intervene |
| 1b nested | one never alarms alone; the other holds alone: the narrower one is not refuted | intervene |
| 2 refuted | one alone is imprecise, the other alone is precise | eliminate without intervention |
| 3 complementary | both precise alone | keep both (OR) |
| 0 neither alone | both imprecise alone | no decision |
| 4 unstable | val says 2 / 3, but train or the bootstrap (< 1 - alpha agreement) disagree | intervene |
| R refinement | one rule's stems contain the other's (it only adds conditions) | not competing, no intervention |
| synonyms | A and B differ only in one and the same group | merge, no intervention |

The intervention targets are the agent groups among the stems in which A and B differ (do(ped), ...).

**Expected (to check on the server).**
- rho 0.9: true vs pedestrian is case 2 (pedestrian refuted: it alarms alone without stops), so no intervention.
- rho 1, eps 0: case 1 -> do(ped).
- rho 1, eps 0.3: the pedestrian alone covers the hidden-stop brakes, so 1b or 4. If it comes out as a stable 2
  against the true rule instead, that is the blind spot (horse version B).

Smoke test (toy): 18 pairs, 5 intervention requests. Refinement pairs (`veh.any:Brake` vs `veh.any:Brake & ped...`)
are labelled R. Known rough edge: selector variants (`veh.any:` vs `veh.centre:`) count as different stems.

### 18b. End-to-end with the search fixes (rho 0.9; entity interventions k 2, precise R hp 0.9), 2026-12-10

Runs: `sumo_conf2_90/sync/20261210-{120604_conf_noise_fixdom, 121536_..._fixdomSf1, 122552_..._fixdomS700,
121236_conf_noise_seed}`. Flipped test @ FA budget 0.25, R + timing P / R / FA/min (GBM val threshold in the last
column).

| eps | strict only (sec. 18) | relaxed 0.95 | strict + family 1 | strict + 700 | strict + seeds 10 | GBM |
|---|---|---|---|---|---|---|
| 0.1 | 0.838 / 0.923 / 0.48 | **0.969 / 0.917 / 0.08** | 0.876 / 0.923 / 0.35 | **0.969 / 0.917 / 0.08** | **0.969 / 0.917 / 0.08** | 0.787 / 0.923 / 0.67 |
| 0.2 | 0.820 / 0.815 / 0.48 | **0.944 / 0.810 / 0.13** | 0.846 / 0.815 / 0.40 | 0.944 / 0.798 / 0.13 | **0.944 / 0.810 / 0.13** | 0.779 / 0.780 / 0.61 |
| 0.3 | 0.707 / 0.417 / 0.54 | 0.922 / 0.423 / 0.10 | 0.711 / 0.411 / 0.45 | 0.887 / 0.423 / 0.14 | 0.778 / **0.083** / 0.06 | 0.615 / 0.339 / 0.59 |

Precise R per run:
- eps 0.1 / 0.2: relaxed, 700 and seeds give R = the true rule (`must_yield & near`, a window variant, or one
  harmless extra bk literal). Family 1 adds non-pedestrian rules (`ego:speed>0.2 & a_req_stop<3.9 & near`, 61
  onsets), which give more false alarms.
- **No pedestrian rule in any R.** The entity interventions (2 pairs) banned 2218 pedestrian atoms in every run.
- eps 0.3: the true rule's val precision is 0.89 < `--pr_hp_prec` 0.9, so precise R cannot take it. It falls back to
  narrower variants: relaxed / 700 `must_yield & dist_junction<49 & near` (75 onsets); seeds only a 10-onset
  variant, hence recall 0.08. This is a limit of the fixed hp threshold, not of the search. The true rule's own
  ceiling at eps 0.3 is low anyway: flipped 0.89 / 0.70 / 0.22 (H1).

Reading:
- With the true rule in the pool, rho 0.9 now works like rho 1: at eps 0.1 the flipped false-alarm rate is 0.08
  vs 0.67 for the GBM, at the same recall.
- Relaxed, 700 and seeds are equivalent at eps <= 0.2. Family 1 is worse.
- Open: at eps 0.3 hp 0.9 is too strict. Candidates: a val-chosen hp, or hp relative to the best rule's precision.
- Still pending: the lead-scene regression for domSf1 / domS700 / domSs (needs the machine with the full
  sumo_lead_l0 split).

rho 1 with seeds (`sumo_conf2_100/sync/20261210-121236_conf_noise_seed`), flipped @0.25, P / R / FA/min (GBM):
- eps 0.1: 0.951 / 0.917 / 0.13 (0.791 / 0.917 / 0.66);
- eps 0.2: 0.926 / 0.815 / 0.18 (0.770 / 0.815 / 0.66);
- eps 0.3: 0.923 / 0.643 / 0.14 (0.607 / 0.387 / 0.67).

At eps 0.1 this is identical to entity k 2 without seeds (sec. 17), so the seeds cost nothing at rho 1. In every run
R = the true rule (or a variant) + at most one small non-pedestrian rule.

### 18c. Lead-scene regression check for the seeds (`sumo_lead_l0/sync/20261210-121937_main_budgets`, run on gallus)

R + timing P / R / FA/min at val thresholds. dom = relaxed 0.95, domS = strict (both 2026-12-09), domSs = strict +
seeds 10.

| min lead / budget | dom | domS | **domSs** | GBM (val thr.) |
|---|---|---|---|---|
| ml0 / 0.25 | 0.940 / 0.926 / 0.27 | 0.921 / 0.935 / 0.36 | 0.925 / **0.948** / 0.34 | 0.958 / 0.765 / 0.15 |
| ml0 / 0.5 | 0.914 / 0.952 / 0.40 | 0.900 / 0.965 / 0.48 | 0.895 / 0.957 / 0.50 | 0.870 / 0.957 / 0.67 |
| ml0 / 1 | 0.873 / 0.978 / 0.63 | 0.845 / 0.970 / 0.78 | 0.886 / 0.970 / **0.55** | 0.793 / 0.996 / 1.15 |
| ml5 / 0.25 | 0.929 / 0.787 / 0.27 | 0.927 / 0.778 / 0.27 | 0.906 / 0.791 / 0.36 | 0.949 / 0.713 / 0.17 |
| ml5 / 0.5 | 0.861 / 0.926 / 0.67 | 0.859 / 0.891 / 0.65 | 0.877 / 0.861 / 0.54 | 0.861 / 0.926 / 0.67 |
| ml5 / 1 | 0.817 / 0.965 / 0.96 | 0.820 / 0.913 / 0.88 | 0.846 / 0.887 / 0.71 | 0.773 / 0.991 / 1.28 |

- **No regression against strict.** At 0.25 the seeds match or beat it (ml0 recall 0.948). At ml5 0.5 / 1 the
  seeds have lower recall (0.861 / 0.887 vs 0.891 / 0.913), but also lower FA (0.54 / 0.71 vs 0.65 / 0.88). The
  test FA often exceeds the budget for every variant (val -> test shift of the threshold).
- Relaxed has the best ml5 recall at 0.5 / 1, at a higher FA.
- domSf1 / domS700 on the lead scene were not run (the felis runs failed: no full split there). They are not needed:
  on conf2 they are no better than the seeds (family 1 is worse).
- Proposal: strict + seeds as the search default (comes with a statement: every containment cluster of precise
  children gets a representative). Relaxed stays as an ablation.

**Defaults since 2026-12-10 (agreed with the user):**
- `--pr_child_dominate 1 --pr_child_dom_mode strict --pr_child_seeds 10`: strict dominance + cluster seeds.
- To reproduce older runs, pass `--pr_child_dominate 0 --pr_child_seeds 0`. This is the new `main_budgets.sh`
  variant `nodom`.
- `main_budgets.sh` variants `dom` / `domS` / `domSf1` / `domS700` now pass `--pr_child_seeds 0` (and `dom` passes
  `--pr_child_dom_mode relaxed`), so they keep their meaning.

Lead scene, domSf1 / domS700 (`sumo_lead_l0/sync/20261210-124042_main_budgets`), R + timing P / R / FA/min:

| min lead / budget | domSf1 | domS700 | domSs (default) |
|---|---|---|---|
| ml0 / 0.25 | 0.927 / 0.874 / 0.31 | 0.922 / 0.952 / 0.36 | 0.925 / 0.948 / 0.34 |
| ml0 / 0.5 | 0.886 / 0.904 / 0.52 | 0.826 / 0.965 / **0.90** | 0.895 / 0.957 / 0.50 |
| ml0 / 1 | 0.882 / 0.904 / 0.54 | 0.820 / 0.970 / 0.94 | 0.886 / 0.970 / 0.55 |
| ml5 / 0.25 | 0.900 / 0.774 / 0.38 | 0.904 / **0.857** / 0.40 | 0.906 / 0.791 / 0.36 |
| ml5 / 0.5 | 0.822 / 0.865 / 0.82 | 0.864 / 0.930 / 0.65 | 0.877 / 0.861 / 0.54 |
| ml5 / 1 | 0.799 / 0.865 / 0.96 | 0.841 / 0.943 / 0.78 | 0.846 / 0.887 / 0.71 |

- The family cap regresses: ml0 recall 0.87-0.90. That confirms it is not the choice.
- 700 children: best ml5 recall (0.857 at 0.25, but at FA 0.40), and ml0 at 0.5 / 1 doubles the FA (0.90 vs 0.50).
  More candidates means more compression choices, and val picked looser targets (0.5 / 0.45).
- The seeds stay the balanced default. The ml5 recall gap at loose budgets (0.861 / 0.887 vs 0.93 / 0.94) is the
  known lead-ml5 weakness, not caused by the seeds (strict alone: 0.891 / 0.913).

### 19a. First results of the disagreement diagnosis (2026-12-10)

Runs: `sumo_conf2_100/sync/20261210-124042_conf_noise_dis`, `sumo_conf2_90/sync/20261210-124043_conf_noise_dis`
(strict + seeds, no interventions). The clean comparison is the pair with the **same window**: H1
`must_yield & near [0-5)` vs H3 `near [0-5) & ped.count>=1`.

| rho / eps | val: H1 alone tp/fp | ped alone tp/fp | both | case | expected | ok? |
|---|---|---|---|---|---|---|
| 1 / 0 | 58/0 | 0/0 | 124/0 | 1b nested -> do(ped) | intervene | yes |
| 1 / 0.1 | 51/8 | **12/0** | 112/0 | **3 complementary -> keep both (OR)** | intervene (horse B) | **no** |
| 1 / 0.3 | 43/18 | 32/0 | 92/0 | 4 unstable (train: H1 refuted) -> do(ped) | intervene | yes |
| 0.9 / 0 | 72/0 | 0/4 | 110/0 | 4 unstable (train support too small) -> do(ped) | ped refuted, no intervention | too cautious |
| 0.9 / 0.1 | 63/8 | 10/4 | 100/0 | 4 unstable (bootstrap 0.57) -> do(ped) | ped refuted | too cautious |
| 0.9 / 0.3 | 54/17 | 29/3 | 81/1 | 4 unstable (train: H1 refuted) -> do(ped) | ? | safe |

Good: **the true rule is never eliminated.** Where the train data alone would refute it (eps 0.3: horse version B),
val disagrees, and the case becomes "unstable -> intervene".

Three problems:
1. **Frame-level exclusive regions break across windows.** For example H1 [5-10) vs H3 [0-5): "both" is 0/0. The
   two never alarm on the same frame because their windows are shifted, so every event counts as "A only" and
   "B only", and the verdict "3 complementary" is an artifact. Fix: compare per event (onset detected by A only /
   B only / both; false episodes of A that no B alarm overlaps, and vice versa).
2. **"Complementary" is too easily granted: the blind spot.** At rho 1, eps 0.1, the pedestrian alone is right 12
   times: these are stops whose sign was missed, with the pedestrian present. 124 of its 136 true events are
   shared with H1. Its "independent" evidence is thin, and it is exactly the perception-noise residue. Proposal:
   case 3 needs independent support. B's exclusive true events must be a substantial share of all of its true
   events (e.g. >= 30%) and >= support. Otherwise "B rests on co-occurrence with A" -> intervene.
3. **Train support counted in rows (>= 20) vs val in episodes (>= 3).** At rho 0.9, eps 0 the pedestrian alone has
   0 / 4 on val (refuted), but only 12 negative train rows, so train says "no evidence" and the case becomes
   "unstable". Fix: count train evidence per onset / episode as well, or let "no train evidence" not overrule a
   clear val verdict.

**Fixes for the three problems (code 2026-12-10):**
1. Comparison per event (`pair_events`):
   - onsets detected by A only / B only / both (detection as in `event_counts`);
   - false episodes of A with no B alarm within the 2 s lead (A only), and vice versa; shared false episodes go to
     "both".
2. New case **5 co-occurrence**: both hold alone, but one has < `--pr_audit_indep` (0.3) of its detected onsets on
   its own. It rests on co-occurrence with the other, so intervene. Expected: rho 1, eps 0.1 (pedestrian 12 alone
   vs 112 shared) -> 5.
3. A train verdict only vetoes the val verdict when it is itself decided (case 2 / 3). "Too little train evidence"
   no longer makes a pair unstable. Expected: rho 0.9, eps 0 -> 2 (pedestrian refuted, no intervention).

Smoke test passed. Rerun pending (same command, tag `_dis2`).

### 19b. Rerun with the fixes (`sumo_conf2_{100,90}/sync/20261210-131613_conf_noise_dis2`)

Per event, so every window variant of H1 vs every pedestrian rule gives the same counts (problem 1 solved).
Val counts are detected onsets / false episodes:

| rho / eps | H1 alone | ped alone | both | case | expected | ok? |
|---|---|---|---|---|---|---|
| 1 / 0 | 53/0 | 0/0 | 124/0 | 1b nested -> do(ped) | intervene | yes |
| 1 / 0.1 | 47/8 | 12/0 | 112/0 | **5 co-occurrence** -> do(ped) | intervene | **yes (blind spot fixed)** |
| 1 / 0.3 | 39/18 | 32/0 | 92/0 | 4 unstable (bootstrap 0.59) -> do(ped) | intervene | yes |
| 0.9 / 0 | 67/0 | **0/4** | 110/0 | 4 unstable (bootstrap 0.78; train "3 complementary") | ped refuted, no intervention | **no** |
| 0.9 / 0.1 | 59/8 | 10/4 (0.71) | 100/0 | 5 co-occurrence (B rests) -> do(ped) | refuted or intervene | acceptable |
| 0.9 / 0.3 | 50/17 | 29/3 | 81/1 | 5 co-occurrence -> do(ped) | intervene | yes |

Still open at rho 0.9, eps 0. The pedestrian alone is 0 / 4 on val: if its precision were >= 0.7, P(0 of 4) =
0.3^4 = 0.008, which is significant. But:
- (a) the bootstrap often draws fewer than 3 of the 4 episodes and calls it "nested";
- (b) the train check is still per frame: window shifts make it say "complementary".

Next fix:
- binomial tests for the sides: "fails" = significantly below `--pr_min_prec`; "holds" = point >= `--pr_min_prec` and
  not significantly below; otherwise "unclear";
- the bootstrap is used only for "holds" verdicts;
- drop the frame-level train veto, or make it per event.

**Fix (code 2026-12-10):**
- A side "fails" if its precision is significantly below `--pr_min_prec`: binomial, P(X <= tp | n, 0.7) <
  `--pr_audit_alpha`. A failing side refutes the rule (case 2) even with few episodes (0 / 3 suffices).
- Otherwise a side is "holds" (point >= 0.7, n >= support), "unclear" (-> 4 unstable), or None (n < support:
  negligible).
- The bootstrap checks only "complementary".
- The train rows are reported, with no veto.

Applied to the 19b counts (by hand), this gives the expected verdicts: rho 0.9 eps 0 -> 2 (pedestrian refuted,
0 / 4: p = 0.008); rho 1 eps 0.3 -> 4 (H1 alone 39 / 18, 0.68: unclear); the rest as before. Rerun pending (`_dis3`).

### 19c. Binomial sides: all reference verdicts as expected (`sumo_conf2_{100,90}/sync/20261210-140829_conf_noise_dis3`)

H1 (true) vs pedestrian shortcut, per event on val (the same for every window variant):

| rho / eps | H1 alone | pedestrian alone | both | verdict | ok? |
|---|---|---|---|---|---|
| 1 / 0 | 53/0 | 0/0 | 124/0 | 1b nested -> do(ped) | yes |
| 1 / 0.1 | 47/8 | 12/0 | 112/0 | 5 co-occurrence -> do(ped) | yes |
| 1 / 0.3 | 39/18 (0.68) | 32/0 | 92/0 | 4 unstable (H1 alone unclear) -> do(ped) | yes |
| 0.9 / 0 | 67/0 | 0/4 | 110/0 | **2 refuted: pedestrian, no intervention** | yes |
| 0.9 / 0.1 | 59/8 | 10/4 (0.71) | 100/0 | 5 co-occurrence -> do(ped) | yes (cautious) |
| 0.9 / 0.3 | 50/17 | 29/3 | 81/1 | 5 co-occurrence -> do(ped) | yes |

- The true rule is never refuted. Interventions are requested exactly where the observational data are
  inconclusive. rho 0.9, eps 0 is decided without one.
- Group pairs (the group's best vs other signatures). Example: rho 0.9, eps 0.
  - Wide pedestrian rules that alarm alone are refuted observationally (`ped.any:closing>8.8` alone 0 / 12,
    `ped.any:off<0.2` 0 / 18).
  - Narrow `near & <ped atom>` rules lie inside H1's events: alone 0 / 1-2, not significant, so "1b nested" ->
    do(ped).
  - `near & ego:speed<0.2` is nested too, but no agent class differs ("needs another kind of intervention").
- **All requests in a setting share one target (ped).** One entity intervention (2 informative do-pairs, sec. 17)
  answers all of them. The intervention cost is per target agent class, not per pair. Report it this way: number
  of targets x pairs per target.
- Next: connect step 2 to step 3. Run the entity intervention only for the requested targets, and record the
  budget used. Compare with "always intervene": the same R with fewer pairs?

## 20. Step 2 -> step 3: interventions on request (`--pr_int_on_request True`, code 2026-12-10)

- The audit (with the disagreement analysis) now runs **before** the interventions. It sees the observational kept
  pool. With `--pr_int` + `--pr_int_on_request True`, the audit runs even without `--pr_audit`.
- The requests are pooled by target agent class. The do-pairs of `--pr_int` intervene on `--pr_int_class` (default
  ped). The entity intervention runs only if that class is requested; otherwise it is skipped with budget 0.
- The report section "Interventions on request" gives the requesting pairs, the targets, and the budget (targets
  x pairs). The JSON key is `int_request`.
- Note: the audit numbers now describe the pool before the interventions (before, it ran after them).
- Smoke test (toy): `--pr_int_class pw` -> not requested, skipped; `veh` -> requested, runs with 2 pairs.

Expected on conf2: rho 0.9, eps 0 -> skipped (pedestrian refuted observationally), the same R as with interventions;
every other setting -> do(ped) with 2 pairs. Pending runs: tags `_req` (on request) and `_always`.

### 20a. Every explanation against every other (code 2026-12-10)

The user's point: in practice the true rule is unknown. The reference pairs (true vs shortcut) only *check* the
verdict logic on the benchmark. The method has to rely on the within-group pairs. Before, those were the group's
best vs other signatures. But the best (by val score) may itself be the shortcut, so the true rule might never be
compared.

Now:
- **Explanation = class signature.** The stems of a rule, with every agent stem replaced by its agent class. All
  `near & <pedestrian atom>` variants are one explanation, "near & pedestrian". Interventions act on agent classes
  too.
- Per group: the best rule per class signature, for the `--pr_audit_reps` (12) best signatures. **All pairs** among
  them, A = the higher val score.
- Toy smoke test: 5 explanation pairs instead of 15 best-vs-stem pairs; the verdicts are as before.

Scope (user, 2026-12-10): only settings that can be re-simulated. Real data without re-simulation is set aside.
Results that hold across several simulator environments are a good outcome.

### 20b. First on-request run, still with the old pairs (best vs stem signatures): the gap shows (`..._conf_noise_req`, 20261210-143701)

Flipped test @0.25, R + T P / R / FA (GBM), with the requested budget:

| rho / eps | requests | budget | flipped R + T | GBM | R contains a pedestrian rule? |
|---|---|---|---|---|---|
| 1 / 0 | 4 of 10 -> do(ped) | 2 pairs | 1.000 / 0.994 / 0.00 | 1.000 / 1.000 / 0.00 | no |
| 1 / 0.1 | 2 of 10 -> do(ped) | 2 pairs | 0.951 / 0.917 / 0.13 | 0.791 / 0.917 / 0.66 | no |
| 1 / 0.3 | **0 -> skipped** | 0 | 0.740 / 0.661 / 0.62 | 0.607 / 0.387 / 0.67 | **yes** (`ped.largest:h>0.02 & near`) |
| 0.9 / 0 | 6 of 10 -> do(ped) | 2 pairs | 0.884 / 1.000 / 0.35 | 0.960 / 1.000 / 0.11 | no |
| 0.9 / 0.1 | **0 -> skipped** | 0 | 0.890 / 0.917 / 0.30 | 0.787 / 0.923 / 0.67 | **yes** (2 narrow ones) |
| 0.9 / 0.3 | **0 -> skipped** | 0 | 0.412 / 0.125 / 0.48 | 0.615 / 0.339 / 0.59 | **yes** |

Why the requests were missed:
- The old pairs compared only the group's best with other *stem* signatures (top 10). At rho 1, eps 0.3 the best is
  "near only". Every other rule refines it, so all pairs are "R refinement", and "must_yield & near" is never set
  against "near & pedestrian".
- At rho 0.9, eps 0.1 the best is the true rule, but the 10 signature slots go to its own refinements
  (`must_yield & near & ...`). No "near & pedestrian" rule is compared.

This is exactly the gap of 20a, and it shows that the reference pairs were hiding it. The class-signature all-pairs
code (20a) is meant to fix it. Rerun `_req` with it.

Also seen: at rho 0.9, eps 0 the analysis requested do(ped) (6 of 10). The old pairs held narrow nested pedestrian
refinements of the true rule, not the "near & pedestrian" explanation, which the reference pair had refuted. There R = the true rule
[5-10), yet flipped FA/min is 0.35 vs the GBM's 0.11. Not explained yet; check the timing corrector / threshold.

### 20c. On request vs always (`..._conf_noise_req2`, `..._conf_noise_always`, 20261210-1504 / -1517): identical results

Class-signature all pairs, entity interventions with k = 2, precise R (hp 0.9). Flipped @0.25, P / R / FA (GBM):

| rho / eps | requests (pairs) | budget | R + T (req2 = always) | GBM | R |
|---|---|---|---|---|---|
| 1 / 0 | 29 of 78 | 2 pairs | 1.000 / 0.994 / 0.00 | 1.000 / 1.000 / 0.00 | true rule |
| 1 / 0.1 | 19 of 78 | 2 | 0.951 / 0.917 / 0.13 | 0.791 / 0.917 / 0.66 | true rule + 1 small bk rule |
| 1 / 0.3 | 25 of 78 | 2 | 0.923 / 0.643 / 0.14 | 0.607 / 0.387 / 0.67 | true-rule variants |
| 0.9 / 0 | 26 of 64 | 2 | 0.884 / 1.000 / 0.35 | 0.960 / 1.000 / 0.11 | true rule |
| 0.9 / 0.1 | 31 of 75 | 2 | 0.969 / 0.917 / 0.08 | 0.787 / 0.923 / 0.67 | true rule |
| 0.9 / 0.3 | 37 of 75 | 2 | 0.778 / 0.083 / 0.06 | 0.615 / 0.339 / 0.59 | narrow true-rule variants (hp 0.9 too strict, A2) |

- **The gap of 20b is closed.** Without the reference rules, every setting that needs an intervention requests one.
  R + T is identical to "always intervene", and no pedestrian rule enters R.
- **But it requests one at rho 0.9, eps 0 too.** The reference pair true vs "near & pedestrian" is refuted there
  (0 / 4). The requests come from pairs of *minor* explanations:
  - narrow pedestrian rules nested inside the true rule (7-60 of 177 onsets: "1b nested");
  - "near" variants (P ~0.67 alone) vs narrow pedestrian / ego-speed rules ("4 unstable").

  These cannot change R.
- **Fix (code 2026-12-10, the user's original criterion "similar amount of data"):** only competitors are paired.
  An explanation competes if it detects >= `--pr_audit_min_share` (0.5) of the val onsets of the group's widest
  explanation. Expected: rho 0.9, eps 0 -> no request (the pedestrian explanation, 110 / 177, is refuted; the narrow
  ones drop out); rho 1, eps 0 -> request (pedestrian 124 / 177 nested). Rerun `_req3`.
- rho 0.9, eps 0: flipped FA/min 0.35 vs the GBM's 0.11 with R = the true rule (A4) is still unexplained.

### 20d. Competitors only (`..._conf_noise_req3`, 20261210-161518): interventions skipped where the data decide

Flipped @0.25, P / R / FA/min:

| rho / eps | requests | budget | on request (req3) | always | GBM |
|---|---|---|---|---|---|
| 1 / 0 | 23 of 67 -> do(ped) | 2 pairs | 1.000 / 0.994 / 0.00 | same | 1.000 / 1.000 / 0.00 |
| 1 / 0.1 | 19 of 78 -> do(ped) | 2 | 0.951 / 0.917 / 0.13 | same | 0.791 / 0.917 / 0.66 |
| 1 / 0.3 | 25 of 78 -> do(ped) | 2 | 0.923 / 0.643 / 0.14 | same | 0.607 / 0.387 / 0.67 |
| **0.9 / 0** | **0 of 12 -> none** | **0** | **1.000 / 0.994 / 0.00** | 0.884 / 1.000 / 0.35 | 0.960 / 1.000 / 0.11 |
| 0.9 / 0.1 | 23 of 64 -> do(ped) | 2 | 0.969 / 0.917 / 0.08 | same | 0.787 / 0.923 / 0.67 |
| 0.9 / 0.3 | 7 of 15 -> do(ped) | 2 | 0.778 / 0.083 / 0.06 | same | 0.615 / 0.339 / 0.59 |

- **The full step 2 -> 3 loop works without the true rule.**
  - Where the observational data decide (rho 0.9, eps 0: the pedestrian explanation is refuted), no intervention
    is spent: budget 0. R is the same true rule.
  - Everywhere else one do(ped) with 2 pairs; the result is identical to "always".
  - Total budget over the 6 settings: 10 pairs instead of 12.
- **A4 explained.** At rho 0.9, eps 0 R alone is perfect on the flipped test (1.000 / 1.000 / 0.00) in both runs. The
  0.35 FA/min of "always" comes from the timing corrector's val threshold at budget 0.25: with the pedestrian atoms
  banned, the corrector's score differs, and the val-chosen threshold (most val detections) over-alarms on test.
  Without the ban (req3) it stays at 0.00.
  - Side note: banning confounder atoms also from the corrector's features costs nothing on rho 1 but cost FA here.
    The ban is needed only for atoms that would otherwise re-introduce the shortcut. Keep it as is (safe), but
    report it.
- Still open: eps 0.3 recall at rho 0.9 (hp 0.9 too strict, A2).

### 20e. A2: the precision threshold of precise R chosen on val (`--pr_hp_select`, code 2026-12-10)

- Problem: at eps 0.3 the true rule's val event precision is 0.89, below the fixed `--pr_hp_prec 0.9`. Precise R
  keeps only narrow variants of the true rule: rho 0.9 flipped recall 0.08.
- Fix: `--pr_hp_select 0.9,0.85,0.8,0.75` builds the precise R (greedy cover + merge) once per hp and keeps the one
  with the highest **val recall x event precision**. Ties go to the higher hp, so precision comes first when recall
  does not gain. The candidates' val events are computed once; each hp re-runs only the cover and the merge.
- Off by default (empty: the fixed `--pr_hp_prec`); decide the default after the runs. The report shows every hp
  tried and the choice.
- Smoke test (toy): all hp give the same R; the tie goes to 0.95.
- Expected: eps 0.1 -> hp 0.9 (unchanged); eps 0.3 -> hp 0.85, R = the true rule, rho 0.9 recall ~0.66 instead of
  0.08 (H1's flipped ceiling 0.89 / 0.70 / 0.22).

### Speed (2026-12-10)

- Stage times of one conf2 run (rho 0.9, eps 0.1): extraction 11 s, **search 96 s**, compression / invention
  109 s, timing corrector 42 s, audit 9 s; total about 270 s.
- **Search cache (`--pr_search_cache True`, default).**
  - The candidates are stored under `<output root>/_search_cache/<sha1>.pkl`. The key is the train bits (positive
    and negative rows), the atom names, the atom families and the search flags.
  - Sweeps that change only downstream flags (interventions, audit, hp, compression targets) skip the search. An
    exp and its `_flip` variant share the train split, so they share the cache too.
  - Not used with `--pr_trace`. The toy test gives identical kept rules from the cache.
- **Scripts.** `conf_noise.sh` and `main_budgets.sh` now run a rolling pool (`PAR` jobs at a time, default 8) instead
  of batches of 4.
  - conf_noise: `WORKERS` 24 (8 x 24 = 192 of felis' 256 threads).
  - main_budgets: `WORKERS` 16 (was 8).
  - Override with e.g. `PAR=6 WORKERS=32`.
- Not done (decided): caching the per-frame atom matrices within a run. There are 14 full-frame passes, val read
  about 7 times. That is a larger saving, but riskier: different stages use different worker initargs.

#### 20e results (`..._conf_noise_hps`, 20261210-163444, recall x precision) and the switch to F0.5

Flipped @0.25, P / R / FA/min:

| rho / eps | hp chosen (R x P) | hps | req3 (hp 0.9 fixed) | val per hp: recall / precision (FA/min) |
|---|---|---|---|---|
| 1 / 0.1 | 0.8 | 0.939 / 0.917 / 0.16 | 0.951 / 0.917 / 0.13 | 0.9: 0.910 / 0.947 (0.12); 0.8: 0.927 / 0.932 (0.16); 0.75: 0.960 / 0.842 (0.44) |
| 1 / 0.3 | **0.75** | 0.780 / 0.696 / **0.53** | 0.923 / 0.643 / 0.14 | 0.9: 0.672 / 0.902 (0.18); 0.85: 0.774 / 0.873 (0.27); 0.75: 0.898 / 0.795 (0.56) |
| 0.9 / 0.3 | 0.75 | 0.858 / **0.577** / 0.26 | 0.778 / 0.083 / 0.06 | 0.9: 0.096 / 1.000; 0.85: 0.740 / 0.879 (0.25); 0.75: 0.780 / 0.841 (0.36) |
| eps 0 (both rho), 0.9 / 0.1 | 0.9 | unchanged | | all hp give the same R |

- The rho 0.9, eps 0.3 recall is fixed (0.08 -> 0.58).
- But recall x precision trades precision away too easily. At rho 1, eps 0.3 it took hp 0.75, which adds
  `dist_junction>=28 & near` (near-only-like), and test FA/min went 0.14 -> 0.53.
- **Switched to F-beta, beta 0.5 (`--pr_hp_beta`; precision counts twice), code 2026-12-10.** Recomputed from the val
  numbers above, it chooses 0.9 (rho 1, eps 0.1), **0.85** (rho 1, eps 0.3: R x P chose 0.75), 0.9 (rho 0.9, eps
  0.1), **0.85** (rho 0.9, eps 0.3: R = the true rule alone, val 0.740 / 0.879). Rerun `_hps2`.

#### 20e results with F0.5 (`..._conf_noise_hps2`, 20261210-164553): frozen

Flipped @0.25, P / R / FA/min:

| rho / eps | hp chosen | hps2 | req3 (hp 0.9 fixed) | GBM | intervention |
|---|---|---|---|---|---|
| 1 / 0 | 0.9 | 1.000 / 0.994 / 0.00 | same | 1.000 / 1.000 / 0.00 | 2 pairs |
| 1 / 0.1 | 0.9 | 0.951 / 0.917 / 0.13 | same | 0.791 / 0.917 / 0.66 | 2 pairs |
| 1 / 0.3 | 0.85 | 0.863 / 0.619 / 0.27 | 0.923 / 0.643 / 0.14 | 0.607 / 0.387 / 0.67 | 2 pairs |
| 0.9 / 0 | 0.9 | 1.000 / 0.994 / 0.00 | same | 0.960 / 1.000 / 0.11 | **none** |
| 0.9 / 0.1 | 0.9 | 0.969 / 0.917 / 0.08 | same | 0.787 / 0.923 / 0.67 | 2 pairs |
| 0.9 / 0.3 | 0.85 | **0.893 / 0.696 / 0.22** | 0.778 / 0.083 / 0.06 | 0.615 / 0.339 / 0.59 | 2 pairs |

- F0.5 chose exactly as predicted. At rho 0.9, eps 0.3 R is the true rule alone, and the result equals the true
  rule's own ceiling (H1: 0.89 / 0.70 / 0.22). At rho 1, eps 0.3 it is slightly worse than the fixed 0.9
  (FA/min 0.27 vs 0.14: R adds `AV-Mov & a_req_stop>=2.9 & near`, a non-pedestrian rule). There is no collapse
  anywhere, and the GBM is beaten on every setting except the clean rho 0.9, eps 0 one, where both are near
  perfect.
- Wall time of the 12 runs: about 8 min (search cache + rolling pool of 8) vs about 14 min before.

### FROZEN SETTINGS (2026-12-10, agreed with the user) for every new confounding environment (B1-B4)

Defaults of prim_rules (search):
- strict dominance + representative slots (`--pr_child_seeds 10`);
- entity interventions, atom-family scope, brakes first;
- disagreement analysis: class signatures, competitors >= 0.5 share, binomial sides, co-occurrence 0.3;
- search cache.

Explicit flags:
```
--pr_int <do dataset> --pr_int_k 2 --pr_int_on_request True --pr_r_mode precise
--pr_hp_select 0.9,0.85,0.8,0.75   (F0.5, --pr_hp_beta 0.5 default)
[--pr_int_agent <distractor id> --pr_int_class <its agent class>] [--pr_audit_ref <refs>] [--pr_hyp <hyps>]
```
No tuning on B1-B4. Failures there are diagnosed first, and only generic changes are allowed, re-checked on conf2.
