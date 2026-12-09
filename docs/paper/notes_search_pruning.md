# Paper notes: pruning dominated children in the rule search

Status: **open**. The relaxed version works on the confounding benchmark. The strict version and the lead-scene
regression are still running. Fill in the "pending" cells below, then write the decision into the method section.
Started 2026-12-09.

## 1. The problem (a finding in its own right)

- Setting: confounding benchmark `sumo_conf2_100`, cause = junction control (must yield), distractor = a pedestrian
  on the sidewalk. The two co-occur at rho = 1. The junction control is perceived with noise eps = 0.1: a whole
  video's control is read wrong with probability eps, and both atoms flip together.
- The true rule `must_yield & near the stop line (t_junction < 2.6 s, window [0-5))` is good on every split:
  train P 0.95 (931 / 1032 onsets), val P 0.93, test event P / R / FA/min = 0.94 / 0.90 / 0.13.
- It was **never generated**. Under the beam parent "near the stop line" it ranked **1621 of 2215** children by
  the Wilson bound, and only the top `--pr_children 150` are expanded.
- The children ranked ahead of it: ~1000 conjunctions "near the stop line & <some pedestrian atom>". There are
  46 pedestrian atom families (closing speed, headway, TTC, offset, size, ...), each with several cuts and windows.
  Each conjunction is precise (val P 1.00), but each covers only part of the onsets where a pedestrian is in view
  (test: <= 38 of 131 onsets, mostly 2-6). In the final pool, 442 of the 466 kept rules contained a pedestrian atom.
- **Point for the paper:** the shortcut does not win at the selection step. It wins earlier, in the search: many
  narrow, perfectly precise variants of the confounder crowd a wide, slightly noisier true cause out of a
  fixed-width beam. This is a search-budget effect of confounding plus perception noise. A better final selection
  criterion cannot fix it, because the true rule never reaches the selection.
- Evidence: `sumo_conf2_100/sync/20261209-113936_trace_lead/trace.md` (the P1 search row), and the kept rules in
  `sumo_conf2_100/sync/20261209-133723_conf_noise_cc50/prim_rules_sumo_conf2_100_n0.1.json`.

## 2. Fixes tried

| fix | flag | idea | outcome |
|---|---|---|---|
| coverage slots | `--pr_child_cover 50` | 50 of the 150 child slots go to the widest children with bound >= 0.6 | conf2: the true rule becomes a candidate. **Lead scene regresses**: ml5, budget 0.25, recall 0.81 -> 0.62. The slots are taken from the precision-ranked ones. Not used. |
| relaxed dominance | `--pr_child_dominate 0.95` | drop child r if a sibling g covers >= 95% of r's train onsets, covers >= as many onsets, and has bound >= r's | conf2: the true rule ranks 2nd of **9** undominated children (of 2215) and is kept. The kept pool shrinks 466 -> 79. The generic "near only" rule is now removed as a near copy *of the true rule*. Lead scene: **no regression**. R+T recall @0.25 is 0.93 (ml0) and 0.79 (ml5), vs evs 0.89 / 0.81, now at FA/min 0.27 instead of 0.44. Equal or better at 0.5 and 1 (`sumo_lead_l0/sync/20261209-143237_main_budgets`) |
| strict dominance | `--pr_child_dominate 1 --pr_child_dom_mode strict` | drop child r if a sibling g has TP(r) ⊆ TP(g) and FP(g) ⊆ FP(r) over the train rows, one of them proper | conf2: the true rule ranks 16th of **40** undominated children (of 2215) and is chosen. The [0-20) version ranks 42nd of 87 (of 2349). The kept pool is 336. "near only" is still kept. Lead scene: **no regression at tight budgets**. R+T recall @0.25 is 0.94 (ml0) and 0.78 (ml5) at FA/min 0.36 / 0.27, the same as relaxed. One caveat: ml5 @1 recall is 0.91 vs relaxed 0.97 / evs 0.95 (at lower FA, 0.88). The compression targets chosen on val differ per run (evs 0.5/0.45, relaxed 0.65/0.55, strict 0.8/0.7), which confounds this gap; to separate it, compare at fixed targets (`sumo_lead_l0/sync/20261209-145610_main_budgets`) |

Code: `dominated_children` (relaxed) and `dominated_children_strict`, both in `src/exp_roadpp/prim_rules.py`.

## 3. Theory: what is guaranteed and what is not

**Strict version = relevancy in subgroup discovery.** References: Lavrač & Gamberger 2005, *Relevancy in
constraint-based subgroup discovery*; Garriga, Kralj & Lavrač 2008, *Closed sets for labeled data*, JMLR.
If TP(r) ⊆ TP(g) and FP(g) ⊆ FP(r), then:

1. g is at least as good as r under every quality measure that rises with TP and falls with FP (precision,
   recall, F, WRAcc, coverage, the Wilson bound).
2. The ordering is preserved under every extension x: TP(r∧x) ⊆ TP(g∧x) and FP(g∧x) ⊆ FP(r∧x). So pruning r
   from the beam loses no deeper rule that g's subtree does not dominate. **This is the property a beam search
   needs.**
3. Our implementation keeps observationally equivalent children (equal TP and FP). This matters for the
   causal claim: a cause and a perfect confounder are indistinguishable without interventions, so pruning must
   not choose between them. Otherwise the intervention step would have nothing to separate.

Caveat: FP is measured on the negative subsample the search uses (`--pr_neg_keep`), not on all negatives. The
guarantee holds with respect to the data the search sees.

**Relaxed version: a heuristic. It departs from the strict one in three ways:**

| relaxation | consequence |
|---|---|
| onsets instead of rows | timing differences inside an onset window are ignored |
| tau = 0.95 instead of ⊆ | up to 5% of r's onsets are lost when r is pruned |
| Wilson bound instead of FP(g) ⊆ FP(r) | g and r may err on *different* negatives, so r & x may be precise where g & x is not. Guarantee 2 is lost. |

It also breaks ties between equivalent children by rank, so it *can* drop the true cause in favour of a perfect
confounder (caveat 3 above). In conf2 with eps > 0 they are not equivalent (TP 931 vs 787), so this did not occur.

**Why the strict version prunes this much (observed 2026-12-09).** Under "near the stop line", the strict
version leaves 40 of 2215 children; the relaxed version leaves 9. The pedestrian children have zero train false
positives (val P 1.00). For them, FP(g) ⊆ FP(r) holds trivially, and the strict test reduces to TP(r) ⊆ TP(g).
Many of them are nested: cut / window variants of one atom, and atoms that hold whenever a pedestrian is in view.
So the principled test removes the crowding, *because* the confounder's conjunctions are perfectly precise in
the observational data. Worth one sentence in the paper: the failure mode (perfectly precise narrow shortcuts)
is exactly the case where exact dominance is most effective.

## 4. Decision rule (agreed 2026-12-09)

- Run both versions. Criteria: (a) the trace shows the true rule chosen as a child on conf2 at eps = 0.1;
  (b) the lead scene does not regress against the `evs` baseline (ml5, budget 0.25, recall about 0.81);
  (c) the noise sweep at eps = 0.1 ends with the true rule as R.
- If both versions pass, **use the strict version** in the paper (it comes with guarantees).
- If only the relaxed version passes, **use it, and report the strict result in the paper** as the reason.
  Show that the principled version prunes too little (e.g. how many undominated children remain, and the true
  rule's rank among them), and state the three relaxations and their risks openly.

## 5. What to report in the paper (draft)

- Method: one paragraph defining dominance pruning of beam children, with the relevancy citation. If the relaxed
  version is used, add one sentence per relaxation.
- Ablation table on conf2 (eps = 0.1) and the lead scene, one row per search variant: none / coverage slots /
  relaxed / strict. Columns: true rule's child rank, undominated children, kept pool size, final R, test event
  P / R / FA/min (conf2 independent and flipped), lead-scene recall at FA/min 0.25 and 0.5 (ml0 / ml5), search time.
- Discussion: the "crowding-out" mechanism of section 1 as a failure mode of beam rule learners under confounding
  plus noisy perception. This motivates why the search, and not only the selection, must be robust.

## 6. Results log (fill in)

| date | variant | conf2 eps 0.1: P1 child rank (undominated) | kept pool | lead ml0 / ml5 recall @0.25 | notes |
|---|---|---|---|---|---|
| 2026-12-09 | none (c150) | 1621 / 2215, not chosen | 451 | 0.89 / 0.81 (evs) | baseline |
| 2026-12-09 | cc50 | chosen | 466 | 0.94 / **0.62** | ml5 regression |
| 2026-12-09 | relaxed 0.95 | 1 / 9, chosen | 79 | 0.93 / 0.79 (FA 0.27 / 0.27) | trace `20261209-142223_trace_lead` |
| 2026-12-09 | strict | 15 / 40, chosen ([0-20): 41 / 87) | 336 | 0.94 / 0.78 (FA 0.36 / 0.27); ml5 @1: 0.91 | trace `20261209-143342_trace_lead` |

### 2026-12-09: noise sweep (criterion c), both versions

Flags: `--pr_target_select 0.9:0.8,0.8:0.7 --pr_select_budget 0.5`. Summaries: `sumo_conf2_{100,90}/sync/20261209-145507_conf_noise_dom` (relaxed)
and `.../20261209-145650_conf_noise_domS` (strict).

- **Neither version ends with the true rule as R.** At eps 0.1 / rho 1, R+T event P / R @0.25: relaxed 0.79 / 0.94 (flip 0.80 / 0.92),
  strict 0.83 / 0.92 (flip 0.82 / 0.92). In both, R is one m-of-n rule that mixes the cause, the pedestrian and a
  near-always-true condition, e.g. `near & at least 2 of {must_yield, t_junction<4.5, ped.largest:h>0.02, a_req_stop<3.9}`
  (event P 0.72).
- The cause is **not** the pruning: the true rule is in the kept pool (val P ~0.93). It is lost in the **compression**:
  (1) the 336 kept rules form 1 cluster, so one m-of-n rule results; (2) an m-of-n predicate with a near-always-true
  member degenerates into "any one of the others"; (3) at budget 0.5 no target met the budget (0 val onsets each), and
  the selection fell back to the first target silently (a bug). Form B (weighted) was close to the true rule:
  `near & [1.63 must_yield + 0.36 ped >= 0.36]`, event P / R 0.85 / 0.92.
- **Decision on the pruning version:** (a) and (b) pass for both versions; (c) fails for both, for the same reason
  that is independent of the pruning. Following section 4, use **strict**. Revisit (c) after the compression is fixed.
