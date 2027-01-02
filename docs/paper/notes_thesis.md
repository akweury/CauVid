# Thesis notes: how the papers fit together

Status: draft from a discussion with the user on 2026-12-10. Terms follow `glossary.md`. The paper plan is in
`notes_positioning.md` (sections 8-9). Update the status table below whenever a part is done.

## Overall question

Can neuro-symbolic rule learners learn rules from raw perception that are **readable, causally correct and
scalable**? Which obstacles must be solved to get from static images to video?

The arc: **language -> scale -> time -> causality, from static images to video.** Each chapter removes the next
obstacle.

## Research questions and chapters

| RQ | chapter | sources |
|---|---|---|
| RQ1 **Language**: can the predicates be learned instead of hand-set? | 3 | NeSy-π (images, on αILP; NeSy journal) + predicate invention from primitives in video (`pred_invent.py`, invented predicates of the compression) |
| RQ2 **Scale**: can rules be learned with many objects? | 4 | GRM (Gestalt grouping, UAI 2026) + paper B (propositionalised atoms, selectors / binding, bitset search) |
| RQ3 **Time**: how to learn rules about events and their timing? | 5 | temporal atoms, R + timing corrector, event-level evaluation at FA budgets. Spread over A / B now; **not a paper of its own yet** |
| RQ4 **Causality**: how to make sure the rules capture causes, not shortcuts? | 6 | paper A (observation first, interventions on request); optional paper C (benchmark) |

Chapters 1 (introduction), 2 (background: ILP, NeSy, αILP, causality, Rashomon sets), 7 (integration), 8
(conclusion, limitations, future work).

## Status (update as work progresses)

| part | status | where |
|---|---|---|
| NeSy-π | published (NeSy journal) | - |
| GRM | published (UAI 2026) | - |
| paper A | core results on conf2 (rho 1 / 0.9, eps 0-0.3); pending: on-request vs always, more confounding families, fair baselines, budget curves | `notes_confounding_noise.md`, `notes_search_pruning.md` |
| paper B | learner exists; pending: scalability experiment vs αILP, binding atoms, object-perception noise | `notes_positioning.md` sec. 7 |
| time chapter | methods and results exist (R + T, detection window, FA budgets); needs a write-up and an honest NN comparison | memory: main-method-rules-timing, results-2026-12-06 |
| integration chapter | not started | - |

## What is still needed for a complete thesis

1. **One integration experiment (most important).** Today each paper stands alone. One driving task (SUMO, then
   transfer to ROAD++) should use all parts together:
   - invented predicates (ch. 3) checked by the disagreement analysis and entity interventions (ch. 6): is an
     invented predicate a cause or a correlate?
   - Gestalt groups as selectors (ch. 4), in normal traffic with many vehicles, where recall drops today;
   - temporal rules + timing corrector (ch. 5) as the final early-warning model.

   It need not be published, but it decides whether the thesis reads as one piece of work or as a bundle of papers.
2. **A full time chapter.** The R + timing corrector, the detection window as training target and the evaluation at
   fixed FA budgets exist but are spread over A and B. Write it as a short / workshop paper, or as a thesis-only
   chapter. It must include an honest comparison with neural models. AtomFormer once beat the rules (0.40 vs
   0.317, 2026-11-27). The rules' advantages to argue are readability, robustness under distribution shift and
   correctness after interventions, not necessarily in-distribution accuracy.
3. **One notation and terminology.**
   - Primitives, atoms, selectors, binding.
   - First-order (αILP / NeSy-π / GRM) vs propositionalised (video): how they correspond and when to use which.
   - "A static image is a one-frame video".

   Grow `glossary.md` into the thesis notation table.
4. **Theory in one place.**
   - Guarantees of strict dominance and of representative slots.
   - Assumptions under which the entity-intervention verdict is correct.
   - Search complexity vs the number of objects.
5. **One evaluation protocol across chapters:** detection at fixed FA budgets, thresholds chosen on val,
   independent and flipped tests. Otherwise explain why a chapter differs.
6. **Real data.** Examiners will ask how rules learned in simulation transfer to ROAD++, and where interventions
   come from without re-simulation. Set aside for now; answer in discussion / future work: natural experiments,
   human counterfactual answers, generative video editing.
7. **Limitations, stated openly:** designed primitives, dependence on a simulator, limited expressiveness of
   propositionalised rules, simplified perception-noise models.
8. **Reproducibility:** release code, benchmark, configs and run scripts. Paper C (the benchmark) helps here.

## Suggested order

1. Paper A (current milestone).
2. Paper B. Includes binding atoms and object-perception noise, and an interface for GRM groups as selectors.
3. Time chapter (workshop paper or thesis-only).
4. Integration experiment, after A and B; it is the material for chapter 7.
5. Write the thesis: unify the notation, complete the theory, introduction and conclusion.

## Where the closed-loop paper fits (proposal 2027-01-02, discussion with the user, not decided)

Frame the thesis as a climb up the causal ladder on top of language -> scale -> time:
- association (observe only): ROAD++ / SUMO video rules (ch. 5, time + real perception; C1 faithful, tie with GBM in accuracy);
- intervention (the learner acts): paper A's k = 2 interventions for shortcuts, and the closed loop's own test drives (probe + targeted drives) that confirm or refute unsafe-state hypotheses (ch. 6);
- counterfactual: the closed loop's fork tests (hold my speed / hide object j, re-simulate) check every stated reason (ch. 6).
So the closed loop becomes the main evidence for RQ4 (causality through interaction), and adds the last step "from explaining to acting".
Links to the earlier papers, to write explicitly:
- Language (NeSy-π): the closed loop designs primitives (lane relation, ahead / behind, speed relation, sideways motion, approach) and learns the predicates on top (unsafe state sets, the two axis laws); the axis laws are a small case of invented predicates. Write the learned rules as clauses, e.g. forbid(keep) :- obj(O), in_my_lane(O), ahead(O), ego_faster(O), so they read in αILP / NeSy-π notation.
- Scale (GRM, paper B): each object is judged alone and the allowed actions are intersected -> cost linear in the number of objects (highway-env 30-40 cars), where αILP grounding stops at about 5 objects.
- Difference to state: αILP / NeSy-π / GRM learn from labels (positive / negative images); the closed loop learns from the outcomes of its own actions (few demos + its own drives).
Integration chapter (ch. 7) = real to sim: rules / atoms learned on ROAD++ used and checked in the closed loop (after ICML).
