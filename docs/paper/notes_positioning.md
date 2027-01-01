# Paper notes: positioning and novelty

Status: draft from a discussion with the user on 2026-12-10. Terms follow `glossary.md` (representative, atom family,
agent class, coverage cluster). Results: `notes_confounding_noise.md` (sections 12-20) and `notes_search_pruning.md`.

## 1. The original aim and how today's work connects

The paper set out to extend neuro-symbolic (NeSy) rule learning, i.e. ILP over perceived objects, from images to
video.

**"Images -> video" alone is a weak claim.** Adding time windows to atoms looks like an engineering extension. The
novelty must come from problems that video creates and images do not, and from our solutions to them.

Video-specific problems and our answers:

| video-specific problem | in images | our method |
|---|---|---|
| **The hypothesis space explodes.** Each primitive has cuts x time windows, so there are thousands of atom variants. | few object attributes | strict dominance + representative slots per coverage cluster; the crowding-out failure mode (sec. 3) |
| **"When", not only "whether".** A warning must come before the event. | classification only | training target = detection window; rule set R + timing corrector T; evaluation at fixed false-alarm budgets (FA/min) |
| **Confounding and shortcuts.** In driving, causes and distractors co-occur. | confounded benchmarks such as CLEVR-Hans are corrected by **human feedback on explanations** | **entity interventions by re-simulation**, only where observational data cannot decide |
| **Perception noise over time** | per-image recognition errors | modelled as eps; the co-occurrence-dependent verdict detects evidence that is a noise artefact |

**The bridge sentence.** Going from images to video, human feedback is replaced by interventions. Video comes from a
world that can be re-simulated, so instead of asking a person "is this explanation wrong?", we ask the world:
"remove this pedestrian; does the car still brake?". An observational analysis first removes every question the
data can answer, so the world is asked only the rest: about 2 do-pairs per agent class.

## 2. Proposed contributions

Working title: *Learning neuro-symbolic rules from video: time, confounding, and few interventions*.

**C1. NeSy rule learning for video events (the framework).**
- Temporal atoms: primitive + cut + time window.
- Event-level detection and evaluation.
- R + timing corrector as the main model, compared with a GBM at fixed FA/min budgets (val thresholds).
- Earlier work (predicate invention, cascades, explaining AtomFormer errors) is background here.

**C2. Crowding-out in rule search, and representative slots.**
- Under confounding plus perception noise, the shortcut wins *in the search*, not in the selection. Many narrow,
  precise shortcut variants fill the beam slots: the true rule ranked 411 of 675 undominated children and was never
  generated.
- Strict dominance helps only while the shortcut variants have zero false positives (rho = 1). With some, at
  rho = 0.9, crowding returns.
- Representative slots: per beam parent, the precise children are clustered by containment of their covered
  onsets (coverage clusters). Each cluster's representative gets a slot. The true rule enters the pool whatever its
  rank (at eps 0.3 it ranked 633 of 675).

**C3. Observation first, interventions on request.**
- Disagreement analysis between competing explanations (class signatures, all pairs), per event, with binomial
  tests. Verdicts: refuted, complementary, indistinguishable, nested, co-occurrence-dependent, unstable.
- New: **co-occurrence dependence.** Perception noise lets a shortcut look independently valid: the stop sign was
  missed, the pedestrian happened to be there, and the car braked. The verdict asks whether the shortcut's correct
  alarms are mostly shared with the other explanation, and if so it requests an intervention instead of keeping
  "cause OR shortcut".
- **Entity intervention** splits one intervention into two questions:
  - which atoms describe the entity: re-read the video with its boxes deleted; deterministic, no statistical test;
  - whether it is a cause: in informative do-pairs, did the brakes change?

  2 informative do-pairs match the 10 that the earlier sign-test version needed.
- The cost is counted per agent class (targets x pairs), not per rule.

Results so far (conf2 benchmark, flipped test, FA budget 0.25): the same recall as the GBM, at FA/min 0.08-0.14 vs
0.6-0.7 for the GBM. The final R is the readable true rule `must_yield & near the stop line`.

## 3. What is not ours (cite as components or baselines)

| component | prior work |
|---|---|
| strict dominance | relevancy in subgroup discovery (Lavrač & Gamberger 2005; Garriga, Kralj & Lavrač, JMLR 2008) |
| cover-based diversity in the beam | DSSD (van Leeuwen & Knobbe 2012, *Diverse subgroup set discovery*) |
| Rashomon sets | Semenova, Rudin et al. |
| invariance across environments | ICP (Peters et al. 2016), IRM (Arjovsky et al. 2019) |
| asking where models disagree | query by committee (active learning) |
| confounded NeSy benchmarks + explanation feedback | CLEVR-Hans (Stammer et al., CVPR 2021) |
| rule learning from images | αILP and related NeSy ILP work (**check the exact references**) |
| intervention design in causal discovery | e.g. Eberhardt's work on experiment selection |

The references must be checked before writing. They are from memory, not verified.

## 4. What is still missing for the claims to hold (priority order)

1. **More kinds of confounding** ("several simulator environments", the user's scope).
   - A vehicle distractor.
   - **The same agent class for the cause and the distractor** (a crossing pedestrian causes, a sidewalk pedestrian
     distracts). This tests whether the atom-family scope is safe; the agent-class scope is known to fail here
     (sec. 17 toy).
   - Several distractors at once.
2. **Fair baselines with the same do-pairs.**
   - GBM / NN with the do-pairs as counterfactual augmentation.
   - Invariant learning (IRM / ICP) with environments = rho levels or arms.
   - A DSSD-style beam (for C2).
3. **Intervention budget curves.** Performance vs k = 0, 1, 2, 5, 10, and on request vs always (`_req2` vs
   `_always`).
4. **Guarantees, stated with their assumptions.**
   - The true rule enters the pool if it is the representative of its coverage cluster.
   - The entity intervention is correct if re-simulation keeps everything else fixed and the atoms are read by
     the same perception.

## 5. Scope decisions

- Interventions only where the world can be re-simulated (SUMO, later other simulators). Real data without
  re-simulation (interventions on ROAD++) is set aside (user, 2026-12-10). ROAD++ appears as a transfer /
  feasibility demo.
- Open question for the user: should predicate invention (from the SUMO world grammar) be a main contribution too?
  The paper would then be framed as "three problems of video NeSy: language (predicates), search, causality".

## 6. Literature check, 2026-12-10 (web search: three standard queries, one extended; not exhaustive)

The question: video NeSy + learning the rules ourselves + causal removal of shortcuts. Has anyone done this?

| line | work found | what it lacks for our combination |
|---|---|---|
| video NeSy, reasoning with given rules / programs | CLEVRER + NS-DR; NSVS-TL (temporal logic on Waymo / nuScenes, hand-written specs); "Think before You Simulate" (WACV 2024, ASP for counterfactual video QA) | no rule learning |
| rule learning from video | REMIND (Dubba, Cohn, Hogg: ILP event models from video); Neural TLP, *Learning Temporal Rules from Noisy Timeseries Data* (Samel et al., arXiv 2202.05403, **arXiv only, no venue found**); ILP for VideoQA (arXiv 2101.06644) | no confounders / shortcuts, no interventions, no early-warning budgets |
| shortcuts in image NeSy | CLEVR-Hans + XIL (human feedback on symbolic explanations); αILP / NEUMANN / NSFR on CLEVR-Hans (background knowledge); reasoning shortcuts (arXiv 2510.14538) | images; fixed by a human or by prior knowledge, not by interventions |
| causal de-confounding in driving / video | CausalVAD (CVPR 2026, backdoor adjustment in an end-to-end planner; its example is exactly "intersection -> decelerate"); causal debiasing of video MLLMs | neural, not rules; no interventions in a simulator |
| interventions against spurious correlations in simulated environments | Resolving spurious correlations in causal models of environments via interventions (arXiv 2002.05217, RL) | not video, not rules |
| interventions in NeSy logic | ProbLog-style intervention / counterfactual queries (arXiv 2606.20526) | queries on a given program, no rule learning |

**Reading.** No found work combines learning rules from video with removing shortcuts by targeted interventions.
CausalVAD is the closest in motivation and should be cited and discussed. Its shortcut "intersection ->
decelerate" is the same kind of confounder as ours.

To do before writing: a systematic search (Google Scholar / Semantic Scholar) on "causal ILP", "invariant rule
learning", "active ILP / interventions", "temporal rule learning video", "shortcut NeSy video". Then check the
publication status of every reference.

## 7. Static images vs video, and αILP's scaling limit (discussion 2026-12-10)

- **The user's observation about αILP.** Its clause generation is a beam search plus enumeration, and every
  candidate clause is grounded and compared object by object. In practice it handles relations among few objects
  (about 5 at most), and it is slow. Rules over more than about 5 objects can hardly be tested.
- **Ours.** Quantification and object choice happen once, at feature extraction: selectors (any / largest /
  centre), and later single-variable binding (exists x: A(x) and B(x)) and role-anchored relations. The search
  runs on packed bit columns. Its cost does not depend on the number of objects per frame: about 50k frames and
  13k atoms take about 100 s.

| | αILP (enumeration + grounding) | ours (propositionalised + bitsets) |
|---|---|---|
| cost in the objects n | n^v substitutions per clause and scene (v variables) | feature extraction O(n), once; search independent of n |
| expressiveness | first-order, variables, relations | selectors; planned: single-variable binding, role-anchored relations; general 2-variable relations only when needed (O(n^2)) |
| gradient | end-to-end differentiable | reads atoms from given perception |

- **Weakness to state honestly.** Selector atoms cannot bind several conditions to the same object.
  `ped.any:crossing & ped.any:close` can be satisfied by two different pedestrians. Fix: single-variable binding
  atoms; test them on B1 (same-class confounding) and under object-perception noise.
- **Images.** A static image is a one-frame video, so the method applies; the time windows collapse. Claim images
  only with experiments:
  - F1: scalability on synthetic multi-object scenes (n = 5-50), time and correctness vs αILP;
  - F2: CLEVR-Hans with re-rendered interventions vs XIL and αILP / NEUMANN.

## 8. How many papers (agreed 2026-12-10)

Two papers, plus an optional benchmark:

| | paper A: shortcut removal (main line, first) | paper B: scalable rule learning |
|---|---|---|
| claim | learn rules from video; observation first, interventions on request remove shortcuts | propositionalised atoms + limited binding; search cost independent of the object count; many objects, long videos |
| contributions | crowding-out + representative slots; disagreement analysis (co-occurrence dependence); entity interventions + budget | selectors, single-variable binding, role-anchored relations; bitset search; complexity analysis |
| data | SUMO confounding families (video); CLEVR-Hans as image generality (F2) | synthetic multi-object images (F1); SUMO + ROAD++ video; object-perception noise |
| baselines | XIL (human feedback), αILP / NEUMANN (BK), GBM / IRM with the same do-pairs | αILP and other enumeration / grounding ILP: time, objects handled, correctness |
| venue | CVPR / ICCV / NeurIPS / ICLR | IJCAI / KR / NeSy / MLJ, or a main venue |
| status | mostly done on conf2; needs more confounding families + baselines | learner exists; scalability experiments and binding atoms to do |

- Optional paper C: the confounded driving-video benchmark (NeurIPS Datasets & Benchmarks), or folded into A.
- A goes first and describes the learner briefly (appendix / "see companion"). B gives the full learner and cites
  A as an application. Images are split between the two: A uses CLEVR-Hans for generality of the shortcut removal,
  B uses multi-object images for scalability.
- One merged paper ("three obstacles of video NeSy: scale, time, shortcuts") fits a journal or a thesis chapter,
  not a conference.

## 9. Relation to the user's earlier work: NeSy-π and GRM (discussion 2026-12-10)

The user's own line of work:
- αILP: rules from images.
- **NeSy-π** (NeSy journal): predicate invention on top of αILP, so that predicates need not be hand-set.
- **GRM** (UAI 2026): Gestalt grouping of images with many objects, then reasoning at the group level.

Together with this work, they form one research arc:

| problem of NeSy rule learning | images (earlier work) | video (this work) |
|---|---|---|
| where do the predicates come from? | NeSy-π: invented on top of αILP | primitives designed; atoms = primitive x cut x window; invented predicates in the compression (m-of-n, weighted cores); predicate invention from the SUMO world grammar (`pred_invent.py`); principle: predicates and rules are never hand-given |
| many objects | GRM: group the objects (Gestalt), then reason over groups | selectors / binding at feature extraction, search independent of n (paper B) |
| time | - | temporal atoms; R + timing corrector; event-level evaluation |
| shortcuts | (CLEVR-Hans: human feedback) | observation first, interventions on request (paper A) |

Connections to use:
1. **NeSy-π -> paper A.** Invented predicates are a new source of shortcuts: an invented predicate may encode
   the confounder, e.g. "a pedestrian near the stop line". Our disagreement analysis and entity interventions
   treat invented predicates like any other explanation. This answers a question NeSy-π leaves open: is an
   invented predicate a cause or a correlate?
2. **GRM -> paper B.** GRM reduces n by grouping; we avoid enumerating over n by propositionalisation. They
   compose: Gestalt groups as a further selector type, e.g. `ped.group:` (a crowd), `veh.group:` (a queue /
   platoon). Group-level atoms could help where the video rules are weakest: normal traffic with many vehicles,
   where recall drops (memory: vehicle-ped scenes, "normal traffic hard"). Paper B must state the difference to
   GRM clearly. To confirm with the user: does GRM's group-level reasoning still enumerate over groups?
3. **Continuity for the narrative.** Language (NeSy-π) -> scale (GRM) -> time and causality (this work): the
   same NeSy rule-learning programme, extended step by step from static images to video.

## 10. ROAD++ in the shortcut story (discussion 2026-12-17, proposal, not decided)

The thread: Clever Hans / CLEVR-Hans fix shortcuts with human feedback on explanations; in video we replace it by
interventions, asked only where observation cannot decide. SUMO and ROAD++ play different roles:

| | SUMO (controlled) | ROAD++ (real) |
|---|---|---|
| true rule / shortcut known | yes (injected) | no |
| intervention | re-simulation (do-pairs) | no re-simulation: perception-level (delete an entity's boxes, re-read) + few human queries / natural matched pairs |
| claim | the method finds and removes the shortcut with ~2 pairs; black boxes cannot | (i) rules are competitive at FA budgets (current 12-head runs); (ii) the same audit flags shortcut candidates in real R; (iii) on context-shift test subsets the cleaned rules hold, black boxes drop |

Observation on the current ROAD++ R (fold 0): several rules carry other-agent context literals next to the target's
own motion, e.g. MovAway `ped.any:from_centre>0.02 & self:hd_same@[40-80) & self:opening>0.16@[10-20)`,
`veh.any:tau<6@[40-80) & self:z<31 & self:opening>0.16@[20-40)`; MovTow `ped.any:z<31@[40-80) & self:hd_opp &
self:acc>0.5@[20-40)`, `ego:v<5 & ...`. For labels defined by the target's own motion (MovAway, MovTow, TurLft ...)
such context is a shortcut candidate by the label's definition; for Stop / Brake / Wait2X other agents can be
causes, so these need the intervention / query.

Proposed ROAD++ steps (timeline steps 5-7): audit (disagreement analysis, no interventions) on the 12-head R; entity
deletion = the deterministic "which atoms describe the entity" half of the entity intervention, unchanged; the
"is it a cause" half by the label definition (self-defined heads) or <= 2 human queries per agent class; shift split
(test onsets with vs without the flagged context) for rules / GBM / Transformer.

## 11. A static-image experiment: direct comparison with CLEVR-Hans / XIL (discussion 2026-12-17, proposal)

The user: the paper needs an image dataset too, to show the method applies to static images and to compare directly
with the Clever-Hans line. This is F2 of sec. 7, now proposed for paper A.

- **CLEVR-Hans3 (and 7)**: train / val confounded, test not (e.g. class 1 "large cube and large cylinder", its large
  cube gray in train only). The class is a rule over objects, so the generator's class rule answers an
  intervention ("recolour this cube: same class?") the way re-simulation does in SUMO; a re-render is optional.
- **Our method on images**: an image = a one-frame video; no windows; one head per class; same-object binding atoms
  (large & gray & cube) are needed; accuracy instead of event recall.
- **Comparison**: CNN, NeSy concept learner, NeSy + XIL (human feedback on explanations; numbers from Stammer et al.
  2021), αILP / NEUMANN (background knowledge); ours without interventions, ours with k do-pairs per class; GBM on
  the same atoms. Cost axis: number of human explanation corrections (XIL) vs number of interventions (ours).
- **Perception**: first the given scene graphs (symbolic, = an upper bound like their oracle setting), then a
  learned object detector / slot attention, or the scene graphs with attribute noise.
- **Gestalt Vision (the user's dataset)**: better suited to paper B (many objects, group-level rules); for paper A
  only with an injected confound, which is our own construction and weaker as a direct comparison.

## 12. Role of SUMO given the ROAD++ results (discussion 2026-12-19, proposal, not decided)

The user asked how to position SUMO now that the ROAD++ rules beat the GBM at low FA (4 folds, area .621 vs .570,
Transformer .513) and whether the paper is still about shortcuts.

Proposal: the contribution stays shortcut removal with few interventions (direction 1). The two datasets answer
different questions:
- SUMO = the controlled proof: the true rule and the shortcut are known, interventions are re-simulations; claims:
  the observational learner (ours and the black boxes) takes the shortcut when it is as predictive as the cause;
  ~2 do-pairs remove it; the black boxes cannot use the same pairs as well.
- ROAD++ = relevance on real video, in two parts: (i) the prerequisite, done: the rule learner is competitive with
  GBM / Transformer at fixed FA budgets (otherwise "removing shortcuts" from a weak model means little); (ii) the
  shortcut part, still open (timeline steps 5-7): the audit flags shortcut candidates in the real R (other-agent
  context literals in self-defined heads such as MovAway / MovTow; the label-timing shortcut that perception-only
  removed is a real example already), removal by entity deletion + <= 2 human queries, and a shift split where the
  cleaned rules hold and the black boxes drop.
- Not claimed: sim-to-real transfer of rules (P1 never run; not needed for this story).
Consequence: stop tuning ROAD++ accuracy (remaining gap AV-Mov / MovAway is a ranking problem; returns are small);
the ROAD++ time goes to steps 5-7, which are a week behind the timeline.

## 13. The shortcut problem is a search problem (the user, 2026-12-20)

The user's motivation for the shortcut benchmarks: in complex scenes the beam search must keep the causal
(ground-truth) rule alive and not prune it early. The rules that survive instead score higher while short (higher
F1, more correlated with the positives) but have no potential to become a true rule: correlation, not the logical
relation.

Consequences (proposal):
- The main metric is survival of the true rule through the search (candidate / kept / R, its child rank per depth,
  the beam width needed), final accuracy second. Earlier results already show the failure mode: sumo_conf2 eps .1
  the true rule ranked 1621 / 2215 children of "near" and was never generated (notes_search_pruning.md sec. 1);
  CLEVR-Hans3 class 1 the true rule was never a candidate (crowding-out), recovered only post hoc by literal queries.
- CLEVR H3 / H7 final-accuracy results (queries ~ Occam ~ random) measured the selection, not the search: the
  shortcut there is an extra, removable literal.
- A benchmark must have: (a) the true rule's short prefixes weak (each literal alone low F1, precise only as the
  full conjunction); (b) a shortcut prefix with high F1 at depth 1-2 whose false positives no refinement can remove
  (rho < 1 or inseparable negatives), so it fills the beam without leading anywhere.
- Method: strict dominance pruning only removes dominated children; it does not remove an undominated high-F1
  shortcut prefix. Needed: a notion of potential - (i) a refinability bound (a prefix whose false positives have
  exact twins among its true positives over the reachable atoms cannot become precise), (ii) interventions on a
  prefix's literals during the search (is this literal a cause?) so non-causal prefixes free their beam slots.
- Experiment: survival vs beam width for beam (Wilson / F1), + strict dominance, + potential bound, +
  intervention-guided pruning, on sumo_conf2 (rho, eps), CLEVR (a substitutive / deep-rule variant), ROAD++ R1.

## 14. The essence (the user, 2026-12-20): images -> video, plus the problems carried over or new

The user: the substance is to extend the earlier static-image reasoning work (αILP / NeSy-π / GRM) to video, and to
solve the problems that (a) were left open in images, (b) were carried into video and got worse, (c) are new in video.

Proposed map (to confirm with the user which open image problems are meant):

| problem | (a) open in images | (b) worse in video | (c) new in video | our answer / status |
|---|---|---|---|---|
| beam search prunes the true rule early (myopic scoring, crowding-out) | yes: αILP / NeSy-π beam over clauses by score; CLEVR-Hans3 class 1 true rule never a candidate | yes: cuts x windows -> thousands of near-copies (conf2: rank 1621 / 2215) | - | strict dominance (guarantee), representative slots; potential bound / intervention-guided pruning open |
| shortcuts / confounding | yes: CLEVR-Hans fixed by human feedback on explanations (XIL) | yes: causes and distractors co-occur in traffic | re-simulation possible: ask the world, not a person | observation first, interventions only for true ties (conf2, R1, CLEVR H3 / H7) |
| where predicates come from | NeSy-π invents on αILP | invented predicates may encode the confounder | - | primitives + invention; never hand-given rules |
| many objects | GRM groups; αILP grounding ~5 objects | yes: many agents per frame | - | selectors / binding, paper B |
| time: when, not only whether | - | - | yes | temporal atoms, R + T, FA budgets (ROAD++: rules > GBM at low FA, 4 folds) |
| perception noise | per-image errors | accumulates over time, flips whole videos | label timing noise | eps model, perception-only inputs, detection window |

Consequence for the narrative: the search problem is the clearest "left open in images, amplified in video" item; a
static-image result (CLEVR) where the same search fix recovers a pruned true rule shows the fix is not video-only.

## 15. The two open problems from images (the user, 2026-12-20)

The user names the two problems left open by the static-image work:
1. **Expressible but not found.** The true rule can be written with the existing predicates, but the search does not
   reach it: it is pruned early (myopic scoring; crowding-out).
2. **Not expressible.** The predicates cannot separate the positives from the negatives; this needs predicate
   invention (NeSy-π's question, now in video).

Proposed links (to confirm):
- One diagnosis separates the two per failure: is there a short precise rule over the current predicates?
  Synthetic benchmarks: the ground-truth rule written in the predicates (audit refs) - candidate / kept / rank =
  problem 1; missing atoms or its pooled precision < hp = problem 2. Real data: prefixes whose false positives have
  exact twins (same atoms) among their true positives can never become precise = problem 2 for that prefix.
- The two interact: invented predicates enlarge the language and worsen crowding (problem 1); an invented predicate
  can encode the confounder (a shortcut) - the interventions test it like any literal.
- Problem 1's dead ends define problem 2's task: a prefix with high coverage whose FPs cannot be separated by any
  existing atom marks where a new predicate is needed (invent a predicate that splits its TPs from its FPs).
- Evidence so far. Problem 1: conf2 eps .1 (rank 1621 / 2215), CLEVR-H3 class 1. Problem 2: ROAD++ AV-Mov / MovAway
  (the list fires on negatives with the same scores: a ranking gap no cut can fix), Car:Stop / AV-Mov both-miss
  onsets with nothing in the atoms, CLEVR-H7 class 6 (needs negation / exception), SUMO v8 (atoms lack the abstract
  variable, e.g. distance to the stop line: Car:Jun AP .48 -> .78 with it).

## 16. Paper topic from the existing work (agreed 2026-12-20): detection, not forecasting

Topic (the user agreed): NeSy rule learning from static images to video - interpretable temporal rules on real
driving video; the search problem (problem 1) as the method contribution; predicate invention (problem 2) and
interventions as analysis / small cases.

The user's correction: on ROAD++ we only do **detection** (alarm within the first 2 s of the annotated action, label
delay 20; early alarms count up to MAX_EARLY); **forecasting failed**. Evidence (2026-12-15/16, all models): alarm
window forecast [-4, -2) s GBM recall@1 .13, anticipate [-2, 0) .30, detect [0, +2) .63 (rules .09 / .15 / .22 then);
Transformer forecast .02 @0.25. (CORRECTED 2026-12-21: the earlier 'alarms >= 2 s before AV-Stop: recall 0' came from runs with an empty detection window - an artifact; AV-Stop IS forecastable, GBM .70 at [-4,-2) s; all forecasting evidence is from label-input runs on the main split, perception-only forecasting was never run.) So the paper
says "event detection" (online, from perception, at fixed FA budgets), not "early warning"; the forecasting failure is
reported as a property of the data / perception (nothing in boxes + 3D predicts the action 2-4 s ahead, for every
model), which motivates detection. Title draft: "Learning Interpretable Temporal Rules for Event Detection in
Driving Video".

## 17. ICML readiness (2026-12-21): simulated review panel + verification

Question (the user): how far from the ICML bar, if the claim is "the rules' area beats the GBM and the Transformer"?

Panel (4 simulated reviewers: NeSy / video / rigor / AC, plus a literature search): all 4 weak reject (2/5),
accept ~.09-.12 now, ~.22-.30 after their top 3 fixes. Every reviewer's first point: the winning system is not the
interpretable one (R + T alone area .36 vs GBM .57; the lead comes from a noisy-OR list of ~28 rules at 0.25 FA/min
and ~146 at 1 FA/min). Next: search novelty vs relevancy pruning (Garriga et al. 2008) / DSSD / optimistic-estimate
branch-and-bound; self-defined task and metric, in-house untuned baselines; 4 folds, no CIs; thin synthetic evidence.

Verification (code / logs / synced runs; details in benchmark_envs.md 2026-12-21) found problems that come BEFORE
the reviewers' points:
1. The +.05 area lead over the GBM is mostly a readout artefact: GBM probabilities saturate at exactly 1.0 on
   TurRht / TurLft / MovTow (10 of 32 runs), the GBM grid stops at the 99.95% quantile, and only the list got the
   log-scale cut fix. Without those 10 runs: list .592 vs GBM .594. The turn heads and MovTow keep a lead under
   every readout tried, so a real low-FA lead may remain there; unknown until the GBM is re-read with log-odds.
2. Folds 1-3 use the fold-0 state detectors (test labels of folds 1-3 trained / thresholded them): not clean CV.
3. --pr_no_labels still lets annotated Stop labels into the box-based ego speed where Waymo speed is missing.
4. "Perception-only" is oracle perception (annotated boxes / tubes / classes, Waymo labelled 3D, label-trained
   st_* detectors).
5. Every fold's test set was used for design decisions; head set chosen after results.

So the honest answer: the premise "rules beat the GBM on area" is not established yet. The gap to ICML is not only
"more experiments" but (a) a fair, clean, frozen rerun, and then (b) a headline that survives it.

### Plan (code by Claude, runs by the user; freeze 2027-01-10)

P0 - fair and clean comparison (code this week; one frozen 4-fold rerun):
- GBM, Transformer and the timing corrector scored by log-odds; threshold candidates log-spaced at the top, no
  99.95% cap (the same resolution as the list). Report the number of operating points per model.
- state_detect per fold; rpp_heads.sh derives STATES from FOLD.
- No label use in ego_speed_boxes under --pr_no_labels.
- Baselines: early stopping / a small grid on val_sel by video (the rules also use val_sel), 3 seeds; GBM features
  chosen on val (ky on if it helps the GBM on val).
- Then freeze every setting and rerun 4 folds x 8 heads (+ AV-TurLft, which passes the head rule; pedestrian heads in
  the appendix with the same setting) for rules, GBM, Transformer.

P1 - make "interpretable" measurable:
- Size frontier: recall@{.05, .25, 1} and area vs number of rules per head (R + T + top-k list, k = 0..all).
- Interpretable baselines at matched size on the same atoms: L1-logistic over the same kept rules (RuleFit-style),
  L1-logistic over atoms, shallow GBM (depth 2, few trees); RIPPER if cheap.
- Rules fired per alarm; 2-3 current rules per head with clips; frame AP for all systems.
- Report T (the corrector is an HGB) honestly, or show R + list without T.

P2 - make the method claim stand:
- Search ablation on 4 folds of the frozen rerun; drop the cached "search s" column.
- Survival vs width on conf2 (rho x eps, 3 data seeds, children 20-300): true rule in candidates / kept / final R
  for plain beam vs strict dominance; CLEVR-H3 dominance on / off (it failed WITH dominance: parent-level crowding,
  report as a limit).
- State our own lemma (r <= g implies r&a <= g&a) and where it breaks (max length, bindings); position against
  relevancy (Garriga 2008 Lemma 6), DSSD (soft cover redundancy), optimistic-estimate B&B (size / runtime argument
  or a depth-3 comparison on conf2).

P3 - claims hygiene: rename the inputs ("label-free inputs from annotated boxes and tracks"); fix the
tab_roadpp_det.tex captions; fold 0 = development fold; video-clustered bootstrap CIs; means with / without the AV
heads; drop the forecasting claim of sec. 16 or run perception-only f3hp once; cite TILR, ASAL+NeSyA on ROAD,
NS-TPP, TELLER, PSDS, ODAS, ROAD-R, ROAD-Waymo; update stale notes_search_pruning.md.

Optional, strongest rigor fix if compute allows: a fresh 2:1:1 partition (make_split --seed 1, its own state
detectors) run once with frozen settings as the confirmatory result.

Decision point after the P0 GBM re-read:
- lead survives on the maneuver heads at low FA -> headline "compact temporal rules match a GBM on the same inputs
  and win where alarms must be rare", with the size frontier;
- lead vanishes -> headline "K readable rules match a GBM on the same inputs and beat a Transformer; the search fix
  is what makes them match (plain beam -.03, collapse at 40 children)". ICML is then a long shot; keep the paper but
  consider a NeSy / KR / data-mining venue.

### Schedule from the remedy-effort check (2026-12-21; code ~45 h on the critical path + ~30 h off it by Claude, server by the user)

Critical path: label fix (F3) -> state detectors per fold (after F3, new out dir, both partitions) -> code freeze
with every hook in (log-odds readout, baseline tuning, size frontier, per-alarm size, no-T rows, interpretable
baselines, per-video list counts, search counters) -> one frozen rerun -> decision -> search ablation + lockbox.

| when | code (Claude) | server (the user) |
|---|---|---|
| 12-22 | F1 log-odds readout (GBM / Tf / T / list theta grid; bounded map 0.5+atan(z)/pi keeps the sentinels), F3 | preview: 32 hgb runs with F1 only, same atoms (~2 h wall) -> first answer to "does the lead survive?"; conf2 data seeds 1-2 (unattended) |
| 12-23 | F2 (STATES from the split stem), S3 CLEVR flags | state_detect x 8 (s211 f0-3 + s211s1 f0-3) into a new dir; CLEVR-H3 on/off grid (< 1 h) |
| 12-23..12-28 | F4 baseline val_sel early stopping + small grid (Tf 3 seeds), F5 GBM ky column, I1 k-loop, I2 per-alarm size, I7 no-T rows, I3 L1-over-kept-rules / L1-atoms / shallow GBM, S7 per-video list rows, S1 counters, S5 flag (inert), S4 exact depth-2 miner (conf2), toy tests | conf2 survival traces (54 runs give the candidate curve at all widths) + kept / R at 2 widths |
| 12-29 | freeze | short GPU debug on f0 (2 heads), then the frozen rerun overnight: 4 folds x 9 heads, rules + GBM + Tf (+ peds) |
| 12-31..01-01 | read the rerun -> headline decision | search ablation, 5 variants x 4 folds, cache off (~6-10 h wall) |
| 01-02..01-03 | bootstrap script | lockbox partition s211s1 (same code, read once); optional S5 row, S8 forecasting |
| 01-04..01-10 | tables, figures | reruns of failed cells only; buffer |

Dropped: RIPPER (not in the image), true per-frame GRU / TCN (12-20 h, risky). Optional: GRU over window tokens.

Update 2026-12-22 (rph_sa3, 4-fold preview): at 150 children the plain beam is only -.020 area (3/4 folds, not
significant over head x fold cells); with 40 children it collapses (-.060 vs the method at 40, 27/32 cells, p 1e-5),
while the method loses only -.012 going from 150 to 40. So the ROAD++ evidence for problem 1 is width robustness,
not a gain at the default width. S1 after the freeze becomes: method vs plain beam at 20 / 40 / 80 / 150 children
(4 variants more than now: widths 20 and 80 for both), no relaxed / no-seeds rows.

## 18. Positioning after the parity finding (2026-12-22; panel of 5 proposals x 3 judges)

The user: the GBM now looks as good as (or better than) the rules; how to position the paper in the αILP / NeSy-π /
GRM line, extended to video and real data, and how to handle the limited annotation types of real data?

Proposals: search (problem 1 as the method), audit (rules reveal artefacts), sim+real (correctness where truth
exists), shift / scarcity (metadata environments, learning curves), concepts (annotations as neural-predicate
vocabulary). Judges (NeSy reviewer, ML area chair, line advisor) agree: spine = search, problem 2 measured via
concepts + a per-onset miss taxonomy; shift and audit as headlines rejected (prior evidence negative or circular).

**One-line positioning.** The value of rules is not higher accuracy (parity with a GBM on ROAD++) but that they produce
an object that can be checked and attributed: the hypothesis. The paper measures the two failures left open by
image NeSy rule learning, amplified in video: "expressible but not found" (problem 1, method) and "not expressible"
(problem 2, measured). Working title: "Expressible but Not Found, or Not Expressible? Learning Temporal Rules from
Images to Driving Video".

**Axes where rules are measured (black boxes have no counterpart or do not move):**
1. Survival of the true rule through the search vs width (SUMO conf2 + V1g, 3 data seeds; CLEVR; random rules
   planted on real ROAD++ atoms) + an exact depth-2 top-k (crowding comes from the objective; re-rank under F1 /
   WRAcc too). ROAD++: area vs width 20 / 40 / 80 / 150 with a size-matched list control (+ nd-40 / ns-40 rows).
2. Per-onset attribution of every miss: search-loss / selection-loss / language-loss (exact <= 2-literal check: no
   precise short rule exists) / perception-loss (the GBM misses it too); validated in SUMO where the missing
   predicate is known. The exact miner serves both 1 and 2.
3. Concept leverage: better predicates help the compact rules (fold 0, older setting: R+T .317 -> .411 with st_*;
   SUMO oracle predicates close 43-49% of the gap for rules, AtomFormer ~0). Call it a compactness effect, not new
   information; confirm on 4 clean folds with a concepts on / off arm (no new code), crossed with width 40 / 150.
4. Interventions fix what survived: one downstream table on conf2 (2 do-pairs; method vs plain beam at narrow
   width; GBM / Transformer with the same pairs). Paper A keeps the rest.
Accuracy: parity at FA budgets after the fair rerun + size frontier vs matched-size interpretable baselines (L1
over rules / atoms, shallow GBM, concept-bottleneck readout = L1 over st_*).

**Limited annotation types:**
- Annotations are vocabulary, not rule supervision: head onsets = targets; other action / location labels only
  train the st_* neural predicates (per fold, own label FAMILY excluded, no track-age input), never atoms. This is
  αILP's design (perception modules trained on annotated attributes, rules over them) with concepts over time.
- No ground-truth rules: correctness claimed only where truth exists (SUMO, CLEVR, planted rules); real data
  carries parity, width robustness and per-onset attribution.
- No interventions on real data: output equivalence sets flagged tied (data cannot separate) vs pruned (search
  failure); interventions only in SUMO.
- Label-timing noise: detection window + event-level scoring. Few heads: pool 8 heads, video-clustered CIs.
- Oracle perception named honestly. Leakage risk: 7 of 8 MovTow rules use st_IncomLane@[20-40) (possibly the
  detector version of the removed label-timing shortcut) -> family-out and no-age detector controls, decided BEFORE
  the per-fold detectors are trained (train both variants then).
- Free appendix: city / time-of-day slices (scripts/city_split.py -> video_env.json; sf 409 / phx 284 / other 105
  segments, day 647 / night 79 / dawn-dusk 72) for budget adherence and per-rule precision spread.

**Line continuity.** αILP (perception modules + beam clause search) -> st_* concepts + width-robust temporal search;
NeSy-π (invention) -> the language-loss onsets and dead-end prefixes are the target list for invention; GRM
(grouping) -> common-fate groups (queues) as future work.

**Kill list (do not claim):** rules more accurate than the GBM (incl. the .621 vs .570 lead); "a few readable rules
match a GBM" (R+T .36; parity needs the ~650-rule noisy-OR list = a rule ensemble); search gain at the default
width; seed slots as headline (unless 3 seeds + V1g reproduce); the fix carries over to images (CLEVR-H3 limit);
CLEVR-H7 queries; young-track avoidance as a virtue (before the E0 log check; no age atom in the language);
'perception-only'; forecasting; shift / small-data as headline (SUMO no small-data gain, PHX R empty, winner's
curse); planted-artefact audit contest; sim-to-real transfer and noise-axis calibration; Gestalt groups before the
freeze; T as a contribution; scalability vs αILP beyond one sentence (paper B).

**Extra work beyond the sec. 17 schedule (~2-3 code days, ~1 server night):** leakage controls (before 12-23);
concepts on / off arm x width in the frozen rerun; miss taxonomy on top of the exact miner + SUMO validation;
size-matched control; concept-bottleneck readout; nd-40 / ns-40; E0 log check; env slices on the per-video hook.
Cut order if late: planted rules -> permutation null -> SUMO taxonomy validation -> concept x width beyond 40 / 150.

**Go / no-go ~01-05 for ICML:** (a) 3-seed survival curves clean and the exact top-k confirms objective-level
crowding; (b) width robustness survives the size-matched control; (c) parity holds under the fair rerun (or the gap
is inside the CI); (d) concept leverage replicates on clean folds without leakage. Otherwise NeSy / KR / IJCAI /
ECML-PKDD journal track / TMLR (check deadlines).

## 19. What an ICML-level positioning would need (discussion 2026-12-22, proposal, not decided)

The user: if the positioning may change, what topic / results would meet the ICML bar?

ICML NeSy / interpretability papers usually have: one claim for a general ML reader (not domain-bound), a formal
result or a surprising well-analysed finding, evidence across domains with seeds / CIs, strong accepted baselines.
Sec. 18 is weak on all four (driving-specific, parity, known pruning operator, one real dataset).

Options:
- **A (recommended): shortcuts are first a search problem** (the user's 12-20 statement, sec. 13). Template:
  Marconato et al., "Not All Neuro-Symbolic Concepts Are Created Equal: Analysis and Mitigation of Reasoning
  Shortcuts" (NeurIPS 2023): definition -> characterisation -> mitigation -> benchmarks. Claim: a symbolic learner
  ends with a shortcut either because data cannot separate (tie) or because the quality-ranked search crowds the
  expressible, separable true rule out with precise shortcut variants; video languages (cuts x windows) amplify the
  second; strict dominance is a safe fix; the remaining ties need few interventions. Titles: "Shortcuts Hide in the
  Search: Why Rule Learners Lose Expressible True Rules, and How to Keep Them"; "Expressible yet Pruned: Shortcut
  Learning as a Search Failure in Neuro-Symbolic Rule Learning".
  Theory: (1) safety lemma with its limits; (2) crowding characterisation - perfectly precise (FP-free) shortcut
  variants form containment chains along cuts and nested windows, chain length ~ |cuts| x |windows|; a noisy true
  rule is excluded by any precision-monotone top-k with k < #variants (exact search too); strict dominance keeps
  only the maximal element per chain, so survivors = antichain width (~ #primitive families), independent of cuts
  and windows (conf2: 634 precise children form 2 containment clusters; true rule rank 1204-1621 by Wilson);
  (3) identifiability - interventions needed to split the kept tie set, certificate when data cannot.
  Results: R1 survival vs width on >= 4 truth environments (SUMO conf2 + V1g, CLEVR-Hans, planted rules on real
  ROAD++ atoms), 3 seeds, vs plain beam / exact top-k / DSSD / RIPPER or CORELS; R2 decomposition of shortcut
  failures into search-induced (fixed with 0 interventions) vs data ties (<= 2 interventions), black boxes with the
  same interventions still fooled (old p7: 31/33 vs GBM+ban 14/33, single seed; rerun frozen); R3 theory matches a
  cuts x windows sweep in SUMO; R4 ROAD++ parity (sanity), width robustness, the label-timing shortcut case.
  CLEVR-H3 class 1 = a second search failure (parent-level crowding), characterised not fixed. Rough odds if done
  well ~25-35% (subjective).
- **B: few interventions identify causal rules** (paper A). Needs chosen interventions >> random / Occam; current
  evidence is against (CLEVR-H7 .971 / .962 / .965); no interventions on real data. Not alone.
- **C: precision-first rule ensembles for rare-event detection at FA budgets.** Only if the fair rerun keeps the
  low-FA lead and it replicates on other event datasets. Unknown, no time. Not recommended.

A keeps sec. 18's structure (problem 1 -> theory + main experiments; problem 2 -> analysis; interventions -> one
downstream table; ROAD++ -> realism check). Extra: theory writing (~3-4 days, Claude), SUMO multi-seed generation
ASAP (duration unknown = main risk), planted rules on ROAD++ atoms (~1 day code), cuts x windows sweep (cheap).
Go / no-go ~01-05: 3-seed survival + decomposition clean and the theory's prediction confirmed -> ICML, else sec. 18
positioning to NeSy / IJCAI / KR / ECML-PKDD / TMLR.

## 20. Two directions from the user (2026-12-22, discussion, not decided)

**(1) What information does a rule learner need? (forecasting / detection with limited real annotations).** The user:
forecasting future actions is regular and rule-like, but which inputs humans use is unknown, and whether the given
annotations can support forecasting is doubtful; this is the first difficulty on real data and could be the
paper's opening. Plan: in simulation find which data are necessary / sufficient for prediction and detection; on
real data use them if available, or predict them with other models and measure the gain.
- Internal evidence: SUMO privileged world features (Car:Jun AP .48 -> .78, distance to the stop line); oracle
  predicates close 43-49% of the gap for rules, ~0 for AtomFormer; box-derived predicates add nothing (re-thresholds);
  ROAD++ forecast [-4,-2) s near chance for every model except AV-Stop (label inputs, old split; never perception-only).
- Related work (web, 2026-12-22): cue analyses (You Mostly Walk Alone ICLR 2022; PIE benchmark WACV 2021 + boxes-only
  Transformer; CAPFI 2024 ego-speed leak; Brain4Cars ICCV 2015 driver camera); privileged information (LUPI 2009,
  Lopez-Paz ICLR 2016, Learning by Cheating CoRL 2019, Roach ICCV 2021, Zhou et al. Sci. Robotics 2019 'which
  intermediate representations matter, then use predicted ones', Gu CVPR 2024 estimated maps); predictability
  (V-usable information ICML 2022, concept completeness NeurIPS 2020); humans (PREVENTION IV 2020: people detect lane
  changes mostly after they start; implicit kinematic cues dominate; turn signals used ~35-50%). Stop-line distance is a
  classic intent feature, so '.48 -> .78' is expected, not a finding. No forecasting result on ROAD / ROAD-Waymo /
  ROAD++ found (only listed as future work).
- Waymo facts: perception v1.4.2 / 1.4.3 TFRecords carry HD maps (lane centres, road lines / edges, stop signs,
  crosswalks, speed bumps, driveways; first frame + map_pose_offset); v2 parquet has NO maps; no traffic-light states
  in perception data. v2 stats has time of day / location / weather. -> real-data ground-truth predicates (distance to
  junction / stop sign / crosswalk, lane relations) are obtainable for ROAD-Waymo videos via the v1.4.x join (download
  cost unknown).
- Novelty if done: (a) simulation-certified minimal sufficient predicate sets per action x horizon WITHIN an
  interpretable rule language, plus impossibility certificates (no rule over V reaches precision p = outcomes
  indistinguishable); (b) an audit of a real annotation vocabulary against that list (no precedent found);
  (c) real ground-truth upper bound (Waymo map + 3D + pose) next to estimated predicates. Claim shape: 'forecasting
  failure on ROAD++ is information-limited, not model-limited' (V-information with the rule class as V; recovered by
  Waymo predicates; partly by estimates; residual = unobservable intent). Risks: circularity (injected rules -> use
  SUMO's native driver / junction models, several rule sets); 'just LUPI / feature ablation'; sim vs real predicate
  definitions; rules weaker at long horizons (SUMO: AtomFormer gap grows with the window) - the claim is about
  information, not rule accuracy.

**(2) A confounding metric to steer which parents are extended (foundational; main contribution only if it works).**
Kandinsky example: true concept 'two objects close'; an over-represented colour gives ~0.8-precision colour rules
that are extended and hard to filter.
- Known: screening-off measures (Koller & Sahami ICML 1996 Markov blanket; IAMB / HITON JMLR 2010; CMIM / JMI;
  Jakulin & Bratko interaction information; PID, Halder et al. TMLR 2025 spuriousness); ties = information
  equivalence / multiple Markov boundaries (TIE*, Statnikov et al. JMLR 2013); pattern-mining redundancy (minimum
  improvement, self-sufficient itemsets, PNSR) compares only sub- / supersets, never across families, so a
  colour-rooted branch is never pruned; DSSD ignores the target; closest steering: Causal Decision Trees (TKDE 2017),
  reliable causal rules (SDM 2021, user-given adjustment set). Not found: a confounding measure used to allocate beam
  slots / gate extension.
- New if done: family-level screening-off over a temporal language; gating extension; three outcomes - one-way
  screening-off = proxy (data can fix: search problem), mutual screening-off or no stratum overlap = tie (needs
  interventions / certificate), neither = complementary or both proxies of a missing family (trigger for invention).
- Metric draft: coarsen family F; retained ratio R(A|B) = I(A;Y|B~) / I(A;Y) (bias-corrected, conditional
  permutation p, event-level counts, clip block bootstrap); overlap O(A|B); gate = Mantel-Haenszel OR of the parent
  stratified by B~ (CI contains 1 -> do not extend, small reserved quota). Caveat: in clean synthetic data
  (Y = f(B*)) screening-off is trivial; real failures come from B at the wrong cut / window, NOISY B (residual
  confounding: the proxy keeps CMI > 0 - exactly conf2 eps > 0, where no observational measure can separate proxy and
  cause; that boundary is the identifiability limit), positivity failure, higher-order screening (B & C).
- Test: controlled grid (Kandinsky-like + SUMO: proxy strength, noise, positive rate, N, cuts) -> AUROC of the labels;
  search ablation at matched width (plain / DSSD / productivity / gate) on true-rule recovery and flipped tests;
  negative controls; ROAD++ matrix descriptive.

## 21. Leaning the paper towards causality (discussion 2026-12-22, proposal, not decided)

The user: if causality is added, how, and how to steer the paper towards it?
- We already have causal pieces under other names: shortcut = spurious (non-parent) rule; do(distractor) resimulation
  = intervention; 'find or prove indistinguishable' = identifiability certificate; `--pr_envs` = invariance;
  missing predicate = causal insufficiency of the vocabulary (latent variable). Leaning = formal lens + theory +
  causal baselines, not a new module.
- Proposed spine ('proxy, tie, or missing'): three causes of a shortcut rule, each with a diagnosis and a remedy.
  (1) proxy = non-parent family screened off one-way by the parent family -> observationally identifiable; if the
  learner still ends with it, the failure is SEARCH (crowding by proxy variants along cuts x windows; direction 2 /
  sec. 19 A). (2) tie = mutual screening-off / no overlap -> observational equivalence class; needs interventions or
  a certificate. (3) missing = vocabulary not causally sufficient (latent driver; noisy B as in conf2 eps > 0 is the
  boundary) -> information audit (direction 1) + predicate invention. Theory: temporal SCM over atom families
  (assumptions: temporal order, Markov, faithfulness, sufficiency w.r.t. V - all stated, all violated somewhere in
  driving); prop. 1 one-way screening-off identifies proxies + safety of strict dominance / gating; prop. 2 mutual
  screening-off -> non-identifiable, one cutting intervention per tie group suffices; prop. 3 insufficiency signature.
- Prior work found 2026-12-22 (must cite, kills some novelty): Kleinberg & Mishra UAI 2009 / Kleinberg 2012 book -
  causes as temporal-logic formulas with time windows, eps_avg = mean over other prima facie causes x of
  P(e|c&x) - P(e|~c&x), FDR -> essentially the direction-2 metric; Hamalainen & Webb 'specious rules' (prune rules
  whose dependence vanishes given a more general rule); Invariant Causal Set Covering Machines (arXiv 2306.04777,
  rule learner + ICP-style CI pruning of non-parent rules, tabular); de Haan et al. NeurIPS 2019 'causal confusion'
  (driving, brake light vs pedestrian, targeted interventions, neural); also ICP / IRM, PCMCI, Marconato reasoning
  shortcuts, BISCUIT / CRL (pixels -> causal variables), MECD / CLEVRER (video causal QA). Remaining novelty: these
  test a fixed candidate set; ours = in rich temporal languages the parent is often identifiable yet pruned by search,
  plus the three-way decomposition measured on video, plus the vocabulary-sufficiency audit on real data.
- Own evidence against a strong intervention claim: chosen interventions ~ random ~ Occam on CLEVR-H7
  (.971 / .962 / .965) -> do not claim intervention efficiency.
- Real data: no interventions; only invariance across natural environments (Waymo location / time of day / weather
  metadata, leave-one-env-out) and the sufficiency audit; claim 'consistent with', never 'identified'.
- Titles: 'Proxy, Tie, or Missing: A Causal Diagnosis of Shortcut Rules Learned from Video'; 'Identifiable yet
  Pruned: Shortcut Rules as Search Failures in Temporal Rule Learning'.
- Extra cost over sec. 19 A: theory (~3-4 days), baselines eps_avg filter / specious pruning / ICP on atoms
  (~2-3 days code), screening-off matrix; experiments reuse conf2 / V1g / CLEVR-Hans + SUMO multi-seed.

## 22. Interpretability: predicate invention after the search (proposal 2026-12-22, not decided)

The user: after the search, invent predicates to improve interpretability - merge rules, replace literals by new
predicates, so that fewer rules over higher-level predicates describe the head.
- Evidence of redundancy (fold 0, d3hpssofcnlx, R + list, text-level): Car:MovAway 1937 rules, 990 distinct literals,
  217 stems (primitive without cut / window); self:acc>c in 1235 literal tokens, self:opening>c 635. Car:Stop 442 rules,
  self:v_obj<c 452 tokens; Car:Brake 664, self:dec>c 613; Car:TurRht 207 rules, self:yaw_r>c 214; AV-Stop 894, headway
  veh.v:{hw>=c} 476 + 242; AV-Mov 737, hw<c 313 + 144 + 137. Each head = 1-3 core concepts in many cut x window
  variants + varying context literals.
- Language already has slots = disjunctions of atoms and core & theta-of-evidence (m-of-n); an invented predicate =
  a named, reusable slot or conjunction.
- Plan (layer on the finished run; the search unchanged):
  1. variant predicates: one stem's cut x window variants -> the union that keeps the rules' val precision
     (e.g. accelerating = acc>{0.5..2}@{[0-2 s)});
  2. synonym predicates across stems: literals interchangeable in context (r[a -> b] stays precise in many rules) and
     overlapping on positive rows (NeSy-pi: cluster by evaluation) - e.g. opening / shrinks = receding;
  3. merge: rules equal after 1-2 -> one rule; rules differing in one slot -> common & OR(slot) when the slot recurs;
  4. motif predicates: conjunctions shared by many rules (e.g. was stopped & accelerating = pulling away);
  5. selection by description length (rule literals + predicate definitions once) under a val constraint (matched
     recall at the budgets within eps of R + T + list), greedy cover on val onsets; test once;
  6. names from a primitive glossary (acc> speeding up, opening> gap growing, seq:Brake->Stop braked to a stop).
  Reported: rules, invented predicates, literals per rule, rules firing per alarm, share of literals that are invented,
  matched recall / area vs R + T + list and GBM; later a cross-head predicate library (same predicate in MovAway and
  AV-Mov). Principles: data-driven only (no hand predicate), val-chosen, general over heads.

## 23. Is the shortcut-removal direction still viable? (discussion 2026-12-21, assessment, not decided)

Question (user): predicate invention is not a main contribution (sec. 22 results: 12x fewer rules at equal budget recall on 5/7 heads, AP -.045, explanations not shorter, 0-26% predicate reuse); is shortcut removal still promising, or is all evidence weak?

Strongest evidence the project has (all synthetic, flipped test @0.25 FA/min, benchmark_envs sec. 3):
- V1 rho 1: rules + 2 do-pairs 1.00 / 1.00 / 0 FA; GBM 0 / 0 / 1.53 FA; Transformer 0.12 / 0.15 / 1.61 FA (fooled). V1g fooled at R_s 1 / 0.8, method flip FA <= 0.06. V2 (natural common cause: light phase) works with noise.
- E1 rho 1 eps 0.1: .951 / .917 / .13 vs GBM .791 / .917 / .66.

Weak points (a reviewer will find each):
1. The fix is a ban, and the ban transfers: GBM+ban and former+ban reach the same level (V1 eps 0: GBM+ban 1.0 / 1.0 / 0; former+ban .994 / 1.0 / .01). So the contribution is not "rules beat NNs under shortcuts" but "the rule representation tells WHICH family to test, with 2 resimulations".
2. Query choice does not matter on CLEVR: H3 Occam with 0 queries = 1.000 (the fix came from the wider hypothesis set); H7 chosen .971 vs random .965 vs Occam .962. Our "few informative interventions" claim is unsupported there.
3. The benchmarks are ours and injected; B1 / B1b barely confounded (CS 0-.07); single data seed; at eps > 0 the method trades recall (V1 eps .1: .611 vs GBM+ban .904).
4. Interventions need a simulator; ROAD++ has none, and the R1 case study is old-setting, with a non-selective audit (15/18 shortcut, 6/8 natural runs flagged).
5. Prior work: XIL / NeSy XIL (Stammer 2021), causal confusion (de Haan 2019), active causal discovery, invariance (ICSCM). The "rules + oracle queries" story is close to NeSy XIL with a generator oracle.

What would make it a main contribution (needs all of 1-3):
1. The selective part as the claim: given the same intervention budget k, rule-guided queries vs (a) random do-pairs, (b) GBM / Transformer saliency-guided bans (SHAP top families), (c) invariance (multi-env) without do; curves over k at 3+ data seeds. If rule-guided does not beat SHAP-guided at small k, the direction has no core.
2. Find-or-certify: without interventions, report the observationally tied hypothesis set (Rashomon set over rules) with a certificate; NNs cannot give it. Measure: the true rule is in the reported set in 100% of runs (search never loses it), set size, and k needed to collapse it.
3. One non-ours benchmark (CLEVR-Hans7 with a query-count curve where Occam fails, or a public driving simulator).

Rough odds: a narrower paper "certify or resolve shortcut ties with k interventions" has a real chance IF item 1 is positive; it is the only direction with a clean positive signal. If item 1 is negative (SHAP-guided as good), the direction collapses to "ban helps any learner", which is not new.

Update (user, 2026-12-21): discovering the shortcut is the rule model's own property; giving its ban to the GBM is not a fair competitor. Agreed reframing:
- GBM+ban / former+ban = "the rules' finding transfers to any learner" (an extra, not a baseline row).
- Fair baselines with the same k interventions: (a) GBM / former + the do-pairs as data (exists: V1 rho 1 eps 0 GBM+data .217 / .204 / 1.13 FA, former fooled too: the same data does not help a black box); (b) black box + post-hoc discovery (SHAP / permutation importance picks the suspect family, the same do-pair verification, then retrain without it). (b) is what reviewers will ask; if it finds the shortcut as reliably with the same k, discovery is not specific to rules.
- Discovery metrics: shortcut flagged (P / R over environments and seeds), true cause wrongly flagged, interventions used, final flipped-test FA.

Update 2 (2026-12-21): with the reframing, the existing results CAN carry the main claim "rules discover the shortcut and, with k = 2 interventions, remove it; black boxes given the same interventions as data stay fooled" (V1 rho 1: rules 0 FA vs GBM+data 1.13 / former 1.61; E1 eps .3: .863 / .619 / .27 vs GBM+data .632 / .423 / .67). Main-contribution status depends on closing: (1) black box + SHAP discovery with the same k (the obvious reviewer baseline); (2) 3 data seeds and one consistent method version (several cells are old rule language, p7 reruns / OOM reruns open); (3) recall cost under noise reported honestly (V1 eps .1: .611 vs no-int .904); (4) B1 / B1b not used as confounded benchmarks; CLEVR reported as "fix with few queries", not "queries beat random".

Decision (user, 2026-12-21): main claim = "the rule model discovers the shortcut by itself and removes it with k = 2 resimulation interventions; a black box cannot discover it by itself and stays worse than the rule model that found it". The second half needs the SHAP-discovery baseline as evidence.

Result 2026-12-22 (first black-box discovery run, benchmark_envs log): GBM + grouped permutation importance ranks the distractor's class first in 22/24 runs (the two misses: V2 eps 0, where the GBM is not fooled). The claim "black boxes cannot discover the shortcut" fails at the class level. What can still differ: (a) the outcome after the same ban (old gban cells: the GBM stays worse than the rules, e.g. V1g .58 / .99 / 1.05 vs 1.00 / .99 / 0), (b) whether to intervene at all (the rules' audit requests nothing where no competing explanation exists), (c) finer targets than a class (which entity / which binding) where cause and shortcut share a class (V1 / V1g) - today the do-pairs fix the entity for both.

Result 2026-12-22 (bb_c): after the same ban the GBM stays worse at val thresholds in V1 / V1g / E1 / V2 eps .3 (rules ~0-0.27 FA vs GBM 0.4-1.05), but with a test-chosen threshold the banned GBM gets to 0.12-0.2 FA in V1 / V1g and 0 in V2: the remaining gap is largely the GBM's threshold not transferring from the confounded val to the shifted test (its scores shift; the rules' binary firing does not). Defensible claim: "with the same interventions and val-chosen operating points, the rule model removes the shortcut (near 0 FA) while the black box keeps 0.4-1 FA/min"; the mechanism (calibration under shift vs residual shortcut use) must be stated, and the GBM log-odds readout fix applied first.

Discussion 2026-12-22 (user): the main difference is not accuracy but debuggability - rules can be read, a problem can be located and a rule edited and re-checked; a GBM only shows behaviour. Notes: (1) on the shortcut benchmarks the rules are also MORE accurate in behaviour (GBM better only in V2 eps .1); on ROAD++ observational detection they tie. (2) "Interpretable -> debuggable" is the classic argument (Rudin 2019); a reviewer needs it measured: locate (audit flags the competing explanation), fix (edit / ban), verify before deployment (read R: the true rule), vs a GBM + SHAP (finds the class, but the fix does not transfer to its operating point and cannot be verified by reading). (3) Video: the benchmarks are symbolic atoms from simulated video; what is video-specific must be made explicit - temporal rules (windows, sequences, onset anticipation at FA/min), tracked entities and entity-level counterfactual edits (delete one agent's boxes / resimulate), temporal shortcuts (cue present at the onset vs cause in the past, V4). Either frame the paper as temporal event rules from driving video (SUMO controlled + ROAD++ real, R1 case study) or as rule learning on symbolic event streams (video as the source only, cf. NS-TPP ICML 2024).

Discussion 2026-12-22 (user): on real data we cannot know what would happen if a factor were added / removed (the ego's and other agents' reactions). Agreed split: (a) R1 confounding is made by SELECTING real clips (no clip is edited; every label is the real outcome); its assumptions are "D is not a cause" (check: brake rate with / without D on the natural data, per scene type) and "the selection adds no other correlation" (check: atom distributions of the selected vs natural clips); (b) box deletion is NOT a counterfactual (others may react to D) - use it only to find which atoms describe D, never for an outcome; (c) on real data the verdict "D has no effect" comes from a human (one query, as XIL), not from an intervention; only SUMO gives true counterfactuals (resimulation). Paper: causal claims on SUMO; ROAD++ = selection-made shortcut + human verdict.

Discussion 2026-12-22 (user), two objections to selection-made shortcuts on real data, both accepted: (1) a brake cause can be one of many and act jointly with other objects; equal brake rates with / without D do not show D has no effect (interaction, cancellation) - non-causality of D is not identifiable from real observational data, so R1 cannot validate shortcut removal; (2) the designer chooses D by correlation, i.e. knows the shortcut; any baseline may use that oracle (ban D, group reweighting / GroupDRO with D as the group) - leakage. Consequences: shortcut claims only where counterfactuals exist (simulation); real data (ROAD++) for detection quality, readable rules and audit candidates, not shortcut validation. The same leakage exists in SUMO today: the do-pairs delete THE distractor entity (the benchmark knows it); for a leak-free claim the method must choose which entity / class to intervene on, with resimulation of any chosen agent, and the budget counts every request.

## 24. Real-to-sim loop: learn on real video, verify and use the rules in simulation (proposal 2026-12-22, user; not decided)

What real data can give: regularities of real driving as observed (associations under real perception noise), detection quality, readable candidate rules and audit candidates - not causal validity. Proposal (user): learn rules on ROAD++, then test them in SUMO: (1) open-loop transfer - do the ROAD++ rules hold on SUMO videos, and do they follow the cause under resimulated counterfactuals (do-pairs); (2) closed loop - the rules drive the ego in SUMO (via TraCI, as the GT-rule injection does), metrics: collisions, red-light / yield violations, unnecessary stops, progress; the same for a GBM policy and the SUMO driver. Link: causal confusion (de Haan et al. 2019) - shortcut policies look fine open-loop and fail closed-loop; closed loop reveals shortcuts without real-data counterfactuals, and a rule failure can be read and fixed. Risks: (a) shared language - only atoms computable identically on both sides transfer (A-tagged: 3D gaps, speeds, TTC, light state; not 2D box size or the ROAD++-trained st_ detectors); (b) SUMO's driver model is not real behaviour - sim checks agreement with traffic mechanics, not human subtleties; (c) online atom computation for closed loop (windows need history) is new engineering; (d) deadline 2027-01-14. Staging: stage 0 open-loop transfer with existing tools; stage 1 closed loop only if stage 0 shows transferable rules.

### 24a. Real to sim, step 1: language alignment audit (2026-12-22)

Literals of the ROAD++ main-setting list rules (d3hpssofcnlq, fold 0, 8 heads, top 50 rules each; 1152 primitives):
- 3D metric ~48% (hw 156, v_obj 87, acc 86, dec 61, latm 34, opening 30, z 29, lat_out/in 30, ttc 12, closing 10, ...): ROAD++ = Waymo lidar boxes + ego pose (wod3d npz); SUMO: no producer yet.
- detected states ~24% (st_* 159, seq 122): ROAD++-trained state detectors on 2D box-track features; SUMO: apply the same models (no retraining).
- 2D box ~15% (h 43, bottom 29, off 28, size_steady / grows / shrinks 58, tau 10): same code; the SUMO camera mirrors ROAD++ (1920 x 1280, HFOV 50 deg, 2.0 m).
- heading ~13% (yaw_r / yaw_l 112, hd_* 37): Waymo lidar box heading; SUMO: vehicle angle (same npz column).
- tl ~1%, ego ~0.3%. Subjects: self 636, veh 390, ped 112.
Gaps: G1 SUMO world -> wod3d-format npz (range <= 75 m like the lidar labels); G2 the ROAD++ run's quantile geo cuts fixed on SUMO (atom names carry the cut values); G3 the ROAD++ state detectors applied to SUMO videos; G4 head semantics (SUMO labeller vs ROAD++ annotators: onset rates / definitions); G5 a rule-transfer evaluator (ROAD++ R + list on SUMO videos). Then a method-free check per family: atom rates / quantiles on ROAD++ vs SUMO. Target sumo_ped_l2.

### 24b. First real-to-sim result (2026-12-22)
Language (G1-G3) aligned; head semantics (G4) aligned for turns and Car:Stop, shifted ~1 s for AV-Stop, different for AV-Mov / MovAway / MovTow / Car:Brake; onsets 2-9x denser in SUMO. Rules learned on ROAD++ applied to SUMO without relearning (G5): R keeps its event precision on all 8 heads (.54-.91) and its recall on 6; the AV-Stop recall drop is explained by the label shift. Rules learned in SUMO are better (recall), as expected. Before this is a claim: (1) a chance level per head (random alarms with the same episode statistics), (2) a wrong-head control (rules of head A on head B should fall to chance), (3) noisy-OR list (rerun the ROAD++ references with rules_export), (4) a GBM trained on ROAD++ applied to SUMO in the same way (does the rule model transfer better than the black box?).

Update 2026-12-23 (24b controls done): chance level and wrong-head control both pass - transferred R precision is above the q95 of shifted alarms on all 8 heads, frame AP 1.9-21x the positive share, and in the 8 x 8 wrong-head matrix each head's own rules are the best cell of its row while other heads' rules sit at chance (small excess only between related heads: Brake -> Car:Stop, turns -> MovAway). Remaining for a claim: (3) noisy-OR list, (4) the GBM transferred the same way.

Update 2026-12-23 (rules vs GBM transfer): mixed. Transferred frame AP: GBM higher on the 2 ego heads, Car:Stop, MovAway; rules higher on MovTow, TurRht, TurLft, Car:Brake. Share of the SUMO-native AP kept: rules .62 vs GBM .50 on average, driven by the Car heads where the GBM keeps .11-.42. The GBM is the stronger learner in-domain on both datasets for most heads. A claim 'rules transfer better' is not supported in general; supported per head for Car:Brake (the GBM leads on ROAD++ and natively on SUMO but falls behind after transfer). Open: CIs (bootstrap over videos), more folds, why the GBM loses on turns (hypothesis: it leans on heading atoms whose rates shift most, ratio 2.34).

### 24c. 'GBM is the better learner - do we need the neuro-symbolic model?' (discussion 2026-12-23, not decided)
User question after the transfer result. Assessment: for prediction alone, no - the GBM on the same atoms wins in-domain on ROAD++ and SUMO (and AtomFormer / GBM won earlier comparisons). But the GBM is not a pixel black box: it runs on our symbolic language (primitives, state detectors, 3D atoms), and the real-to-sim transfer of BOTH models exists only because that language is aligned by name (G1-G3). So the comparison is rules vs GBM over the same symbols; the language is the shared neuro-symbolic part. What only the rules give must be shown by outcomes, not asserted: (a) per-rule verification in simulation (each transferred rule checked, also under counterfactual resimulation; the GBM can only be checked as a whole), (b) a repair loop - rules that fail verification are dropped / fixed and the repaired model does better on a held-out target than the GBM can be made to without target labels, (c) shortcut removal (k=2: rules end with the true rule everywhere; the GBM with its own discovery stays worse at val thresholds, but an oracle threshold closes much of that gap - partial). Evidence so far: accuracy GBM; transfer kept rules .62 vs .50 (mixed per head); shortcut partial; readability qualitative (5-20 R rules vs 5-7k GBM features). Proposed decisive experiment: sim-verified rule repair (b), compared with the GBM given the same verification budget.

### 24d. One model: GBM learning + rule transparency + the atom language (user proposal 2026-12-23, not decided)
User: integrate the GBM's learning ability, the rules' transparency and the neuro-symbolic atom framework into one model that keeps the GBM's accuracy and the rules' interpretability. Assessment: feasible as a measured trade-off, not both at 100%. R + T already is a seed of it (T is an HGB on R's armed frames). Proposed design - rules give the reason, the GBM decides: (1) explained alarms: a precise rule (R or a list rule with stand-alone precision >= P_min, fixed a priori, e.g. .5) fires AND the GBM confirms (GBM >= g1) - the rule gates, the GBM can only veto / time; (2) unexplained alarms: no precise rule fires, GBM >= g2, flagged 'no rule', share capped; (g1, g2) per budget on val under a transparency cap X (share of alarms explained) -> an accuracy-transparency curve (X = 100 / 95 / 90 / 80 / 0 %). Per alarm: 'rule r (alone right p of the time) fired; model confidence q' or 'no rule (model q)'. Loop: the GBM's disagreements are the symbolic to-do list - vetoes -> missing exception literals, unexplained alarms -> missing predicates (predicate invention) -> the unexplained share shrinks. Pitfalls: post-hoc rules for GBM alarms are not faithful (rejected); gating by weak list rules (p ~ .05) makes transparency cosmetic (hence P_min and the precision of the explaining rule reported); the unexplained part is a patch, consistent with sec. 'concise rules, imperfect predicates' only if flagged and fed to predicate invention; hybrid interpretable models exist (hybrid rule sets, RuleFit, EBM) - novelty must come from the video atom language, the invention loop and per-rule sim verification. Support in the data: ROAD++ frame AP rules vs GBM are complementary (rules .37-.39 vs GBM .09-.15 on MovTow / turns; GBM ahead on the ego heads, Car:Stop, MovAway, Brake); in real to sim the rule part keeps more and is verifiable. Must show (clear-effect rule): near-GBM accuracy at budgets at a high explained share, else not kept.

### 24e. How can the rule model beat the GBM? (discussion 2026-12-23, not decided)
Assessment: on the same atoms, i.i.d. and with ample data the GBM's hypothesis space contains the rules (trees express conjunctions, boosting adds them) -> the rules can at best tie; chasing that turns the rules into a worse GBM and needs metric-targeted tuning. Rules can win where the data do not determine the answer and their prior (few, precise, checkable conditions) is worth more than flexibility. Evidence in hand: (1) rare events: on ROAD++ the rules win frame AP exactly on the three rarest Car heads (TurLft 148 onsets .27 vs .15, TurRht 161 .39 vs .09, MovTow 212 .37 vs .13) and lose on the frequent ones (420-610 onsets; exception AV-Stop, 229, ego); on SUMO (2-9x denser onsets) the GBM wins natively on all 8 -> hypothesis: data efficiency, test by learning curves (train videos 10/25/50/100 %, val / test fixed, GBM hyperparameters chosen on val at each size). (2) strict FA budgets: ROAD++ @.25/min the rules win 5 of 8 heads (Car:Stop .23 vs .14, MovTow .65 vs .30, TurRht .68 vs .51, TurLft .63 vs .50, Brake .27 vs .06), @1/min near tie (3:5, most gaps <= .1) - but first check whether the GBM is held back at strict budgets by its val threshold grid (quantiles up to .9995) or tied top scores (the '-' cells of the transferred GBM @.25); if so that edge is an artefact. (3) shift: rules end with the true rule; GBM worse at val thresholds, oracle thresholds close much of it; real-to-sim zero-shot (no target labels) is a tie (checked 2026-12-23) -> not decisive yet. (4) things the GBM cannot do: per-rule verification, repair without data (24c), k=2 shortcut removal, composition of known factors in new scenes. Plus: narrow the i.i.d. gap through generic primitives found from GBM-only detections (--pr_gap_cases), and the hybrid (24d) as a system-level win (to be reported as 'our system', not 'rules'). Candidate claim: 'for rare events, strict false-alarm budgets and shift, verifiable rules beat the GBM; on frequent events the rule-gated hybrid matches it with reasons'. Proposed order: GBM threshold-grid check / fix -> learning curves -> hybrid -> composition / sim repair.

### 24f. 'If the GBM is more accurate, why not use it for video reasoning? Where is the SOTA?' (discussion 2026-12-23)
Answer: our GBM is not a video model - it only works on our atom language (detection / tracking, 3D, state detectors, predicates); 'GBM video reasoning' = our framework + a GBM head, and for fixed labels with ample data that head is the right choice (say so). What it cannot do: faithful reasons, what-if (it learns correlation; rules can be resimulated), new questions without new labels, per-component verification / repair; weaker on rare events / strict budgets / shift. SOTA snapshot (web, 2026-12-23; self-reported, benchmarks not comparable): general video LLMs - Video-MME-v2 best 49.4 vs experts 90.7; VIKON (2026-12) >30 points below humans when video conflicts with world knowledge; CausalVQA humans 84.8 %, models far lower on anticipation / hypothetical; DriveBench (ICCV 2025): driving VLM answers often come from text priors, not the images (text-only > 90 % on part of the data). Driving VLAs: Alpamayo-R1 (chain of causation + trajectory; reasoning judged by an LLM critic, internal data); a 2026 survey names faithful reasoning-action coupling, grounding, closed-loop reliability and safety verification as the central obstacles. Narrow tasks: accident anticipation ~90 % AP on DAD (curated clips, not comparable to FA/min); ROAD++ challenge 2024 atomic activity 69 % mAP, agent detection 30.8 % video-mAP; our task (action onsets 0.2-2 s ahead at FA/min budgets) has no public SOTA number. Implications: position on faithfulness / grounding / verification, not accuracy. Gaps: (1) every black-box baseline we have (GBM, AtomFormer, PrimFormer, LSTM, GNN) runs on our atoms - no end-to-end pixel video model or VLM on the same heads; reviewers will ask; (2) rules + residual network for next-event prediction exists (RUNES, arXiv 2610.31114, event sequences, not video) -> the hybrid of 24d is not new per se.

## 25. Main line: faithful, grounded, verifiable video reasoning (user decision 2026-12-23; direction / title proposal)
Thesis: reasons for a driving-video prediction should be faithful (the stated reason is what decides), grounded (each reason points to agents and moments computed from perception) and verifiable (each reason can be tested on held-out data, in simulation and by interventions, and repaired). We learn such reasons as rules over perception-grounded, invented predicates from real video and verify them in simulation.
- C1 faithful: the firing rule IS the decision (deletion of the rule removes the alarm). New experiment: per alarm, deletion / sufficiency test of the rules vs a post-hoc attribution of the GBM (remove its top attributed atoms - does the alarm vanish?). By construction the rules score 1; the point is the GBM's unfaithfulness rate at a small accuracy cost.
- C2 grounded: perception-only atoms on ROAD++ (done, --pr_no_labels), same atoms on SUMO (G1-G3 done). New: cause object identification against but-for truth in SUMO (why_eval.py exists since 2026-12-02, no result logged); a small human check on ROAD++ (rule_viz renders of ~50 alarms: is the named agent there and in the stated state?).
- C3 verifiable: real to sim done (head-specific transfer above chance on 8 heads, own rules best in the 8 x 8 matrix); shortcut removal with k = 2 done (V1 / V1g / V2 / E1; caveat oracle thresholds). New: counterfactual check of each transferred rule in SUMO (intervene on the entity the rule names) -> verified / refuted rules -> repaired model.
- Cost (honest): rules vs GBM at strict budgets (after the GBM threshold-grid check), AP on frequent heads.
- Cut / optional: new shortcut envs V4 / M1, predicate invention v3, closed loop (future work), learning curves, hybrid, pixel / VLM baselines (a VLM-rationale grounding comparison would fit C2 if time).
Title candidates: 'Trust, but Verify: Faithful and Grounded Rules for Driving-Video Reasoning, Checked in Simulation' (recommended); 'Reasons You Can Check: Learning Faithful, Grounded Rules from Driving Video'; 'From Real Video to Simulation: Learning Verifiable Rules for Road-Event Anticipation'.

### 25a. C1 protocol: is the explanation the decision? (design 2026-12-23, code faith_diag / --pr_faith)
- Unit: an atom; falsifying a literal = setting its atom to the other value; the empty scene = every atom 0. Each system explains its own test alarms (first frame of an alarm episode) at its val operating point of a budget (1 and 0.25 FA/min).
- Tests (ERASER-style, made stricter): suff 0 = the explanation alone raises the alarm; suff ctx = inserted into held-out contexts in which the system does not alarm, it raises the alarm (is it the reason whatever else holds?); comp = falsifying it removes the alarm; del = fewest atoms whose falsification removes it.
- Rules: the firing rules (list: the fewest whose noisy-OR score reaches tau; R + T: the R rules that armed the corrector). A list alarm's explanation is sufficient in every context by construction (a firing rule fires whatever else holds; the score only grows); an R + T alarm depends on the corrector (a black box on context) - measured, an honest weak spot of R + T.
- GBM, three post-hoc explanations: occlusion top-k (the usual attribution); greedy smallest present-atom set raising the alarm in the empty scene; anchor (as Anchors, Ribeiro et al. 2018: the fewest literals, negations included, raising the alarm in >= 95 % of separate fit contexts) = the strongest post-hoc baseline. Why the anchor: the toy test showed the empty-scene greedy explanation never contains negations (free in the empty scene) and so fails in other contexts - too weak a baseline to be fair.
- Expected shape: rules small and exact (list), GBM anchors larger and below 1 on held-out contexts; comp shows overdetermination (several firing rules / GBM evidence spread over redundant atoms). Caveat: atom-level flips can create inconsistent atom combinations (nested cuts / windows) for both systems; object-level deletion is C2.
- (2026-12-23, first result; benchmark_envs) List alarms: the stated rules are sufficient in every held-out context (1.00, 2-7 atoms). GBM: on the complex heads (stop, brake, AV-Mov, MovAway) most alarms have no sufficient reason of <= 30 literals; on the simple heads (turns, MovTow) its anchors are compact (3-5) and nearly as sufficient (.90-.96) - the faithfulness gap is largest where the decision is complex. Comprehensiveness does not separate the systems (one atom removes most alarms of both). The weak spot is T: R + T alarms .45-.62 at budget 1, and at .25 the val-chosen operating point is R + T on 5 / 8 heads (sufficiency down to .04). Proposal: the paper's faithful system = rules only (R alone or the list); R + T is reported as the accuracy variant, the gap between them = the price of faithfulness (run pending).

### 25b. Our system, not a GBM race (user 2026-12-23)
User: why compare everything with the GBM and give it all our designs - then the design of the whole pipeline is ignored; our design is one system that solves the problem. Agreed: G5 (GBM transfer), the GBM anchors in C1 and the planned GBM version of why_eval all hand the black box our pipeline (atoms, alignment, tests), so only the last layer is compared and the paper reads as a trade-off paper ("GBM more accurate, rules more interpretable").
Evaluation from now on: (1) the system against its own goals, absolute and against truth - C1 its explanations are the decision (rules only: sufficient in every context), C2 cause objects vs injected / but-for truth, C3 rules verified / refuted / repaired in simulation, shortcuts found and removed with k = 2; (2) the design through ablations of our own components - the ROAD++ ladder d3 -> h -> ss -> o -> f -> c -> n -> l (existing runs), predicate invention, binding, the real-to-sim alignment, interventions, and internal variants (rules only vs R + T: T buys timing accuracy and breaks faithfulness); (3) accuracy: our system at FA budgets, competitive. Proposed (not yet confirmed by the user): at most one external system-level reference per claim (one black-box accuracy row; one "black box + post-hoc explanation" row in C1), the rest (GBM transfer, anchors detail, grid check) in the appendix. Stopped: GBM version of why_eval (C2), GBM in the C3 counterfactual checks.
- (2026-12-23, user, clarification) GBM and other baselines may be compared - but not by putting everything we designed onto another model and then saying that model is better. A component of the system is important for a function; it can be implemented in different ways with different effects (e.g. GBM vs rules as the reasoner); the whole system solves a new problem, reasoning on video. -> Tables are organised by component: per component its function and the alternative implementations (reasoner: rules / GBM; timing: T / none; language: ladder steps; grounding: the rule's bound agent / post-hoc object attribution), each row labelled "rest of the system unchanged". Existing results read this way: reasoner = GBM is more accurate on AV-Stop / AV-Mov / MovAway, reasoner = rules makes the explanation the decision (C1) and keeps more after real-to-sim transfer (.62 vs .50 of native AP); the language ladder shows what the system's language gives to either reasoner.

### 25c. Are rules suited to deeper reasoning? (user guess 2026-12-23, not decided)
User: rules should suit deeper reasoning (a guess); a deeper problem, e.g. completing a complex task, would be good, but the real dataset does not support it.
Assessment: depth alone is not the advantage - our own 2-hop brake cascade (cascade.py, SUMO v8, 2026-12-02) lost, composed rules AP .415 vs AtomFormer .742, because the 2-hop case was common in training and the black box learned it directly ("rules can only win where the multi-hop case is absent from training"). The testable version: rules win on composition beyond the training data - (a) intermediate concepts learned where data is plentiful (agent heads: every car is an example) reused for a target with little data (the ego head: one per video), (b) new combinations / longer chains at test, (c) each step checkable on its own (C3), (d) the learned rules used for a task they were not trained for.
Real data supports the pieces, not the complex task: ROAD++ has agent-level and ego-level events -> 2-step chains with learned intermediate predicates (the 2026-12-16 TODO: the R of every agent head as p:<head> atoms in every head's language, --pr_cascade path; SUMO L2 2026-12-06: +0.02). The complex task belongs in simulation: learn the pieces on real video, compose them in SUMO (multi-hop chains, later closed loop) - the real-to-sim line. Fits the component framing (25b): component "intermediate predicates", implementations none / rules / GBM features; measure accuracy vs train size, explanation depth, per-step verification.
Proposal for the January paper: at most a short ROAD++ pilot after C2 (AV-Stop, AV-Mov with p: atoms from the Car heads; 25 / 50 / 100 % of the ego's training videos); the closed-loop complex task as the next paper.
- (2026-12-23, C1 rules only) The rules-only system is faithful on all 8 heads (1.00, 2-8 atoms at budget 1) and costs nothing on average against R + T + list (frame AP .353 vs .352; the one clear loss Car:Stop budget-1 recall .40 vs .51, the corrector's hold). Component reading: timing T = no accuracy, breaks faithfulness -> drop it (proposal to the user); a faithful persistence (alarm held H frames after a rule fired: monotone, sufficient by construction) could recover Car:Stop - but its val FA did not transfer in SUMO on 2026-12-14 (tl100), so only if needed. Reasoner: rules vs GBM tie on mean frame AP (.353 / .356) with a per-head split (GBM: ego heads, Car:Stop, MovAway; rules: turns, MovTow).

### 25d. C2 protocol: does the explanation name the object that caused the event? (design 2026-12-23, code why_diag / --pr_why)
- Data: the SUMO why datasets (synth/sumo/run.py --why_from; per AV-Brake onset of the test videos the candidate objects - lead, junction vehicle, pedestrians, scripted vehicles, red light - and two truths: injected = the agents of the generator's rules R1 / R3 that fired toward the brake, exact; but-for = the brake is gone in the re-simulation without the object, noisier). sumo_maps_v8 (~800 events), sumo_ped_l1 (~90), sumo_ped_l0s (~60), sumo_ped_l0 (~40); the test split = the why videos. sumo_lead_l0: no test split, not used.
- System: the main system, rules only, trained on each SUMO dataset with the ROAD++ main language (r2s G1-G3, perception only), head AV-Brake, alarm within 2 s before the onset. The ego's own speed / deceleration atoms are dropped (the brake itself; they name no object - for both reasoners).
- Attribution, the same for both reasoners (component swap: rules only vs GBM on the same atoms, rest unchanged): each candidate taken out of the input (its boxes deleted from the whole video, every atom recomputed; red light -> green, which changes nothing without colour labels in the perception-only language), the alarms in the window compared. Decision level per budget (1, .25), the events the system detects: blamed = the candidate whose removal removes the most alarm frames. Score level, every event: the largest drop of the mean score (the old why_eval protocol). Rules also intrinsically: per alarm frame the explanation's rules and, per rule, the objects whose removal stops it (the rule's binding) - does the explanation name a cause? Baselines lead first (the old protocol's strongest: .794 but-for on v8), nearest, random.
- Old evidence (2026-12-04, old pipeline): rule_lab rules .729 vs AtomFormer .634 (injected, p 2.4e-6); but-for .702 vs .668, both below lead first .794. Run: scripts/why_c2.sh; table scripts/why_table.py -> docs/paper/why.md.
- (2026-12-23, first results on the small sets, benchmark_envs) Metric decision: the graded top-1 rewards any small dependence (a GBM's P moves with every object; 1-2 candidates per event make that a free hit) -> main C2 measure = the system-level but-for on the single-cause events the system detects: nec (no alarm left in the window without the cause), spec (the alarm stays without a non-cause), strict top-1; the graded top-1 and the score level as secondary. Result: no difference where both alarm (injected +.10 [-.05, +.27], but-for -.01 [-.08, +.04]); the rules detect fewer brakes with the ROAD++ language on SUMO and explain them with context proxies (a signal ahead, the ego's speed via others' closing speed) - the grounding looks limited by the language, not the reasoner (test: LABELS=1). Red-light removal fixed to delete the signal head (object), as for the agents.

## 26. Status and paper route review (2026-12-29, assessment, not decided)
Source: area-chair style review over docs/paper (faith.md, why.md, r2s_*.md, bb_discover.md, benchmark_envs.md, notes_timeline.md) + related-work search.
- Status vs timeline (freeze 01-10): C1 done and strong (rules-only suff 1.00 8/8 @1, 7/7 @.25; AP .353 vs GBM .356). C2 weak (shared events +.10 [-.05,+.27], but-for -.01; random ~.75) -> appendix, drop "Grounded" from the title unless it improves. C3 real to sim G1-G5 done; per-rule counterfactual check + repair NOT run. Shortcut table: one seed, p7 reruns open, Transformer own discovery not run. Human check of ~50 ROAD++ renders not logged. Week 12-23..29 went to the closed loop, which the timeline cut.
- Recommended January route: thesis = perception-atom rules make video reasoning testable (the firing rule is the decision; each rule checked + repaired in simulation by interventions); accuracy cost reported per head. New experiments, max 3: N1 per-rule counterfactual check + repair of transferred rules (must, the title depends on it); N2 shortcut table final (3 seeds, p7, Transformer own discovery, de Haan 2019 style intervention mask selection with the same k=2, ICSCM or IRM with do-pairs as envs); N3 ROAD++ final (decision tree + RIPPER/CORELS on the same atoms as equally faithful baselines; check GBM saturation on TurRht / MovTow / TurLft; per-fold detectors).
- Main objections: (1) "checked in simulation" not yet done; (2) C1 faithfulness by construction -> compare with trees / RIPPER, frame C1 as a design property + cost; (3) black box + interventions also finds shortcuts (permutation 22/24) -> de Haan baseline, claim = certificate (find or prove indistinguishable) with fewer retrains; (4) per-head accuracy cost hidden by the mean (AV-Stop .521 vs .683, AV-Mov .475 vs .700, Car:Stop .177 vs .338); (5) seeds / CIs; (6) C2 unproven; (7) perception leaks; (8) hand language, novelty vs NUDGE / alphaILP / NeSy-pi / CLEVR-Hans XIL / VIPER / FLoRA.
- Closed loop (pure-Python env, objects learner, 0 collisions in all draws on onc / plt, 3-5 demos + ~10 drives): reviewer view = separate paper (B) or a short demo. Gaps: sim-truth atoms (not ROAD++ perception), a different learner from prim_rules, 1-D braking only, only the lead can be hit (cause = reject distractors that lat already separates), all baselines privileged (read veh['lead']), no learned baseline. Needed for a paper: BC (GBM / MLP / tree) on the same demos, DAgger-style BC + GBM collision critic with the same drive budget, tabular RL with a learning curve, perception-selected aeb / follow, an env where non-lead objects can hit (cut-in / lane change), and ideally rules learned on ROAD++ driving the closed loop.
- Related work must-cite: de Haan et al. NeurIPS 2019 (causal confusion, interventions), NUDGE (NeurIPS 2023), alphaILP / NeSy-pi, CLEVR-Hans XIL (CVPR 2021), reasoning shortcuts (NeurIPS 2023), VIPER (NeurIPS 2018), FLoRA (RA-L 2025), OREO (NeurIPS 2021), ICIL (NeurIPS 2021), shielding (AAAI 2018), DiLu / LangProp / ADRD (LLM rule / code policies), CausalVAD (CVPR 2026), ROAD / ROAD++ / ROAD-R, BDD-X, DriveLM.

## 27. Closed-loop paper: what to watch, what the main results are (2026-12-30, assessment, not decided)

Claim to make: from 2-3 demos + ~10 test drives the agent finds the causes of collisions, tests them in its own drives, rejects wrong ones and acts on them (every action with its reason); learned policies on the same data cannot and need >=100x drives. NOT the claim: "drives better than any controller". Hand controllers are NOT baselines (user 2026-12-30: a hand-written controller is no comparison): r3_p / aeb_p / no_brake are the demonstrators -> report them as the teacher reference (as the expert score in imitation learning: does the learner reach / exceed its best teacher?), follow_oracle as the privileged upper bound; the comparison is only against learned methods on the same data. Gap to report: on cut-ins under high noise the learner (.08-.13) stays below its best teacher aeb_p (.06).

Main results (in order):
1. Sample efficiency: collisions (and v ok) vs number of test drives, rules vs critic / FQI / BC (curve 10 / 100 / 1000) on every env; headline figure.
2. Cause identification, judged by outcomes only (user 2026-12-30: a syntactic match to a written danger definition is ill-defined, there can be many causes, and a learned rule may be written differently yet agree in every situation that occurs). Proposed design, not yet built: counterfactual forks. The env is deterministic given seed + ego actions, so replay to a moment t and change one thing: (A) verdict agreement: the ego holds its speed for H (fixed beforehand, 5 s) -> does it hit object j? = outcome-defined danger of (t, j); compare with the model's verdict on every (t, j) that occurs (rules, critic); different expressions with the same verdicts score the same. (B) reason necessity: at a brake, hide object j from the ego's perception from t on -> hits j within H? confirmed reason, else a superfluous (wrong) one; for black boxes the effective reasons are the objects whose hiding removes the brake (model-agnostic); for the rules also stated reason == effective reason (faithfulness). (C) reliance on non-causes: hide an object whose hiding does not change the outcome -> does the action change? (causal confusion). Missed causes = actual collisions. Only situations that occur are tested; rare unseen ones -> result 3.
3. Generalisation to unseen compositions: learn on easy, test on hard; learn on onc + plt, test on cut (the factored verdict should carry, the learned policies should not).
4. Causal confusion: a spurious cue correlated with braking in the demos (link to the shift benchmark); the rules must drop it after the test drives, BC should copy it.
5. Robustness to perception noise, faithfulness of the reasons (remove the cause -> the action stops).

Risks reviewers will raise: self-built toy env (add highway-env or the real-to-sim link to ROAD++); hand-designed primitives (same set in every env, no per-env tuning, no_lat ablation); baseline strength (add a modern offline RL, e.g. IQL / CQL; report the learned baselines' larger action set); safety vs speed (always both, crawling bc_filt is not a win); open gap: no distance margin (fix with a generic primitive or state as a limitation); statistics (fresh seeds, CIs, protocol fixed before the runs). Related work to position against: causal confusion in imitation (de Haan et al. 2019), logic / program policies (NLRL, dILP, PIRL), shielding / safe RL.

## 28. How far the closed-loop model gets, gap to ICML, key experiments (2027-01-01, assessment, not decided)

Where it stands (50 draws x 300 fresh seeds, N=2 demo sets = 6 demos + 5 test drives): oncoming / platoon 0 collisions at noise none and high, v ok 9.5-11.4; cut-ins .023 / .044 after the run-up fix (worst draw .03 / .06), below the best demonstrator aeb_p (.047 / .10), follow_oracle 0. Every learned method on the same data .06-.99 (bc_filt only competes by crawling at ~3 m/s; IQL .28-.67; critic / FQI / IQL do not reach the rules with 1000 drives). Fork tests: stated reason = effective reason .89-1.0 (plt .5: several causes), reliance on non-causes .07-.09 vs IQL .22-.26. So on these envs the rules are near the privileged oracle, with ~100x less interaction.

Ceiling (what the design cannot do): qualitative sign atoms only (no distance margin: cut-ins at a tiny gap are the remaining .02-.04); longitudinal control only (brake / hold / up, no steering or lane change); needs an observable outcome (collision = box overlap) and a deterministic simulator for the forks; N=1 can still fail (run-up condition on ra from one demo set, 2/50 draws).

Gap to ICML (honest): results 1 (sample efficiency), 2 (cause identification by forks) and 5 (noise) are done and strong. Missing: (a) an environment we did not build (highway-env: standard, has cut-ins / merges; same atoms from its kinematics observation, longitudinal actions only) - the main reviewer objection 'self-built toy + hand primitives'; (b) causal confusion (sec. 27 item 4): a spurious cue correlated with the demonstrators' brakes, rules drop it after the test drives, BC / IQL copy it; related to de Haan et al. 2019, must-cite and ideally a baseline; (c) generalisation to unseen compositions (sec. 27 item 3: learn on onc + plt, test on cut; easy -> hard already in every table); (d) module ablations (axis-factored verdict, run-up conditions, probe / targeted drives, sw / ahead atoms) with 'keep only with a clear gain'; (e) CIs / paired tests over draws. Without (a) and (b) the paper reads as a workshop paper; with them, a borderline-to-weak-accept main-track submission.

Decision needed (user): which paper goes to ICML - the ROAD++ main line of sec. 25 (C2 weak, accuracy tie) or the closed loop (cleaner numbers, fewer open points); the closed-loop learner is not the prim_rules learner, so one paper cannot claim both without the real-to-sim link. Suggested order until the freeze (01-10): highway-env port + grid (01-02..06), causal-confusion env (01-03..06), composition + ablations (server, 01-05..08), write from 01-08.
