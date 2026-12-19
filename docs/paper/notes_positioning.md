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
