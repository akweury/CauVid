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
