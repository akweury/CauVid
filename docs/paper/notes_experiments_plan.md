# Paper notes: experiment plan and generalisation protocol

Draft from discussions with the user on 2026-12-11. Terms follow `glossary.md`. Details of the finished experiments
are in `notes_confounding_noise.md` (E1 = conf2) and `notes_b1_design.md` (B1, B1b = E2).

## 1. What the two environments show so far

| env | cause | distractor | confounding | status |
|---|---|---|---|---|
| E1 conf2 | junction control (must stop) | sidewalk pedestrian | different class, co-present at the stop | the method was **developed** here, then frozen |
| E2 B1b | pedestrian crossing (R1) | pedestrian waiting at the curb (Wait2X) | same class, **timed** to the brake (Wait2X before 92% of the brakes) | **passed with the frozen settings, no tuning** |
| (B1) | pedestrian crossing | pedestrian pacing on the sidewalk | presence only (too weak: separable observationally) | auxiliary |

Conclusions, with their conditions:
1. **When the true rule is in the pool, observation first + entity interventions remove the shortcut.** R is the
   true rule (1-3 readable rules); flipped FA/min is 0.00-0.13, while the GBM is fooled in some settings (FA/min
   0.2-0.7).
2. **Few interventions.** 2 informative do-pairs per agent class. Skipped where the observational data decide (E1,
   rho 0.9, eps 0).
3. **The failure point is the search, not the selection** (crowding-out). Fixed by representative slots.
4. **The cost is recall.** Precision first gives 0-0.1 less recall than the GBM. With perception noise eps the
   ceiling is the true rule's own recall.

Not yet shown:
- only 2 environments, both with a pedestrian distractor;
- the GBM had no do-pairs;
- that the interventions, and not precise R alone, remove the shortcut (`_noint` ablation pending).

## 2. What was changed to make them work, and what to watch

**Method changes, all developed on E1, then frozen (2026-12-10):**
- strict dominance + representative slots;
- entity interventions (delete-and-re-read, counted on pairs with a brake), atom-family scope, brakes first;
- disagreement analysis: per event, binomial sides, co-occurrence dependence, class signatures in all pairs,
  competitors >= 0.5 share;
- precise R with hp chosen on val (F0.5).

Risk: they were tuned while looking at E1. B1b passing is the first evidence against overfitting, not proof.

**Scene changes (B1 / B1b, six iterations, judged only by scene statistics, never by the method's results):**

| change | problem found |
|---|---|
| bold cause pedestrian (does not yield) | the pedestrian waited for the ego: almost no brakes |
| timed distractor (waits at the curb) | B1's confounding was presence only: separable observationally |
| wary person type + real edge lengths | the distractor arrived too late, not waiting before the brake |
| deterministic ego + keyed R1 draws | do-pair arms diverged through the RNG: 30% changed brake counts |
| cause on the exit arm | the ego stopped; the distractor then crossed in front and caused a brake |

Lessons to write up as methodology:
1. **Validate the do-pairs.** The arms may differ only in the intervened entity. Check that the brake counts are
   unchanged, and report the check. Simulator randomness silently breaks it.
2. **The distractor must truly be no cause, including indirect effects.** Show it with two checks: no brakes in
   distractor-only videos, and unchanged brake counts in the do-pairs.
3. **Confound at the event's time, not only by co-presence in the video.** Otherwise the observational data separate
   the two, and the experiment cannot show what the interventions add.

Method details to watch:
- The entity verdict flips on a single deviating pair (`--pr_int_max_changed 0`). B1b has 2 of 46 such pairs; they
  were not drawn this time.
- The label vocabulary shapes the rules: the crossing cue is split over `xing` / `XingFmLft` / `XingFmRht`, and
  selectors can combine two pedestrians (binding, paper B).

## 3. Experiment design for ICML

### Environments (one development env, held-out tests)

| env | cause | distractor | tests | role |
|---|---|---|---|---|
| E1 conf2 | junction control | sidewalk pedestrian | different class, spatial co-presence | development |
| E2 B1b | crossing pedestrian | waiting pedestrian | same class, timed | held out (done) |
| E3 | lead vehicle brakes | adjacent-lane vehicle (turn signal / slowing) | a vehicle distractor | held out |
| E4 | red light | cyclist waiting at the junction | a light cause, another agent class | held out |
| E5 | junction control | a pedestrian + a vehicle | two distractors, budget pooled by class | held out |
| E6 | two true causes (stop + crossing pedestrian) + one distractor | | multi-cause: true causes must not be refuted | held out |
| E7 | no confounding (rho 0.5) | | the method must not hurt when there is no shortcut | negative control |

- Each environment: rho in {1, 0.9, 0.75}, eps in {0, 0.1, 0.3}, at least 3 data seeds, mean and confidence
  intervals.
- Every environment must pass the scene checks of section 2 before any method is run on it.

### Baselines (all with the same do-pairs)

- GBM, MLP / AtomFormer: with and without the do-pairs as counterfactual augmentation.
- Invariant learning: IRM, V-REx, GroupDRO; environments = do arms or rho levels.
- Rule learners: ours without interventions / audit, a DSSD-style beam, RIPPER / CN2-style.
- XIL-style oracle feedback: count the feedback units against our interventions.

### Metrics

- Main: flipped test at fixed FA/min budgets (val thresholds): recall and precision.
- Rule correctness: true rule recovered? Number of rules.
- Intervention budget used (target classes x pairs).
- Run time.

### Ablations and sensitivity

- Representative slots: on / off / DSSD.
- Interventions: none / on request / always; budget curve k = 0, 1, 2, 5, 10.
- Ban scope: atom / atom family / agent class.
- Thresholds of the disagreement analysis: competitor share, co-occurrence share, alpha.
- eps curves.

### Theory and extras

- The guarantees with their assumptions (section 4, A1-A4).
- Optional: CLEVR-Hans with re-rendered interventions (images), ROAD++ transfer (demo).

### Priority

1. The `_noint` ablation and the GBM with do-pairs, on E1 and E2.
2. E3 (vehicle distractor) and E6 (multi-cause).
3. Seeds and confidence intervals.
4. Budget curves and the other ablations.
5. The remaining environments, images.

## 4. If held-out environments fail: protocol and how to make the method general (discussion 2026-12-11)

The concern: a method developed in one environment will hardly generalise to many. Expect failures. Handle them
by protocol, not by ad-hoc patches.

### 4.1 Treat environments like data: development vs test environments

- **Development environments:** E1 + E2 (+ possibly E3). Method changes are allowed, but every change is
  re-checked on **all** development environments (no regression).
- **Test environments:** E4-E7 and the final seeds. They are run **once**, with the frozen version, and reported as
  they come out. Do not look at them while developing. This is the environment-level analogue of a held-out test
  set, a kind of pre-registration.
- Better: **leave-one-environment-out**. Each design decision must also hold on the environment that did not
  influence it.

### 4.2 When a development environment fails: diagnose, classify, fix generically

| failure class | example | allowed fix |
|---|---|---|
| scene bug (the benchmark violates its own definition) | the distractor causes brakes; do-pair arms diverge | fix the scene, using scene statistics only |
| outside the assumptions (section 4.3) | the cause is not expressible in the atom language | report it as a limitation, or extend the language **generically** (new primitive types, binding) |
| search | the true rule never becomes a candidate | generic search change, re-check all dev envs |
| decision thresholds | the verdict flips on one pair | replace the constant by a test (e.g. binomial on the changed share), re-check all dev envs |

Keep a **change log** (what failed, the class, the fix, the effect on all environments). It goes into the paper's
appendix. Reviewers accept failures with honest analysis better than suspiciously perfect tables.

### 4.3 State the assumptions under which the method must work

- **A1 expressibility:** the true cause can be written as a short rule over the atoms.
- **A2 valid interventions:** do-pair arms differ only in the intervened entity (checked: unchanged outcomes for a
  non-cause).
- **A3 entity-level separability:** cause and distractor are described by different atoms. They may be the same
  class; then the atom-family scope is safe (B1b).
- **A4 identifiability:** either the observational data contain cases that separate the two (rho < 1), or
  interventions on the distractor's class are available.

Inside A1-A4 failures are bugs. Outside them they are expected and become stated limitations.

### 4.4 Make the method less E1-specific

- **Audit every hyperparameter.** Where does it come from: a test (alpha), chosen on val (hp, compression
  targets), or a constant set on E1 (competitor share 0.5, co-occurrence share 0.3, k = 2, `max_changed` 0)?
  Replace constants by tests or val choices where possible. Show sensitivity curves for the rest.
- **Replace hard counts by statistics.** E.g. the no-effect verdict as a binomial test on the share of changed
  pairs, instead of "0 changed".
- **Prefer generic mechanisms.** Everything is defined over agent classes, atom families and events, never over
  pedestrians or brakes. The only way into a scene is the do-pair dataset.

### 4.5 Strongest form: a procedural generator of confounded environments

Instead of 5-7 hand-made environments, a **generator** draws:
- a cause from a library (junction control, crossing pedestrian, lead brake, red light, ...);
- a distractor (class x behaviour: present, pacing, waiting, timed motion, ...);
- rho, eps and a seed.

Develop on a few drawn environments, test on many held-out ones (e.g. 30-50), and report the distribution: the
share of environments where the shortcut is removed, and its failure modes. This turns "it worked in our scenes"
into a statistical claim of generality, and makes cherry-picking impossible.

Cost: the scene checks (section 2) must run automatically per generated environment. An environment that fails
them is discarded by rule, before any method runs.

## 5. The design dilemma: environments that "need" our method vs fairness (discussion 2026-12-11)

The dilemma, in the user's words:
- If an environment is badly designed or too random, it does not need our method, and other models solve it (B1:
  presence-only confounding, separable observationally).
- If it is designed too much for our method, reviewers will say it is tailored and the comparison is unfair.

Resolution: **define the environments by a property of the problem, measured without any method; turn that
property into a dial; give every method the same information; report the whole range.**

1. **Define the target property in problem terms, not method terms.** A confounded environment is one where, in the
   observational training data, a non-causal cue is (nearly) as predictive of the outcome *at the event's time* as
   the cause, and the test distribution breaks the correlation. This is the standard definition of shortcut / spurious
   benchmarks (Geirhos et al. 2020 "Shortcut learning"; Waterbirds, Colored MNIST, CLEVR-Hans). Designing such
   benchmarks is legitimate: they are hard for ERM by definition, not by our choice.
2. **Measure it with method-free diagnostics, before any method runs.**
   - Oracle rules: the true rule and the shortcut rule, written by hand from the generator: their train precision
     / coverage, and their flipped-test gap.
   - The scene checks (the distractor causes nothing; do-pairs valid; timing synchrony).

   An environment is accepted by these numbers alone (a "confounding strength" index), never by our method's result.
   B1 is then not "unsuitable"; it is an environment with low confounding strength.
3. **Make it a dial, not a selection.** Vary the strength continuously:
   - rho (1 -> 0.5);
   - timing synchrony of the distractor (presence-only like B1 -> timed like B1b);
   - eps.

   Plot every method against the strength. The claim becomes: "as confounding gets stronger, ERM-style models degrade;
   ours stays". Weak settings (where everyone succeeds) are part of the result, not discarded. They show what our
   method costs when it is not needed (a negative control, E7).
4. **The same information for every method.**
   - The same atoms / perception.
   - The same do-pairs: augmentation for the GBM / NN, environments for IRM / V-REx / GroupDRO.
   - The same tuning budget.
   - A baseline that cannot use interventions is reported both with and without them.
5. **No cherry-picking.**
   - The generator and the acceptance criteria are fixed before the methods run.
   - The environments are drawn randomly from the generator (section 4.5).
   - Rejected environments are listed with the reason (which scene check failed).
6. **Report the limits.** Include settings outside our assumptions A1-A4 (no valid intervention, a cause not
   expressible in the atoms) and show where the method fails.

So the paper's environment section reads:
- a definition of the property;
- a generator;
- method-free acceptance checks;
- a strength dial;
- all methods with equal information;
- the full curve, including where nobody needs us and where we fail.

## 6. Confounding strength, method-free: first measurement (2026-12-11)

Definition (from the reference rules only; no learned rule involved), on val events:
- c = the share of the cause's detected onsets that the shortcut detects too (co-detection at the event's time);
- q = the shortcut's detected onsets / the cause's;
- the shortcut alone: tp / fp, and p = P(X <= tp | n, 0.7) (small: the observational data refute it);
- **CS = c x min(q, 1) x p**: 1 = indistinguishable at the events, 0 = separable without interventions.

Now part of `--pr_audit` (section "Confounding strength", JSON `audit.confounding`). Computed from the synced
audits (the highest CS over the shortcut references):

| env | rho | eps 0 | eps 0.1 | eps 0.3 | why |
|---|---|---|---|---|---|
| E1 conf2 | 1 | **0.49** | **0.55** | **0.66** | `near & pedestrian` co-detects 70% of the stops and never alarms alone (0/0 -> 32/0 as eps grows) |
| E1 conf2 | 0.9 | 0.00 | 0.28 | 0.52 | at eps 0 the pedestrian alone is 0/4: refuted |
| B1 confp | 1 / 0.9 | 0.00 | 0.00 | 0.00 | shortcut alone ~100 / 540 false episodes |
| E2 B1b confpw | 1 / 0.9 | 0.00 | 0.00 | 0.00 | shortcut alone ~50 / 300 false episodes; `Wait2X & moving` co-detects 81%, but alone 3 / 289 |

**Correction of section 1 (itself corrected on 2026-12-11, see `notes_b1_design.md` sec. 17: the `_noint` ablation shows B1b IS confounded; the simple refs below underestimate it):** B1b is *not* strongly confounded at the event level. The waiting distractor is there
before 92% of the brakes (high c), but it also waits in many moments without a brake:
- cause videos where the clip misses the crossing (about 55%);
- the seconds before and after the brake.

So the shortcut alone is imprecise, and the data refute it without interventions. B1b passing shows robustness in a
same-class scene, not shortcut removal under strong confounding. **E1 at rho 1 is so far the only strongly
confounded environment.** That is also why the GBM was fooled only sometimes on B1b.

What makes E1 strong:
- the stop brake is deterministic given the cause, so every cause video has the event;
- the distractor is near the junction exactly when the brake happens;
- at rho 1 it is never there without the cause.

For a strong same-class environment, the distractor's cue must be present **iff the event happens**:
P(cue | event) high **and** P(cue | no event) low. That means triggering the cue by the event itself (via TraCI:
e.g. the distractor steps to the curb when the cause steps onto the crossing in the ego's view), and a cause whose
brake always follows (the R1 brake when the crossing is in view, p 0.9). That gives the second dial: P(cue | no
event).

## 7. Scope: which real-world case do the experiments cover, how common and how important? (discussion 2026-12-11)

**Covered:** an *observable, separable entity* co-occurs with the cause in the training data (object-level
spurious co-occurrence), and the world can be re-simulated without it.

| aspect | our setting | in reality | easier / harder |
|---|---|---|---|
| strength of the correlation | rho = 1 / 0.9 (worst case) | usually partial (rho 0.5-0.8) | ours is harder |
| number of confounders | one, strong | many weak, diffuse cues | ours is much easier |
| kind of confounder | a discrete entity, removable | also scene-level (weather, place, time), outcome proxies, common effects | ours covers one kind |
| perception | clean labels, noise only on the cause (eps) | noisy detection of everything, annotation artefacts | ours is easier |
| cause | one, (nearly) deterministic | several, stochastic, interacting | ours is easier |
| interventions | re-simulation available | often unavailable | ours is easier |

So it is the **worst case of correlation strength inside the structurally simplest family**. It is not the hardest
real case, and it covers one kind of shortcut.

Other kinds of shortcut, not covered yet:
1. **Causal confusion / outcome proxies**: the ego's own state (speed already dropping), others reacting to the
   ego. A known, central problem in driving imitation learning (de Haan et al. 2019, "Causal confusion in imitation
   learning"). The disagreement analysis already flags "no agent differs" there, but there is no entity to
   intervene on.
2. **Scene-level confounders** (weather, time of day, location / city bias): very common in real datasets (domain
   shift). Interventions would be scene-attribute changes, not entity removal.
3. **Common effects of an upstream cause** (pedestrian intention -> looking at the road *and* crossing): predictive
   even under the observational distribution; only interventions separate them.
4. **Perception-induced shortcuts**: detector errors or annotation artefacts that correlate with the label.

**How common and how important is the covered case?**
- With large, varied data, perfect object-level confounding is rare.
- **With rare events and little data it is likely by chance.** With only 10-30 examples of a rare manoeuvre, some
  non-causal object or attribute co-occurs with all of them, simply by chance. That is exactly the
  limited-data / rare-event setting of direction 1, and the safety-critical long tail. Accidental perfect
  confounding is then a frequent failure, not a corner case.
- Importance: a shortcut that holds on all the training examples fails exactly on the rare decorrelated test case,
  which in driving is the safety-relevant one.

**Experiments to strengthen the scope claim:**
- (a) **How often does accidental confounding arise?** Sample k = 10 / 30 / 100 events of a head from realistic data
  (SUMO normal traffic; ROAD++ labels) and measure how often a non-causal atom is as precise as the cause on the
  sample but not on the full data. This quantifies "how common" empirically and motivates the paper.
- (b) Partial confounding and several weak distractors (rho 0.5-0.9; 2-3 distractor classes).
- (c) Outcome proxies / causal confusion (ego-state atoms): state as a limitation, or extend with interventions on
  the ego's past (a different intervention type).
- (d) A scene-level confounder via class interventions (e.g. weather in a simulator) if time allows.
- Paper scope sentence: "object-level spurious co-occurrence, the dominant failure when learning rules from few
  examples of rare events"; the other kinds go into limitations / future work.

## 8. Decision (user, 2026-12-11): targeted B1-family experiments first, SUMO v8 as the final mixed check

- No weather / scene-level and no perception-shortcut experiments.
- **Final check:** the original mixed SUMO v8 data (normal traffic with the injected rules R1-R5) as one mixed
  experiment at the end.
- **Before that:** several targeted, single-factor variants around B1 (like B1 / B1b), each accepted only by the
  method-free checks (scene checks + confounding strength). The goal: see how far the method goes, one factor at a
  time.

Proposed B1 family (each one changes one factor against B1b):

| id | factor | design | what it tests |
|---|---|---|---|
| B1c | **strong timed confounding** | the distractor's cue (steps to the curb / starts walking towards the road) is *triggered by the event*, via TraCI: about 1 s before the cause steps onto the crossing in the ego's view, and only then | CS near 1, same class; the shortcut is even earlier than the cause |
| B1d | lead-time dial | the cue's lead before the event: fixed 1 s / uniform 0-4 s / uniform 0-8 s | strength vs lead variance |
| B1e | false-cue dial | P(cue without an event) = 0 / 0.1 / 0.3 | strength vs observational refutability |
| B1f | two distractors | a waiting pedestrian + a cyclist with the same timing | budget pooled by class (2 targets x k) |
| B1g | binding | the distractor close to the ego, the cause far: `ped.any:close & ped.any:xing` mixes two persons | selectors vs single-variable binding (paper B link) |

Before B1c: make the confounding strength independent of hand-written shortcut refs ("strongest shortcut": the best
rule over all atoms except those describing the cause, found by deleting the cause's boxes and re-reading).

### 6a. Strongest-shortcut confounding strength (code 2026-12-11)

- `--pr_audit` + `--pr_cs_cause_agent <tube suffix>` (the cause's boxes deleted from the val videos, which are then
  re-read) and / or `--pr_cs_exclude <stems>` (the cause's atom stems set false).
- Every candidate rule is scored on the val videos without the cause. The `--pr_cs_top` (200) best by val
  detections x precision are paired with the first true reference, and CS is computed as in sec. 6.
- The highest CS is the environment's confounding strength. It is a lower bound: the candidates are the search pool.
- Report section "Strongest shortcut"; JSON `audit.cs_strongest`.
- Smoke test (toy): removing the R3 car `c1` gives a best shortcut `ped.any:h>0.01` with CS 0.00. Excluding only the
  stem `veh.any:Brake` gives CS 1.00 through `veh.centre:Brake`: the cause seen through another selector.
  **Lesson: stem exclusion must list every atom that describes the cause; entity deletion is safer.** For E1 (no
  cause entity): `bk:must_yield,bk:has_priority`.

#### 6a-1. First server run (`sumo_conf{2,p,pw}_{100,90}/sync/20261211-*_conf_noise_cs`; no interventions)

Strongest-shortcut CS (non-flipped runs; the flipped runs share train / val):

| env | rho 1: eps 0 / 0.1 / 0.3 | rho 0.9: eps 0 / 0.1 / 0.3 | best shortcut |
|---|---|---|---|
| E1 conf2 | 0.49 / 0.55 / 0.66 | 0.03 / 0.30 / 0.52 | `bk:t_junction<2.6 & ped.*` (pedestrian in view) |
| B1 confp | ~0 | ~0 | broad `ped.largest:bottom<0.8`-type atoms, val P ~0.3 |
| B1b confpw | ~0 | ~0 | broad `ped.any:z>=14@[40-80)`-type atoms, val P ~0.45 |

- E1: the strongest shortcut equals the hand reference (pedestrian in view). The hand refs were already the
  strongest there.
- **B1 / B1b = 0 is a bug of the ranking, not a finding.** The top 200 by detections x precision were broad
  single atoms with P 0.3-0.45 without the cause; all fail p (alone e.g. 18 tp / 172 fp). Yet this very run's R
  (no interventions) holds standing-pedestrian rules (`!ped.any:Mov* & ped.any:tau<4 & ped.any:z<...`), i.e. precise
  shortcuts exist; they were not among the 200.
- **Fix (2026-12-11):** candidates must pass the val keep test without the cause (P >= `--pr_min_prec`, >= 2 detected
  onsets), then the 200 with most detections are scored. A shortcut that does not pass the keep test alone is never
  learned, so it cannot confound. Smoke: 641 / 4215 candidates precise without the cause; best `ped.any:Wait2X`
  (P 0.80) with c 0 -> CS 0 (in the toy the Wait2X onsets are other onsets); the stem-exclusion case still 1.00.
- Rerun B1 / B1b (E1 is not affected in its outcome, but rerun for consistency).

## 9. Fair baselines: the GBM gets the same do-pairs (code 2026-12-11)

Discussion with the user: if the GBM also gets the interventions, what is our advantage?
- **Not "we use interventions" but "few interventions suffice".** 2 do-pairs are a few hundred rows next to ~130k
  observational rows. As training data they barely move a GBM: the spurious correlation still dominates. We use
  them as a test of an explicit hypothesis ("is the pedestrian entity a cause?"), and a no-effect verdict bans a
  whole atom family. Leverage needs an explicit, symbolic hypothesis.
- **We know what to intervene on** (on request, from the disagreement analysis). For fairness the GBM gets the same
  targets and the same pairs.
- **Honest risk:** with many pairs (k large) a GBM with augmentation should also learn the cause. The right
  experiment is a budget curve k = 0, 2, 5, 10, 20, all. Claim: intervention efficiency (clear gain at small k,
  convergence at large k).
- **Strongest baseline = GBM + our verdict** (`ban`). If it matches us, the gain comes from the verdict procedure
  (still ours), and the rules add readability. A required ablation.

`--pr_gbm_int` (the main GBM is replaced; one run per variant; only when the interventions run, i.e. requested):
- `none` (default): observational rows only.
- `data`: the do-pair arms' rows (same row sampling and target window as the train videos) added to training.
- `balance`: added and up-weighted to the same total weight as all observational rows (0.5 of the weight).
- `ban`: the atoms banned by our no-effect verdict removed from the GBM's features.

Report: the AP line in the md, JSON `gbm_int`, a log line `[Prim] GBM baseline ...`. The budget tables
("GBM (val threshold)") then show the variant. Smoke (toy): data 226 rows = 0.023 of the weight; balance 0.500;
ban (family mode, 12 pairs) 335 atoms removed.

Still open: oracle GBM (distractor unseen), IRM / GroupDRO with the arms as environments, AtomFormer, the k curve.

### 9a. Transformer baseline on the same atoms (code 2026-12-11)

Decision (user, 2026-12-11): the AtomFormer baseline of the confounding benchmark runs **inside prim_rules on the
same atom matrix**, not via the step 05 / rule_lab / alarm_eval pipeline. Reason: the old AtomFormer reads other
atoms, does not see the perception noise (applied in prim_rules), picks thresholds by cross-fit on test and cannot
use the do-pairs.
- `--pr_baseline_model former` (`baselines/prim_former.py`) replaces the GBM in all its tables; the report's AP
  line says so. Composes with `--pr_gbm_int none / data / balance / ban`.
- Tokens = the atoms' time windows (now, [0-5), [5-10), [0-20), ...); token w = the values of every base (atom family
  + cut, or label atom) in window w; Linear + window embedding, 2 pre-norm Transformer blocks (d 64, 4 heads; the
  AtomFormer's "time" attention), mean pool, logit; weighted BCE with the GBM's weights, AdamW + one-cycle, 15
  epochs (`--pr_former_epochs`).
- Difference from the AtomFormer: no per-agent tokens (the prim atoms are already aggregated by selectors).
- Smoke (toy, 3 epochs): 659 atoms -> 8 tokens x 161 bases, 4 s; AP 0.48 (GBM 0.68 on the toy).

## 10. Ten single-factor environments: the design table (discussion 2026-12-11)

User (2026-12-11): set up 10 environments (E1, B1, B1b exist), spread over the simulator's classes (car, truck, bus,
motorbike, bicycle, pedestrian, traffic light) and over kinds of cause, so the paper can show at a glance that the
benchmark is broad and diverse. Before this: all environments had pedestrian distractors (a gap a reviewer would
point at); B1c (stronger timing of B1b) becomes a dial of B1b, not an environment of its own.

Facts that shape the design:
- Atom classes (`prim_rules.GROUPS`): veh = Car / MedVeh / LarVeh (truck) / Bus; cyc = Cyc / Mobike; ped; tl.
  Subclasses inside a group are not atoms: bus vs car differ only through size atoms (h, hw, ...).
- Selectors: veh / cyc: any, centre, largest, lead (nearest in the ego's lane); ped: any, centre, largest; tl: largest.
- Generator: traffic lights, R1 (pedestrian crossing), R2 (hazard lights), R3 (lead vehicle brakes), R5 (waiting
  pedestrian); keyed draws + deterministic ego for do-pairs (B1). No bus stops / parking (a TraCI stop on a lane
  instead).
- Every environment: head AV-Brake (ego), rho 1 / 0.9, eps 0 / 0.1 / 0.3 on the cause, independent + flipped test,
  do-pairs on the distractor, accepted only by scene checks + strongest-shortcut CS (method-free).

| id | cause | distractor | class relation | the shortcut differs from the cause by | where the confounding comes from | plausible shortcut? | what it tests | status |
|---|---|---|---|---|---|---|---|---|
| E1 | junction control (must yield; bk, not an agent) | pedestrian on the sidewalk | different (bk vs ped) | agent class | injected rho | no | the simplest case: class-level ban suffices | done |
| B1 | pedestrian crossing (ped) | pedestrian pacing at the curb (ped) | same group | action family (xing vs Mov) | injected rho | weak | ban scope must be the atom family, not the class | done |
| B1b | pedestrian crossing (ped) | pedestrian waiting at the curb, timed with the event (ped) | same group | action family + earlier in time | injected, timed | **yes** | interventions are necessary (no-int R takes Wait2X, flipped FA 0.13-0.56) | done |
| V1 | lead vehicle brakes (R3; car) | truck in the adjacent lane brakes at the same time (veh) | same group, **same family** (Brake) | role / selector (lead vs any) | injected rho | yes | binding: deleting the truck changes `veh.any:Brake` too; the true rule must survive via `veh.lead:Brake` | new |
| V2 | red traffic light (tl) | oncoming vehicles stopping (veh) | different (tl vs veh) | agent class | **natural common cause** (the signal phase), no injection | yes | confounding the simulator produces by itself, not designed in | new |
| V3 | cyclist entering the ego's lane (Cyc) | motorbike passing in the adjacent lane (Mobike) | same group (cyc), different subclass | role / position + speed | injected rho | yes | the cyc group; a subclass inside one group | new |
| V4 | pedestrian stepping out from behind a stopped bus (ped, **occluded** at the brake) | the stopped bus (Bus, visible) | different (ped vs veh) | visibility over time: the cause is seen only earlier | natural (the bus occludes) + injected rho | **yes** | memory: the cause is in the past, the shortcut in the present | new |
| M1 | two causes: pedestrian crossing OR lead vehicle brakes | waiting pedestrian, correlated with the pedestrian cause only | mixed | action family | injected rho | yes | a disjunctive truth: keep both true rules (complementary, case 3), remove only the shortcut | new |
| M2 | pedestrian crossing (ped) | two distractors: waiting pedestrian + cyclist at the curb, both timed (ped, cyc) | mixed | class + family | injected, timed | yes | two targets: intervention budget pooled by class (2 targets x k) | new (= old B1f) |
| A1 | the lead car brakes because a pedestrian crosses in front of it (R1 of another driver) | pedestrian on the other side of the road | different | class + position | injected rho | yes | an **agent head** (Car:Brake, per track) instead of the ego | new, optional |

Dials (not environments; one factor at a time on B1b, x-axis = CS): timing strength (old B1c), lead-time
variance (old B1d), P(cue without an event) (old B1e).

Coverage:

| dimension | values covered |
|---|---|
| classes | ped (E1, B1, B1b, V4, M1, M2, A1), car (V1, M1, A1), truck (V1), bus (V4), bicycle (V3, M2), motorbike (V3), traffic light (V2), non-agent bk (E1) |
| cause vs distractor | different class (E1, V2, V4, A1), same group, other family (B1, B1b), same family, other role (V1), same group, other subclass (V3), mixed (M1, M2) |
| origin of the confounding | injected rho (E1, B1, V1, V3, M1, A1), injected + timed (B1b, M2), natural (V2, V4) |
| temporal relation | simultaneous (V1, V2), shortcut earlier (B1b, M2), cause earlier and hidden (V4) |
| truth structure | one rule (most), two rules (M1) |
| interventions | one target (most), two targets (M2) |
| head | ego (9), agent (A1) |

Order proposed: V1 -> V2 -> V4 -> M1 -> V3 -> M2 -> A1. V1 first: a vehicle-only case closes the biggest gap and is
the hardest for atom-family bans. V2 second: no injected correlation, answers "is the benchmark contrived?".

## 11. Is rho = 1 a rare extreme? Counterexamples instead of rho (discussion 2026-12-11)

User: rho = 1 is an extreme case that rarely happens. Answer:
- What matters is not rho but the number of **counterexamples** in the training data (cause without distractor,
  distractor without cause). With rare events, a real rho of 0.9 can leave 0-5 counterexamples, which for a
  learner is rho = 1. Some pairs are near rho = 1 in reality anyway (lead car and adjacent lane brake together in
  congestion / before a red light: a common cause).
- V1 at rho 0.9 had 228 clean counterexamples in 2040 train videos: enough for rules and GBM. B1b at rho 0.9 without
  interventions still had flipped FA 0.13-0.16: harder counterexamples.
- So rho = 1 is the worst-case stress test; the realistic quantity is the counterexample count.

Proposal: a curve per environment, x = counterexamples kept in train (0, 5, 10, 20, 50, all), y = flipped FA /
recall at a budget; lines: no-int rules, GBM, ours (k = 2). Expected: all fooled at small n, interventions rescue,
convergence at large n; the break point says when interventions are needed. No new simulation: subsample the
counterexample videos of the rho 0.9 data (a prim_rules option), val / test / do-pairs unchanged.

### 11a. `--pr_counterex N` (code 2026-12-11)

- Counterexample videos = cause without distractor or distractor without cause (`meta/results/<vid>.json`
  confound record). Of those in train + val together, N are kept (drawn with `--pr_counterex_seed`), the rest are
  dropped from train / val; test and do-pairs unchanged. -1 = all (off).
- Report: md header line, JSON `counterex` {available, kept, kept_train, kept_val, seed}; log line.
- The search cache key follows the train bits, so each N gets its own entry.
- Smoke (toy with fake confound records): 24 counterexamples in train + val, N = 3 -> train 150 -> 133, val
  45 -> 41 videos.
- First curve: V1 rho 0.9, eps 0, N = 0 / 5 / 10 / 20 / 50 (all = the `_frozen` / `_noint` rho 0.9 runs), with and
  without interventions; one seed first, 3 seeds once the shape is clear.
- (2026-12-11, user: are rho 0.99 / 0.95 meaningful, given rho 0.9 is already easy?) Yes, but no new simulation:
  thinning the rho 0.9 data to N counterexamples is statistically the same as simulating rho ~ 1 - N / 2040 (V1:
  0.99 ~ N 20, 0.975 ~ N 50, 0.95 ~ N 100). The x-axis of the paper: N (what decides learnability; rho alone
  hides the data size), with the effective rho annotated. The report now gives the effective train rho
  (P(D|C), P(not D|not C) after thinning). Add N = 100 to the curve.

## 12. Fair-baseline results (2026-12-11; numbers in `benchmark_envs.md` sec. 3, V1 details in `notes_v1_design.md`)

- **V1 is the showcase.** At rho 1 the GBM and the former are fooled completely on the flipped test (recall
  0.00-0.17, FA/min 1.5-1.7). The method keeps P 1.00 and 0 FA/min at every eps. The no-int rules are fooled once
  there is noise (FA 1.61).
- **Answer to "what is left if the GBM also uses interventions":** the do-pair rows alone (`data` / `balance`) barely
  help (V1: 200 pairs vs 2040 videos, flipped R 0.20). What helps is our verdict, i.e. which atom families to ban.
  Given that ban, the GBM and the former recover (V1 eps 0.1: P 0.88, R 0.90). So the contribution is the procedure
  that decides what to intervene on and what to drop; the ban is model-agnostic. The rules keep a precision / FA
  edge under noise (V1 eps 0.3: FA 0.00 vs 0.47-0.64) and stay readable, but at eps 0.1 they lose recall (0.61 vs
  0.90).
- **E1** (`sumo_conf2_*`; first logged as B1 by mistake, B1 = `sumo_confp_*` was not run with the baselines): the plain GBM is already perfect at eps 0. Under noise the method has the lowest FA (0.13 / 0.27 vs
  0.54-0.82). At eps 0.3, GBM+ban collapses (flipped R 0.00).
- **B1b:** after the ranking fix the strongest-shortcut CS is only 0.02-0.07 (rho 1 and 0.9), and the plain GBM is
  0.993 / 0.912 / 0.00 at eps 0. B1b is weakly confounded at the event level. The no-int failure (flipped R 0.48 at
  eps 0) is a rule-search effect, not a shortcut the data supports. GBM+ban hurts at eps 0 (FA 1.19), because the ban
  of the pedestrian stems also removes cause information for the GBM. B1b needs a stronger timing dial, or should be
  described as "interventions also help the search" rather than as a confounded case.
- **Report bug:** in precise mode, the conf_noise summaries quoted the rules of form A, not R. The B1 / B1b rule
  texts in earlier summaries should be re-read from the "Precision-first R" table of each report. The numbers were
  not affected.

### 12a. B1 / B1b confounding strength after the ranking fix (2026-12-11)

- B1 `_cs2`: the strongest shortcut with the cause removed detects only 3-6 val onsets (P 0.75-1.00); CS 0.00 at rho 1
  and 0.9, every eps. Reference pairs: the shortcut `ped.count>=1 & ego:AV-Mov` alone has tp/fp 69/501 (p = 0),
  so the data itself refutes it.
- B1b: strongest shortcut 0.02-0.07; reference `ped.any:Wait2X@[0-20) & ego:AV-Mov` covers 0.81 of the cause's
  onsets, but alone tp/fp 3/289: the waiting pedestrian also appears far from any brake, so it is refuted too.
- So, of the four environments run so far, only **E1 (CS 0.49-0.66) and V1 (CS 1.00)** are confounded at the event
  level. B1 / B1b are not tests of shortcut removal. Options: (a) keep them as **negative controls** (CS ~ 0: the
  method must not lose accuracy; so far it does not, and on B1b it helps the search: no-int flipped R 0.48 -> 0.90);
  (b) make the cue fire only before events (the B1b dial "P(cue without an event)" = 0) to make them real confounded
  cases. Recommendation: (a) now, (b) as the B1b strength dial later.

## 13. The missing regime: partial shortcuts that compete in the search (user, 2026-12-11)

The user's point: in real data a shortcut is often *partly* predictive (e.g. P 0.6, R 0.6), while the true rule needs
several literals, or several cases. Each single literal of the true rule (its parents in the search) then has low
precision and recall, so shortcut rules (or shortcut & part-of-the-truth conjunctions) rank before the true rule
and before its parents, and can push them out of the beam.

Our environments so far do not cover this:
- E1 / V1: the shortcut is perfect in train (CS 0.5-1.0), and the true rule is a single literal.
- B1 / B1b: the shortcut is refuted (P about 0.01-0.12), CS 0.
- CS cannot see this regime: a shortcut with P 0.6 alone fails the keep test (p small), so CS is about 0, even though
  `shortcut & partial truth` can pass it and win the search.

Where the methods stand in this regime (hypotheses to test):
- GBM / former: no search problem; they fit the true interaction *and* weight the shortcut, so they degrade
  partially on the flipped test (not to 0 as in V1).
- Rules without interventions: worse than the GBM can be (the beam fills with shortcut conjunctions; the true
  conjunction is never reached).
- Rules with interventions: the ban removes the shortcut's families, so the beam goes to the true path. **Risk**:
  interventions are requested from disagreements in the *kept* pool. A P 0.6 shortcut is not kept by itself; only
  its conjunctions are. The request logic must still find it, through the conjunctions that use it. If not, this is
  a gap of the method that the benchmark should expose.
- GBM + our ban recovers too. The contribution stays the procedure that finds what to ban, which matters more here
  because the shortcut is not visible as a single strong rule.

Proposed environment **V1g** (graded V1), with two dials:
- **True-rule complexity.** The ego reacts to the lead car's brake only when it is close: the true rule is
  `veh.lead:Brake & veh.lead:hw<x` (or ttc), and each literal alone has low P. Natural through car following: vary
  the lead gap 10-60 m, so a far lead car's brake needs no ego brake. Later: two cases (M1).
- **Shortcut strength (P_s, R_s)** of the truck's brake: R_s = P(truck brakes | ego brake), P_s = P(ego brake |
  truck brakes); grid (0.6, 0.6), (0.8, 0.8), (1, 1) (= V1). D-without-C videos set P_s; their thinning sets R_s
  (an extension of `--pr_counterex`).

New measures (method-free, besides CS):
- CS of conjunctions: the shortcut combined with each single literal of the true rule.
- Search interference: whether the no-int search keeps the true rule; the rank of the true rule and of its parents
  among the candidates.

### 13a. The stance: find the true rule, or prove it cannot be found without interventions (user, 2026-12-11)

User: it is not required to find the true rule without interventions. If it is found, good. If not, we must be able
to *prove* that the data cannot separate it from the shortcut combinations; only then do we intervene. Shortcut
combinations that are statistically equal to the true rule are a reasonable answer from observational data. The
attack point for a reviewer is "no-int rules worse than the GBM", if the cause is our search, not the data.

So "the true rule was not found" must have one of two causes, and the method must tell which:
- (a) **observationally indistinguishable**: the true rule and the shortcut combinations agree on the data up to
  noise. This is acceptable: report the set, then intervene.
- (b) **search failure**: the true rule is separable, but the beam dropped it or its parents. This is our bug and must
  be removed.

Current code: beam 300, children cap 150, max length 3; ranked by (Wilson) precision; no optimistic bound. A parent of
the true rule with low P can be pruned, so (b) is possible today. The disagreement analysis (cases 1 / 1b / 2 / 4,
synonyms) works on the kept pool only.

Plan:
1. **Search with a completeness certificate**: prune by an optimistic estimate (the best quality any refinement of a
   candidate can reach, from its coverage of positives, as in OPUS / optimistic-estimate subgroup discovery) instead
   of by the candidate's own precision. Then every rule within the language and length bound is either found or
   dominated by a rule the search kept. A "not found" can no longer come from (b). Cost: wider search; measure it.
2. **Equivalence sets (Rashomon set) instead of a single winner**: all rules whose quality is within statistical
   uncertainty of the best (e.g. tests on the disagreement region: onsets and FAs where exactly one of them fires,
   with a power check: "no difference detectable with n events"). Output: the set, its atom families, and per pair
   "separable / not separable with this data".
3. **Interventions requested from the set**, not from single kept rules: if the set contains rules from different
   atom families (true vs shortcut), request do() on the families that differ. This closes the risk of sec. 13 (a
   P 0.6 shortcut is only visible inside conjunctions).
4. **Claims and metrics** (V1g first):
   - no-int: the set contains the true rule (truth coverage), set size, the families in it, and a separability
     certificate: if the true rule is not chosen, the set shows it is tied;
   - no-int prediction is never worse than the GBM's because of search (the set's best equals the GBM on val);
   - with interventions: the set shrinks to the true rule's family;
   - a search-failure audit: inject the true rule into the candidates and check that it would be in the set (it must
     not be separable-better than everything found).

### 13b. Do we need "the" true rule? Several answers, and how to combine them at test time (user, 2026-12-11)

User: a phenomenon can have several valid explanations. Several rules, even several shortcuts, can explain it. They
are not the rules we wrote by hand, but they are statistically valid, in a sense equivalent to the truth. We can keep
several rules (several answers). Open: at test time, combine them by soft OR or by soft AND? (User: soft AND seems
wrong, but to be checked.)

Discussion:
- Two kinds of "equivalent to the truth":
  - (i) **synonyms**: equal on every distribution we care about (`veh.lead:Brake` vs `veh.centre:Brake` in V1). They
    are harmless; any of them is a right answer.
  - (ii) **observationally equivalent shortcuts**: equal on the train distribution, different under the shift
    (`veh.largest:Brake`). They are right answers for i.i.d. data, wrong under the shift.
- So the target is not a hand-written rule. It is the **invariant class**: the rules whose predictions do not change
  under the interventions that define the shift. Without interventions, the honest target is the equivalence set
  (13a) with its certificate. With interventions, it is the subset that survives them. The hand-written truth is
  only a reference for checking.
- Combining (glossary: coverage cluster = the onsets a group of rules explains):
  - **across coverage clusters** (different situations or causes, e.g. M1): **OR**. AND would kill the recall of
    every case but one.
  - **within a cluster** (alternative explanations of the same onsets): the choice matters only where they disagree,
    and under the shift these are exactly the counterexamples:
    - OR keeps the recall (the true rule fires on cause-only) but passes the shortcut's false alarms (distractor-only);
    - AND blocks those false alarms but loses cause-only recall;
    - a vote (soft mean) lies between.
    Without interventions none of them is right on those frames: the data does not say which rule is valid there.
  - The disagreement inside a cluster is itself the useful output: a **shift / uncertainty signal** at test time
    ("equivalent rules disagree: a situation never separated in train"). Options are to abstain, alarm with low
    confidence, or request the intervention for exactly that family pair.
- Proposal to test (V1 rho 1 no-int, V1g): structure OR over clusters; within a cluster AND / vote / OR. Report the
  flipped-test P / R / FA at the budgets, and the share of test frames where the cluster disagrees (as a shift
  detector: on the flipped test it should be high, on the independent test low).
- Expectation: within-cluster AND helps under our FA-budget protocol (FA matters), but costs recall exactly where the
  shortcut is absent. It is not a substitute for interventions; it makes the no-int answer conservative and
  calibrated.

### 13c. Rules that look good short but do not grow; safe pruning of the candidate pool (user, 2026-12-11)

User: some short rules look as good as, or better than, the true rule's prefix (P / R), but have no future. They
degrade when extended, while the true rule improves. In practice the true rule often does not enter the candidate
pool. The pool cannot grow without bound, so part of it must be removed early and **safely**. If no safe way exists,
the pool must be as large as possible, or grown greedily: search a small pool, and widen only when nothing is found.

The pruning steps of the current search (`candidates`, prim_rules.py ~1417):

| step | safe? | why |
|---|---|---|
| >= `pr_min_onsets` train onsets | safe | anti-monotone: an extension never covers more onsets |
| strict dominance (`--pr_child_dom_mode strict`) | safe | TP(r) <= TP(g), FP(g) <= FP(r): every extension g & x is at least as good as r & x (relevancy, Lavrac / Garriga); ties kept |
| beam cut (`pr_beam` 300) by the parent's own Wilson LB | **unsafe** | ranks by the current precision, not by what extensions can reach: exactly the user's case |
| children cap (`pr_children` 150) and family cap | **unsafe** | the same, per parent |

Plan:
1. **Diagnose first** with the existing `--pr_trace` (per depth: whether the true rule's sub-rules were in the beam,
   their rank, the rank of the missing atom among the parent's children). On E1 / V1 / V1g, find which unsafe step
   drops the true rule.
2. **Rank by potential, prune by a bound.**
   - Safe pruning needs an optimistic estimate: the best quality any extension within `pr_max_len` can reach.
   - For our target ("P >= hp with >= m onsets, most onsets"), a generic bound is the onsets the candidate covers.
     It is safe but weak.
   - At the last depth the bound is exact: evaluate all children.
   - Use the bound only for safety. For the order, use a heuristic for "growth": one-step lookahead
     (LB(best child) - LB(self)). The true rule's prefix has large growth; a short shortcut-like rule has little.
3. **Anytime search with a gap certificate (best-first widening).** Keep the pruned nodes with their bounds.
   - gap = max bound among pruned nodes - the quality threshold of the result (the best, or the Rashomon set's
     threshold).
   - gap <= 0: certified (nothing pruned could enter the result).
   - gap > 0: expand the pruned nodes with the highest bound (a small pool first, widened only where it could
     matter), until the gap closes or the budget ends.
   - Report the remaining gap: "uncertified within budget" is an honest result, different from "indistinguishable"
     (13a).
4. Synonyms with equal TP / FP are already kept as ties (strict dominance). They must stay a class (the
   representative slots), because they can differ under interventions.

### 13d. Symmetry of suspicion, and many shortcuts (user, 2026-12-11, on V2)

User: if the model suspects "the oncoming car stops -> I stop" as a shortcut, should it not equally suspect "red ->
I stop"? And with hundreds or thousands of shortcuts, is that where the method fails?

1. **Yes, the suspicion is symmetric.** From observational data, red and the oncoming stop are indistinguishable at
   rho 1. The disagreement analysis flags the *pair*, not one side. Only intervention outcomes break the symmetry:
   - do(remove the oncoming car): the ego still brakes, so the oncoming stop is no cause;
   - do(light green): the ego does not brake, so red is a cause.
   No prior says which one is the shortcut.
2. **Honest gap of the current pipeline:** the do-pairs exist only for the designed distractor
   (`--pr_int_agent vehd`); the method's request picks a *class* (veh), but the benchmark decides which entity can
   be intervened on. To be fair, both sides must be offered: do-pairs on every candidate entity / class (V2: the
   oncoming car and the light; the simulator has `remove_vehicle` and `tl_green`), and the method must choose the
   target from the tied set (13a: requests from the equivalence set).
3. **Many shortcuts: the cost scales with entity groups, not with rules.**
   - Observational data already removes refuted shortcuts (B1 / B1b: CS 0). Only the tied ones need interventions.
   - One do(entity) tests every rule that reads that entity's atoms at once. Thousands of shortcut rules over K
     entity groups need at most K interventions.
   - With group testing (do() on half of the groups at once) about log2 K, if one group is causal and effects are
     additive.
4. **Where it really fails** (to state in the paper):
   - (a) tied explanations whose entity cannot be intervened on (in the real world: lights, weather);
   - (b) shortcuts that are not tied to any entity, e.g. selection or clip-timing proxies (the V1 "near junction"
     rule). Entity interventions never test them;
   - (c) interactions (the cause needs several groups together), where group testing needs more interventions;
   - (d) more tied groups than the intervention budget.
   In those cases the method should output the tied set with its certificate, not a single rule (13a).
5. Experiment idea (scalability, the user's paper B): K distractor groups (K = 1, 2, 5, 10, 20) tied with the cause;
   interventions needed (adaptive / group testing) vs K, and accuracy at a fixed budget.


## 14. Planned experiments from the meeting of 2026-12-17

1. **Sim-to-real (SUMO -> ROAD++).** The user expects a direct transfer to be very hard: real scenes are far more
   varied than SUMO. So we transfer the primitives, the rule language and the search, not the learned rules.
   Measurements:
   - (a) the fraction of SUMO-learned rules that pass the ROAD++ val keep test;
   - (b) ROAD++ learning curves with 10 / 25 / 50 / 100% of the train videos, with and without the SUMO rules as a
     prior (seed candidates).
   Even if absolute transfer is weak, (b) can show a data-efficiency gain.
2. **LLM feedback.** The user's view: this is less "feedback" than shortcut removal. Design: the LLM replaces the
   generator as the query oracle of the intervention loop, answering "is literal X a cause of head Y?".
   - First on SUMO / CLEVR, where the true rules are known: measure the LLM's agreement with the oracle and the
     number of queries it needs.
   - Then on ROAD++.
   This turns point 2 into the same story as direction 1 (shortcut removal with few interventions).

## 15. Per-head module choice? (user question, 2026-12-18)

**Question.** Some modules (states, ego kinematics, pedestrian states) help some heads and hurt others. Can the
model learn which modules each head uses?

**Answer given.** Treat the modules as atom families of one language, and let the search choose literals. In
principle extra atoms cannot hurt a search that picks the best rules. Where they do hurt, the cause is in the method:
- the search budget (beam / children cap): more atoms crowd out good candidates;
- the winner's curse: more candidates means more spurious rules pass the val keep test. TurRht R+T .48 -> .24 with
  ego kinematics, while its list was unchanged.

This links to the principle "good rules must survive added atoms".

**Per-head module switching on val is not the first choice:**
- Most per-head differences (+-.03) are within test noise (100-140 onsets per head, recall SE ~.04-.05). A val choice
  would chase noise.
- It is close to the metric-targeted selection rejected on 2026-12-16.
- The GBM would need the same per-head choice for fairness.

**Plan:**
1. Union setting (all modules on) with the calibration split.
2. Diagnose each head where an added family lowers the score: which R rule changed, and does it hold on the
   calibration / test videos.
3. Fix the search / selection (family-level complexity penalty, calibration).

If still wanted: a nested choice among 2-3 module sets on val-rest, thresholds on the calibration split, the GBM
given the same choice. Report it as a variant, not as the main result.
