# Paper notes: noisy labels on ROAD++ pedestrians - the GBM learns something, the rules do not (2026-12-18)

## 1. Observation

- ROAD++ pedestrian action labels are noisy (human look at ped_viz clips; the user: every clip seen was wrong).
  Pedestrians move the whole clip, but Mov is labelled only on a slot. Labelling often starts only once the
  pedestrian is close. Many moving pedestrians per frame are not labelled.
- ped_diag numbers agree with this:
  - A Mov onset comes a median 6.8 s after the track starts.
  - Among tracked onsets with 3D, a speed or heading change is visible for .15-.34 of pedestrian onsets, against
    .58-.70 for vehicle onsets.
- The GBM still scores on the pedestrian heads (area .1-.2). Its top atoms are distance / size / scene cues
  (self:z<22, self:h>0.04, ped.any:off, veh.any:bottom), each with precision .01-.2. The rules find no precise rule:
  R is empty on Ped:Xing.

## 2. Reading (hypothesis, to be tested)

Write the label as y = behaviour AND annotator-attends. The attention part is a regularity of the labelling
process: annotators label a pedestrian once it is close or large. It is not a regularity of the world, but it is
still a regularity, so a discriminative learner fits P(y | x) including it.

The GBM can sum many weak cues of "about to be labelled". A precise-rule search needs a conjunction with precision
>= 0.9 and abstains, because the attention part is soft and inconsistent.

## 3. Good or bad?

- **On the benchmark score: bad.** It is a lower number, and annotation habits are part of what the benchmark
  rewards.
- **For the paper's claim: good, if shown.** Fitting annotator habits is a shortcut of the labelling process.
  - It would not transfer to other annotators or datasets.
  - It says nothing about pedestrians.
  - The rule learner's empty R is a diagnostic: the labels have no consistent explanation in the inputs. This fits
    "find or prove indistinguishable".
- **Caveat:** the rules also cannot express sums of weak cues in general. Abstention is only a virtue where the
  missing signal is noise. On a head with real but weak cues, it is a weakness.

## 4. Evidence needed (cheap first)

1. Gate control (d3hpsg, running 2026-12-18). The GBM sees only the target's box height, distance and track age.
   - Gate GBM ~ full GBM on pedestrians, but << on vehicles: the pedestrian score is annotation gating.
2. Statistical noise. Test onsets are 14-39 per pedestrian head. Report bootstrap intervals over videos before
   claiming GBM > rules there.
3. Do not extend this to the main heads without the same control. The GBM's lead at 1 FA/min on the 8 main heads
   (.754 vs list .563) is mostly the rules not spending the budget: the uncapped list (fill) reaches .694. If
   wanted, run d3hpsg on the main heads too. A gate GBM far below the full GBM there means the lead is real signal.

## 5. Paper framing (if 4.1 holds)

A short section, "Label noise: rules abstain where the black box fits the annotators". Three pieces of evidence:
- visibility statistics (ped_diag);
- clips (ped_viz);
- the gate control.

Pedestrian heads stay in the appendix. The main comparison is on the 8 heads whose labels follow visible motion.

## 6. Controlled version in SUMO (2026-12-18, implemented)

Instead of replaying ROAD++ trajectories (no map, partial 3D: too costly), the SUMO pedestrian labels (truth) pass
through a simulated annotator (prim_rules --pr_label_gate):
- g1: deterministic distance gate.
- g2: soft gate (random distance, delay, dropped tracks).

Test is scored on the gated labels and on the true labels. Expected outcomes:
- g1: a crisp gate is a learnable conjunction, so the rules should write it out (e.g. "just came within 15 m &
  walking"). The bias becomes auditable; the GBM hides the same bias.
- g2: the gate is random, so the rules should abstain while the GBM fits part of it. With true test labels this
  shows that the GBM's extra score is annotator habit, not behaviour. This cannot be shown on ROAD++, which has no
  true labels.

## 7. Gate control result (2026-12-18): hypothesis 2 not supported on ROAD++

The gate-only GBM loses as much on pedestrians as on vehicles (area: pedestrians .09-.21 -> .02-.07; Car:MovAway
.64 -> .30, Car:Brake .39 -> .07). The pedestrian score therefore does not come from the target's size / distance /
track age. The full GBM uses semantic location transitions (e.g. right pavement -> crossing from the left).

Rules are not uniformly worse on pedestrians either:
- they are ahead on Xing (fill .26 vs .09);
- they tie on Wait2X;
- they are behind on Mov and MovTow.

Consequence for the paper: drop the "the black box fits the annotators" claim for ROAD++. Keep the pedestrian heads
in the appendix with the label-noise evidence (sections 1 and 4). The controlled claim, if any, comes from SUMO
(section 6). An annotator habit that depends on scene context rather than on the target's size cannot be tested
without true labels.

## 8. SUMO label_gate result (2026-12-18)

- **Bias inflates the benchmark and hides the behaviour, for every learner.** With g1 (deterministic gate), the
  gated-test area rises 3-5x over clean labels; on true test labels the same models drop to ~0. The GBM keeps .21
  on Wait2X.
- **Auditability (supports the rule claim).** The g1 rules state the annotator rule as a conjunction of the true
  state and nearness: "self:bottom>0.7 & self:Xing", "self:z<21 & self:Wait2X". A reader sees "labelled only when
  crossing AND close". The GBM's atom list contains the same features, but not the conjunction.
- **Abstention under a random annotator (g2): weak evidence.** R is empty on Mov and Xing, but there are only 9 / 4
  gated test onsets. On Wait2X the rules do not abstain. To make this a claim: a larger dataset or pooled test
  splits, and a milder drop.

## 9. Auditability check (2026-12-18)

R rules of the form "own true state AND near cue" (self:z / h / bottom / hw / tau):
- Xing: 0 of 7 (g0) -> 7 of 8 (g1).
- Wait2X: 0 of 3 (g0) -> 7 of 8 (g1).
- Mov: 5 of 6 already in g0 (its g0 rules use the own family self:Mov* with small-box cues), so Mov is not a clean
  case.

The GBM's top atoms in g1 also name the ingredients (Xing: bottom>0.7, tau<3, Xing; Wait2X: hw<3, Wait2X), so its
feature ranking points to the cue too. The rules add two things:
- the conjunction ("only when crossing AND close");
- per-rule precision.

Claim it as "the rules state the annotator's rule", not as "the GBM hides it".

g2 Xing: the GBM's top split is ped.any:z<6.5@[10-20) (gain .60, another pedestrian very close). This looks like a
spurious cue fitted on few gated onsets, while the rules abstain. It is anecdotal (4 gated test onsets).
