# Teaching example: the horse and the word "horse"

A toy example for talks and for the paper's introduction. It shows when observational data cannot tell a cause
from a shortcut, and why a few interventions can. Written 2026-12-09, from the user's idea, corrected with them.

## The task

Images are labelled positive if they **show a horse**. The rule we want: "the image shows a horse". A shortcut is
available: some images also carry the word *horse* in the top-left corner.

Two atoms a rule learner can use:
- `horse_img`: a horse detector fires. This is the cause, seen through a perception step.
- `horse_word`: the word "horse" is present. This is a distractor.

## Version A: pure confounding (rho = 1, no perception noise)

| image | content | label | horse_img | horse_word |
|---|---|---|---|---|
| 1 | horse + word | + | 1 | 1 |
| 2 | horse + word | + | 1 | 1 |
| 3 | horse + word | + | 1 | 1 |
| 4 | cat | - | 0 | 0 |
| 5 | empty | - | 0 | 0 |

- "horse_img": recall 3/3, precision 1. "horse_word": recall 3/3, precision 1. **An exact tie.**
- No image has one atom without the other. So no observational statistic, and no screening-off test, can separate
  the two. Choosing by rank is a coin flip.

## Version B: confounding plus perception noise (eps > 0)

| image | content | label | horse_img | horse_word |
|---|---|---|---|---|
| 1 | horse + word | + | 1 | 1 |
| 2 | horse + word | + | 1 | 1 |
| 3 | horse (**detector misses it**) + word | + | **0** | 1 |
| 4 | cat | - | 0 | 0 |
| 5 | empty | - | 0 | 0 |

- "horse_img": recall 2/3, precision 1. "horse_word": recall **3/3**, precision 1.
- **The shortcut now looks better than the cause.** A learner that selects on observational data picks the word.
- The noise is in perception (the horse is there but not recognised), not in the label. This is the SUMO case:
  the stop sign is missed, the car still brakes, and the label is correct.

## Interventions: change one thing, ask the world

- Erase the word in image 1 and ask the world (the labeller / the simulator): still positive, because the horse is
  still there. "horse_word" predicts negative, so it is wrong; "horse_img" is right.
- Write "horse" on image 4 (the cat): still negative. "horse_word" raises a false alarm.

One or two such pairs refute the shortcut in both versions. The outcome comes from the world, not from the model.
That is the difference from adding more observational data.

## Three kinds of rules

Add a third candidate, "the image contains brown", and a brown dog among the negatives:

| kind | example | can observational data eliminate it? |
|---|---|---|
| statistically worse | "contains brown" (fires on the brown dog: precision < 1) | **yes**, no intervention needed |
| statistically indistinguishable | "horse_word" in version A (exact tie) | no: needs an intervention |
| statistically *better* but a shortcut | "horse_word" in version B (higher recall) | no, and observational selection even prefers it: needs an intervention |

The method spends interventions only on the last two kinds. These form the Rashomon set of the competing rules:
the rules whose performance cannot be told apart from the best one's.

## Mapping to the SUMO confounding benchmark (`notes_confounding_noise.md`)

| toy | SUMO `sumo_conf2_<rho>` |
|---|---|
| horse | the junction control says stop (all-way stop / side road) |
| horse detector `horse_img` | perceived `bk:must_yield` (stop sign seen) |
| word "horse" | a pedestrian on the sidewalk near the junction |
| label | the ego brakes |
| version A | rho = 1, eps = 0: the true rule and the pedestrian rule tie on val |
| version B | rho = 1, eps > 0: "cause OR pedestrian" covers more val onsets than the cause (sec. 3: eps 0.1, 171 vs 159 onsets) |
| "contains brown" | e.g. "near the stop line" alone (val precision 0.71: removed without interventions) |
| erase the word / write it on the cat | do(pedestrian) pairs: the same seed, with and without the pedestrian (`--pr_int`) |
| result | 10 pairs: the pedestrian rules follow the pedestrian in 8 of 10 pairs while the brakes do not; R becomes the true rule (sec. 12) |
