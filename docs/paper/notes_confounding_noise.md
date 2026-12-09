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
