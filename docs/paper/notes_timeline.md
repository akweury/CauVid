# Timeline to the January 2027 submission (agreed 2026-12-14)

Deadlines: main experiments done and **abstract submitted by 2027-01-14**; **full paper by 2027-01-22**.
Rule: finish as early as possible; when a week slips, cut from the "optional" list, never move the freeze.

| week | dates | SUMO | ROAD++ | writing |
|---|---|---|---|---|
| 1 | 12-14 .. 12-20 | finish the base benchmark: E1 / B1b p7, do(green) fixpoint, V1 rho 0.9 rerun; main tables complete for 5 envs | step 4: p7 primitives on ROAD++ annotations (what transfers, what is SUMO-only); step 5: shortcut search (noint + disagreement audit) | update report + tables as results come |
| 2 | 12-21 .. 12-27 | V4 (occlusion / memory): design, small run, scene checks, full generation, do-pairs | step 6 pilot: perception-level intervention (delete boxes) + 2 human "would it still brake?" queries on the found shortcut | method section draft |
| 3 | 12-28 .. 01-03 | V4 int chain; M1 (disjunctive cause) design + generation; method-chosen intervention targets (on-request) as default on all envs | step 7: shift split on ROAD++ (cause without distractor / distractor without cause, or cross-location); baselines GBM / Transformer | benchmark section draft; figures (noise table, confounding-strength curve) |
| 4 | 01-04 .. 01-10 | M1 int chain; seeds (3) for the main table; k budget curve (k = 0, 1, 2, 5) on V1g / V2 | ROAD++ main result table | intro + related work draft; **experiment freeze 01-10** |
| 5 | 01-11 .. 01-14 | only reruns of failed cells | only reruns | results section; **abstract draft 01-12, submit 01-14** |
| 6 | 01-15 .. 01-22 | none | none | full draft 01-18, internal review 01-19 / 20, **submit 01-21** (one day buffer) |

Optional (cut first, in this order): combined scene, M2, A1 agent head, ROAD++ human queries beyond 2 pairs.

Risks:
- Real-video interventions (ROAD++ step 6): start the pilot in week 1-2; fallback = perception-level intervention + natural matched pairs.
- do(green) may not converge with 2 pairs: report it honestly as a limitation of rule-level tests if the fixpoint fails.
- Christmas week capacity: keep week 2 to generation / long runs that need no interaction.
