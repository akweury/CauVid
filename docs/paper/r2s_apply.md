# Real to sim G5: ROAD++ rules on sumo_ped_l2 without relearning

Cells: event recall / FA per min on test at the budget (thresholds on that dataset's val). ROAD++ and native: R + timing + list; transfer: R + list (no timing corrector), zero-shot: the source's own tau. Frame AP: R (+ timing) + list.

| head | rules R / list transferable | R alone P / R / FA (transfer) | list score | ROAD++ @0.25 | transfer @0.25 | zero-shot @0.25 | native @0.25 | ROAD++ @1 | transfer @1 | zero-shot @1 | native @1 | AP ROAD++ | AP transfer | AP native |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AV-Stop | 9/9 / 885/885 | 0.91 / 0.25 / 0.06 | max | 0.74 / 0.19 | 0.58 / 0.27 | 0.25 / 0.06 | 0.92 / 0.41 | 0.94 / 0.95 | 0.70 / 0.25 | 0.72 / 0.25 | 1.00 / 1.03 | 0.539 | 0.426 | 0.859 |
| AV-Mov | 20/20 / 717/717 | 0.75 / 0.69 / 2.80 | max | 0.07 / 0.00 | 0.00 / 0.00 | 0.69 / 2.80 | 0.39 / 0.03 | 0.57 / 0.76 | 0.00 / 0.00 | 0.69 / 2.80 | 0.74 / 0.51 | 0.487 | 0.618 | 0.764 |
| Car:Stop | 18/18 / 424/424 | 0.59 / 0.26 / 0.36 | max | 0.23 / 0.20 | 0.12 / 0.13 | 0.26 / 0.36 | 0.56 / 0.45 | 0.51 / 0.58 | 0.55 / 0.95 | 0.26 / 0.37 | 0.71 / 1.04 | 0.179 | 0.266 | 0.547 |
| Car:MovAway | 18/19 / 1918/1918 | 0.58 / 0.40 / 0.44 | max | 0.39 / 0.06 | 0.24 / 0.26 | 0.40 / 0.44 | 0.54 / 0.08 | 0.78 / 0.89 | 0.59 / 0.98 | 0.47 / 0.53 | 0.76 / 0.77 | 0.386 | 0.513 | 0.747 |
| Car:MovTow | 3/3 / 70/70 | 0.70 / 0.15 / 0.03 | max | 0.65 / 0.42 | 0.18 / 0.17 | 0.49 / 0.98 | 0.28 / 0.23 | 0.72 / 0.61 | 0.41 / 0.60 | 0.72 / 2.47 | 0.59 / 0.66 | 0.369 | 0.125 | 0.242 |
| Car:TurRht | 7/7 / 200/200 | 0.64 / 0.45 / 0.17 | max | 0.68 / 0.11 | 0.55 / 0.27 | 0.00 / 0.00 | 0.80 / 0.22 | 0.78 / 0.32 | 0.92 / 1.18 | 0.93 / 1.22 | 0.92 / 0.51 | 0.386 | 0.399 | 0.650 |
| Car:TurLft | 5/5 / 207/207 | 0.54 / 0.29 / 0.19 | max | 0.63 / 0.12 | 0.29 / 0.19 | 0.17 / 0.02 | 0.55 / 0.16 | 0.73 / 0.22 | 0.66 / 0.75 | 0.26 / 0.11 | 0.89 / 0.72 | 0.271 | 0.318 | 0.500 |
| Car:Brake | 20/20 / 644/644 | 0.85 / 0.39 / 0.13 | max | 0.27 / 0.12 | 0.43 / 0.12 | 0.39 / 0.13 | 0.84 / 0.13 | 0.64 / 0.88 | 0.64 / 0.44 | 0.64 / 0.44 | 0.97 / 0.75 | 0.195 | 0.469 | 0.748 |

Atoms missing on SUMO (rules left out), most frequent:

- AV-Stop: none
- AV-Mov: none
- Car:Stop: none
- Car:MovAway: `veh.any:ttc<{2,3.4}@{[5-20),[10-20)}` 1
- Car:MovTow: none
- Car:TurRht: none
- Car:TurLft: none
- Car:Brake: none
