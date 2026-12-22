# Real to sim, step 1: atom alignment ROAD++ -> sumo_ped_l2 (train rates; atoms of the top 50 ROAD++ list rules)

cells: atoms | hold on SUMO | median neg-rate ratio SUMO/ROAD++ | informative on ROAD++ (lift >= 1.5) -> same direction on SUMO | Spearman of the neg rates (all shared atoms of the family)

| head | bound atoms | 3D metric | states | 2D box | heading | other |
|---|---|---|---|---|---|---|
| AV-Stop | 69 | 11 \| 11 \| 0.76 \| 7/8 \| 0.92 | 15 \| 15 \| 1.34 \| 11/13 \| 0.82 | 3 \| 3 \| 0.54 \| 3/3 \| 0.90 | 1 \| 1 \| 1.03 \| 0/1 \| 0.76 | – \| – \| – \| – \| 0.80 |
| AV-Mov | missing ( SUMO) | | | | | |
| Car_Stop | 0 | 29 \| 29 \| 0.82 \| 18/19 \| 0.92 | 13 \| 13 \| 1.10 \| 11/12 \| 0.88 | 17 \| 17 \| 1.61 \| 6/10 \| 0.91 | 5 \| 5 \| 0.18 \| 2/4 \| 0.72 | – \| – \| – \| – \| 0.82 |
| Car_MovAway | 0 | 39 \| 39 \| 1.08 \| 25/29 \| 0.93 | 22 \| 22 \| 1.04 \| 15/20 \| 0.89 | 11 \| 11 \| 0.78 \| 5/6 \| 0.91 | 1 \| 1 \| 0.42 \| 1/1 \| 0.72 | – \| – \| – \| – \| 0.79 |
| Car_MovTow | 0 | 42 \| 42 \| 1.36 \| 27/28 \| 0.93 | 9 \| 9 \| 1.00 \| 6/6 \| 0.89 | 8 \| 8 \| 1.08 \| 5/6 \| 0.91 | 4 \| 4 \| 1.04 \| 3/3 \| 0.72 | – \| – \| – \| – \| 0.79 |
| Car_TurRht | 0 | 22 \| 22 \| 0.67 \| 3/6 \| 0.93 | 13 \| 13 \| 2.02 \| 11/11 \| 0.89 | 14 \| 14 \| 0.75 \| 2/3 \| 0.91 | 11 \| 11 \| 5.40 \| 10/11 \| 0.74 | – \| – \| – \| – \| 0.79 |
| Car_TurLft | 0 | 24 \| 24 \| 0.78 \| 11/12 \| 0.93 | 18 \| 18 \| 1.46 \| 15/15 \| 0.89 | 9 \| 9 \| 0.57 \| 2/2 \| 0.91 | 14 \| 14 \| 4.43 \| 13/14 \| 0.73 | – \| – \| – \| – \| 0.79 |
| Car_Brake | 0 | 32 \| 32 \| 0.96 \| 16/17 \| 0.93 | 17 \| 17 \| 0.89 \| 11/11 \| 0.89 | 11 \| 11 \| 0.59 \| 5/5 \| 0.91 | – \| – \| – \| – \| 0.73 | – \| – \| – \| – \| 0.79 |

All heads: 3D metric: 199/199 hold, ratio 0.85, same direction 107/119; states: 107/107 hold, ratio 1.19, same direction 80/88; 2D box: 73/73 hold, ratio 0.81, same direction 28/35; heading: 36/36 hold, ratio 2.34, same direction 29/34
