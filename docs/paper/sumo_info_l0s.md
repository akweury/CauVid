# SUMO information ablation (sumo_ped_l0s; 36 runs)

Cells: test frame AP of R + T + list / of the GBM (same atoms); area: budget-matched recall over FA/min (0, 1], list / GBM. P = ROAD++-like perception (boxes, tracks, depth, ego odometry); A = + every annotation family; AM = + map / right of way / navigation. Brake heads (*) contain injected label-defined rules.

## anticipate [o-2 s, o)

| head | onsets | P | AM | O (oracle) |
|---|---|---|---|---|
| AV-Mov | 303 | 0.64 / 0.80 <sub>0.45 / 0.36</sub> | 0.79 / 0.87 <sub>0.76 / 0.60</sub> | 0.79 / 0.90 <sub>0.75 / 0.73</sub> |
| AV-Stop | 98 | 0.27 / 0.59 <sub>0.61 / 0.64</sub> | 0.63 / 0.82 <sub>0.90 / 0.79</sub> | 0.62 / 0.86 <sub>0.84 / 0.81</sub> |
| Car:Stop | 25 | - / 0.41 <sub>- / 0.28</sub> | 0.49 / 0.69 <sub>0.36 / 0.45</sub> | 0.42 / 0.76 <sub>0.35 / 0.56</sub> |
| Car:TurLft | 18 | - / 0.09 <sub>- / 0.05</sub> | 0.34 / 0.50 <sub>0.43 / 0.32</sub> | 0.28 / 0.47 <sub>0.49 / 0.39</sub> |
| Car:TurRht | 17 | - / 0.11 <sub>- / 0.06</sub> | 0.32 / 0.63 <sub>0.66 / 0.82</sub> | 0.26 / 0.53 <sub>0.71 / 0.54</sub> |
| Car:Brake* | 39 | - / 0.33 <sub>- / 0.18</sub> | 0.23 / 0.72 <sub>0.26 / 0.58</sub> | 0.25 / 0.71 <sub>0.27 / 0.51</sub> |
| mean, native heads | | 0.45 / 0.69 <sub>0.53 / 0.50 (2)</sub> | 0.52 / 0.70 <sub>0.62 / 0.60 (5)</sub> | 0.47 / 0.70 <sub>0.63 / 0.61 (5)</sub> |

## forecast [o-4 s, o-2 s)

| head | onsets | P | AM | O (oracle) |
|---|---|---|---|---|
| AV-Mov | 154 | 0.15 / 0.22 <sub>0.07 / 0.12</sub> | 0.29 / 0.21 <sub>0.22 / 0.20</sub> | 0.37 / 0.25 <sub>0.23 / 0.24</sub> |
| AV-Stop | 94 | 0.06 / 0.24 <sub>0.08 / 0.31</sub> | 0.55 / 0.53 <sub>0.69 / 0.69</sub> | 0.55 / 0.57 <sub>0.77 / 0.82</sub> |
| Car:Stop | 23 | - / 0.16 <sub>- / 0.10</sub> | 0.19 / 0.34 <sub>0.14 / 0.26</sub> | 0.16 / 0.38 <sub>0.15 / 0.30</sub> |
| Car:TurLft | 9 | - / 0.08 <sub>- / 0.07</sub> | - / 0.21 <sub>- / 0.21</sub> | 0.05 / 0.33 <sub>0.00 / 0.24</sub> |
| Car:TurRht | 13 | - / 0.05 <sub>- / 0.05</sub> | 0.06 / 0.18 <sub>0.15 / 0.21</sub> | 0.16 / 0.24 <sub>0.26 / 0.28</sub> |
| Car:Brake* | 27 | - / 0.22 <sub>- / 0.07</sub> | 0.26 / 0.34 <sub>0.24 / 0.26</sub> | 0.21 / 0.35 <sub>0.20 / 0.31</sub> |
| mean, native heads | | 0.10 / 0.23 <sub>0.08 / 0.22 (2)</sub> | 0.27 / 0.32 <sub>0.30 / 0.34 (4)</sub> | 0.26 / 0.35 <sub>0.28 / 0.38 (5)</sub> |

