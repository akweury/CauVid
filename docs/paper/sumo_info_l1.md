# SUMO information ablation (sumo_ped_l1; 36 runs)

Cells: test frame AP of R + T + list / of the GBM (same atoms); area: budget-matched recall over FA/min (0, 1], list / GBM. P = ROAD++-like perception (boxes, tracks, depth, ego odometry); A = + every annotation family; AM = + map / right of way / navigation. Brake heads (*) contain injected label-defined rules.

## anticipate [o-2 s, o)

| head | onsets | P | AM | O (oracle) |
|---|---|---|---|---|
| AV-Mov | 409 | 0.61 / 0.80 <sub>0.42 / 0.36</sub> | 0.77 / 0.86 <sub>0.67 / 0.54</sub> | 0.83 / 0.90 <sub>0.79 / 0.70</sub> |
| AV-Stop | 132 | 0.35 / 0.66 <sub>0.68 / 0.74</sub> | 0.59 / 0.86 <sub>0.76 / 0.86</sub> | 0.56 / 0.86 <sub>0.81 / 0.87</sub> |
| Car:Stop | 168 | 0.15 / 0.36 <sub>0.12 / 0.21</sub> | 0.38 / 0.74 <sub>0.45 / 0.60</sub> | 0.40 / 0.74 <sub>0.50 / 0.55</sub> |
| Car:TurLft | 119 | 0.05 / 0.14 <sub>0.10 / 0.13</sub> | 0.32 / 0.58 <sub>0.54 / 0.56</sub> | 0.37 / 0.66 <sub>0.54 / 0.64</sub> |
| Car:TurRht | 124 | 0.04 / 0.13 <sub>0.06 / 0.08</sub> | 0.31 / 0.72 <sub>0.69 / 0.72</sub> | 0.35 / 0.81 <sub>0.69 / 0.81</sub> |
| Car:Brake* | 273 | 0.19 / 0.33 <sub>0.16 / 0.17</sub> | 0.41 / 0.72 <sub>0.44 / 0.53</sub> | 0.43 / 0.73 <sub>0.51 / 0.52</sub> |
| mean, native heads | | 0.24 / 0.42 <sub>0.28 / 0.30 (5)</sub> | 0.47 / 0.75 <sub>0.62 / 0.66 (5)</sub> | 0.50 / 0.80 <sub>0.67 / 0.71 (5)</sub> |

## forecast [o-4 s, o-2 s)

| head | onsets | P | AM | O (oracle) |
|---|---|---|---|---|
| AV-Mov | 235 | 0.26 / 0.30 <sub>0.10 / 0.19</sub> | 0.39 / 0.26 <sub>0.22 / 0.24</sub> | 0.45 / 0.30 <sub>0.27 / 0.28</sub> |
| AV-Stop | 122 | 0.18 / 0.31 <sub>0.35 / 0.44</sub> | 0.46 / 0.49 <sub>0.52 / 0.75</sub> | 0.47 / 0.51 <sub>0.54 / 0.79</sub> |
| Car:Stop | 123 | 0.06 / 0.15 <sub>0.07 / 0.07</sub> | 0.20 / 0.42 <sub>0.17 / 0.30</sub> | 0.22 / 0.39 <sub>0.19 / 0.27</sub> |
| Car:TurLft | 89 | - / 0.07 <sub>- / 0.06</sub> | 0.18 / 0.23 <sub>0.23 / 0.29</sub> | 0.12 / 0.31 <sub>0.20 / 0.34</sub> |
| Car:TurRht | 74 | - / 0.05 <sub>- / 0.04</sub> | 0.06 / 0.24 <sub>0.20 / 0.25</sub> | 0.14 / 0.31 <sub>0.22 / 0.37</sub> |
| Car:Brake* | 186 | 0.06 / 0.16 <sub>0.07 / 0.09</sub> | 0.11 / 0.29 <sub>0.11 / 0.22</sub> | 0.11 / 0.27 <sub>0.11 / 0.19</sub> |
| mean, native heads | | 0.16 / 0.25 <sub>0.17 / 0.23 (3)</sub> | 0.26 / 0.33 <sub>0.27 / 0.37 (5)</sub> | 0.28 / 0.36 <sub>0.28 / 0.41 (5)</sub> |

