# SUMO information ablation (sumo_ped_l2; 72 runs)

Cells: test frame AP of R + T + list / of the GBM (same atoms); area: budget-matched recall over FA/min (0, 1], list / GBM. P = ROAD++-like perception (boxes, tracks, depth, ego odometry); A = + every annotation family; AM = + map / right of way / navigation. Brake heads (*) contain injected label-defined rules.

## detect [o, o+2 s)

| head | onsets | P | A | AM |
|---|---|---|---|---|
| AV-Mov | 321 | 0.87 / 0.93 <sub>0.79 / 0.67</sub> | 0.85 / 0.94 <sub>0.72 / 0.69</sub> | 0.92 / 0.97 <sub>0.81 / 0.79</sub> |
| AV-Stop | 118 | 0.68 / 0.84 <sub>0.73 / 0.75</sub> | 0.70 / 0.85 <sub>0.78 / 0.80</sub> | 0.83 / 0.90 <sub>0.86 / 0.85</sub> |
| Car:MovAway | 134 | 0.49 / 0.77 <sub>0.48 / 0.64</sub> | 0.54 / 0.81 <sub>0.49 / 0.69</sub> | 0.63 / 0.86 <sub>0.52 / 0.72</sub> |
| Car:MovTow | 39 | 0.15 / 0.43 <sub>0.42 / 0.58</sub> | 0.26 / 0.44 <sub>0.45 / 0.63</sub> | 0.29 / 0.53 <sub>0.50 / 0.65</sub> |
| Car:Stop | 144 | 0.36 / 0.59 <sub>0.42 / 0.43</sub> | 0.39 / 0.59 <sub>0.43 / 0.46</sub> | 0.56 / 0.79 <sub>0.56 / 0.70</sub> |
| Car:TurLft | 86 | 0.19 / 0.37 <sub>0.41 / 0.40</sub> | 0.18 / 0.42 <sub>0.44 / 0.44</sub> | 0.27 / 0.50 <sub>0.52 / 0.48</sub> |
| Car:TurRht | 71 | 0.20 / 0.36 <sub>0.37 / 0.45</sub> | 0.23 / 0.42 <sub>0.44 / 0.54</sub> | 0.29 / 0.52 <sub>0.55 / 0.55</sub> |
| Car:Brake* | 190 | 0.30 / 0.50 <sub>0.39 / 0.43</sub> | 0.32 / 0.51 <sub>0.39 / 0.44</sub> | 0.39 / 0.66 <sub>0.51 / 0.60</sub> |
| mean, native heads | | 0.42 / 0.61 <sub>0.52 / 0.56</sub> | 0.45 / 0.64 <sub>0.53 / 0.61</sub> | 0.54 / 0.72 <sub>0.62 / 0.68</sub> |

## anticipate [o-2 s, o)

| head | onsets | P | A | AM |
|---|---|---|---|---|
| AV-Mov | 351 | 0.79 / 0.79 <sub>0.45 / 0.26</sub> | 0.82 / 0.82 <sub>0.41 / 0.36</sub> | 0.76 / 0.86 <sub>0.66 / 0.48</sub> |
| AV-Stop | 126 | 0.29 / 0.60 <sub>0.56 / 0.61</sub> | 0.38 / 0.66 <sub>0.57 / 0.61</sub> | 0.42 / 0.74 <sub>0.61 / 0.64</sub> |
| Car:MovAway | 229 | 0.27 / 0.45 <sub>0.29 / 0.29</sub> | 0.32 / 0.59 <sub>0.31 / 0.44</sub> | 0.34 / 0.60 <sub>0.42 / 0.46</sub> |
| Car:MovTow | 98 | 0.29 / 0.32 <sub>0.50 / 0.44</sub> | 0.31 / 0.55 <sub>0.51 / 0.59</sub> | 0.34 / 0.59 <sub>0.54 / 0.58</sub> |
| Car:Stop | 181 | 0.15 / 0.29 <sub>0.17 / 0.17</sub> | 0.26 / 0.50 <sub>0.23 / 0.31</sub> | 0.37 / 0.69 <sub>0.55 / 0.49</sub> |
| Car:TurLft | 129 | 0.04 / 0.12 <sub>0.06 / 0.10</sub> | 0.16 / 0.36 <sub>0.50 / 0.39</sub> | 0.26 / 0.55 <sub>0.56 / 0.56</sub> |
| Car:TurRht | 109 | 0.03 / 0.13 <sub>0.09 / 0.16</sub> | 0.19 / 0.44 <sub>0.59 / 0.57</sub> | 0.29 / 0.63 <sub>0.67 / 0.66</sub> |
| Car:Brake* | 272 | 0.13 / 0.32 <sub>0.12 / 0.18</sub> | 0.21 / 0.47 <sub>0.21 / 0.30</sub> | 0.36 / 0.66 <sub>0.38 / 0.48</sub> |
| mean, native heads | | 0.27 / 0.39 <sub>0.30 / 0.29</sub> | 0.35 / 0.56 <sub>0.45 / 0.47</sub> | 0.40 / 0.67 <sub>0.57 / 0.55</sub> |

## forecast [o-4 s, o-2 s)

| head | onsets | P | A | AM |
|---|---|---|---|---|
| AV-Mov | 234 | 0.35 / 0.30 <sub>0.11 / 0.15</sub> | 0.41 / 0.33 <sub>0.17 / 0.19</sub> | 0.50 / 0.35 <sub>0.25 / 0.28</sub> |
| AV-Stop | 117 | 0.16 / 0.28 <sub>0.25 / 0.29</sub> | 0.29 / 0.30 <sub>0.34 / 0.39</sub> | 0.33 / 0.35 <sub>0.41 / 0.40</sub> |
| Car:MovAway | 150 | 0.04 / 0.13 <sub>0.02 / 0.05</sub> | 0.04 / 0.20 <sub>0.03 / 0.11</sub> | 0.05 / 0.22 <sub>0.04 / 0.11</sub> |
| Car:MovTow | 66 | 0.02 / 0.06 <sub>0.06 / 0.04</sub> | 0.06 / 0.18 <sub>0.19 / 0.20</sub> | 0.05 / 0.15 <sub>0.19 / 0.18</sub> |
| Car:Stop | 137 | 0.07 / 0.15 <sub>0.05 / 0.09</sub> | 0.15 / 0.23 <sub>0.09 / 0.15</sub> | 0.17 / 0.31 <sub>0.12 / 0.20</sub> |
| Car:TurLft | 90 | - / 0.06 <sub>- / 0.05</sub> | 0.05 / 0.12 <sub>0.11 / 0.10</sub> | 0.03 / 0.19 <sub>0.10 / 0.21</sub> |
| Car:TurRht | 83 | 0.03 / 0.06 <sub>0.03 / 0.07</sub> | 0.05 / 0.12 <sub>0.10 / 0.18</sub> | 0.11 / 0.24 <sub>0.17 / 0.30</sub> |
| Car:Brake* | 181 | 0.08 / 0.14 <sub>0.07 / 0.08</sub> | 0.09 / 0.16 <sub>0.07 / 0.10</sub> | 0.13 / 0.21 <sub>0.12 / 0.17</sub> |
| mean, native heads | | 0.11 / 0.16 <sub>0.09 / 0.12 (6)</sub> | 0.15 / 0.21 <sub>0.15 / 0.19</sub> | 0.18 / 0.26 <sub>0.18 / 0.24</sub> |

