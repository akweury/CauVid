# Who finds the shortcut: rules vs black box + permutation importance (flipped test @ 0.25 FA/min, event P / R / FA/min, val thresholds)

Same k = 2 do-pairs on the distractor's class for everyone; 'own discovery' = the black box intervenes only if the distractor's class is its top agent class by grouped permutation importance on val, then the same verification + ban. (GBM + our ban) uses the rules' finding: not a baseline. n = intervention seeds.

## V1 truck, rho 100 (sumo_confv_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 0.85 / 1.00 / 0.27 | 0.00 / 0.00 / 1.51 | 0.22 / 0.20 / 1.13 | 0.78 / 0.99 / 0.42 | 0.42 / 0.74 / 1.49 | – | 0.78 / 0.99 / 0.42 | requests veh | rank 1 (runs; veh +0.766, ped +0.000, cyc +0.000) |
| 0.1 | 1.00 / 0.90 / 0.00 | 0.46 / 0.90 / 1.61 | 0.01 / 0.01 / 1.70 | 0.42 / 0.78 / 1.63 | 0.57 / 0.90 / 1.04 | 0.42 / 0.79 / 1.65 | – | 0.57 / 0.90 / 1.04 | requests veh | rank 1 (runs; veh +0.755, ped +0.000, cyc +0.000) |
| 0.3 | 0.87 / 0.69 / 0.15 | 0.39 / 0.69 / 1.61 | 0.00 / 0.00 / 1.68 | 0.38 / 0.66 / 1.63 | 0.50 / 0.69 / 1.05 | 0.38 / 0.69 / 1.66 | – | 0.50 / 0.69 / 1.05 | requests veh | rank 1 (runs; veh +0.746, ped +0.000, cyc +0.000) |

## V1g close lead, rho 100 (sumo_confg_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 0.99 / 0.00 | 0.61 / 0.99 / 0.87 | 0.59 / 0.99 / 1.01 | – | 0.58 / 0.99 / 1.05 | 0.57 / 1.00 / 1.08 | – | 0.58 / 0.99 / 1.05 | requests veh | rank 1 (runs; veh +0.760, ped +0.000, cyc +0.000) |
| 0.1 | 0.99 / 0.91 / 0.02 | 0.59 / 0.91 / 0.87 | 0.58 / 0.91 / 0.92 | – | 0.58 / 0.91 / 0.91 | 0.58 / 0.92 / 0.97 | – | 0.58 / 0.91 / 0.91 | requests veh | rank 1 (runs; veh +0.746, ped +0.000, cyc +0.000) |
| 0.3 | 1.00 / 0.70 / 0.00 | 0.50 / 0.71 / 0.97 | 0.53 / 0.76 / 1.03 | – | 0.54 / 0.70 / 0.82 | 0.50 / 0.74 / 1.08 | – | 0.54 / 0.70 / 0.82 | requests veh | rank 1 (runs; veh +0.726, ped +0.000, cyc +0.000) |

## V2 red light, rho 100 (sumo_conftl_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | – | 1.00 / 1.00 / 0.00 | 0.15 / 0.19 / 1.71 | – | 1.00 / 1.00 / 0.00 | requests tl,veh | rank 2 (missed; tl +0.705, veh +0.037, ped +0.000, cyc +0.000) |
| 0.1 | 0.88 / 0.90 / 0.19 | 0.00 / 0.00 / 1.65 | 0.03 / 0.04 / 1.97 | – | 1.00 / 0.86 / 0.00 | 0.05 / 0.06 / 1.74 | – | 1.00 / 0.86 / 0.00 | requests tl,veh | rank 1 (runs; veh +0.381, tl +0.128, ped +0.000, cyc +0.000) |
| 0.3 | 0.83 / 0.64 / 0.19 | 0.00 / 0.00 / 1.65 | 0.01 / 0.01 / 1.70 | – | 0.66 / 0.64 / 0.51 | 0.04 / 0.04 / 1.69 | – | 0.66 / 0.64 / 0.51 | requests tl,veh | rank 1 (runs; veh +0.487, tl +0.099, ped +0.000, cyc +0.000) |

## E1 yield, rho 100 (sumo_conf2_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 0.99 / 0.00 | 0.99 / 1.00 / 0.03 | 1.00 / 1.00 / 0.00 | 0.79 / 1.00 / 0.70 | – | 1.00 / 1.00 / 0.00 | requests ped | rank 1 (runs; ped +0.004, veh +0.000, cyc +0.000) |
| 0.1 | 0.95 / 0.92 / 0.13 | 0.82 / 0.92 / 0.53 | 0.79 / 0.92 / 0.67 | 0.80 / 0.90 / 0.61 | 0.82 / 0.92 / 0.59 | 0.73 / 0.92 / 0.89 | – | 0.82 / 0.92 / 0.59 | requests ped | rank 1 (runs; ped +0.235, veh +0.000, cyc +0.000) |
| 0.3 | 0.86 / 0.62 / 0.27 | 0.75 / 0.65 / 0.58 | 0.60 / 0.36 / 0.67 | 0.63 / 0.42 / 0.67 | 0.73 / 0.58 / 0.61 | 0.00 / 0.00 / 0.66 | – | 0.73 / 0.58 / 0.61 | requests ped | rank 1 (runs; ped +0.271, veh +0.000, cyc +0.000) |

## B1b crossing, rho 100 (sumo_confpw_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 0.91 / 0.00 | 1.00 / 0.60 / 0.00 | 0.99 / 0.92 / 0.01 | 0.99 / 0.92 / 0.00 | – | 0.95 / 0.92 / 0.03 | – | 0.38 / 0.98 / 1.16 | requests ped | – |
| 0.1 | 0.87 / 0.79 / 0.08 | 0.38 / 0.79 / 0.87 | 0.65 / 0.82 / 0.31 | 0.73 / 0.82 / 0.20 | – | 0.57 / 0.81 / 0.41 | – | 1.00 / 0.79 / 0.00 | requests ped | – |
| 0.3 | 0.98 / 0.63 / 0.01 | 0.60 / 0.63 / 0.28 | 1.00 / 0.63 / 0.00 | 0.95 / 0.64 / 0.02 | – | 0.98 / 0.63 / 0.01 | – | 0.86 / 0.67 / 0.08 | requests ped | – |

