# Who finds the shortcut: rules vs black box + permutation importance (flipped test @ 0.25 FA/min, event P / R / FA/min, val thresholds)

Same k = 2 do-pairs on the distractor's class for everyone; 'own discovery' = the black box intervenes only if the distractor's class is its top agent class by grouped permutation importance on val, then the same verification + ban. (GBM + our ban) uses the rules' finding: not a baseline. n = intervention seeds.

## V1 truck, rho 100 (sumo_confv_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 0.85 / 1.00 / 0.27 | 0.00 / 0.00 / 1.51 | 0.22 / 0.20 / 1.13 | – | 0.42 / 0.74 / 1.49 | – | 0.78 / 0.99 / 0.42 | requests veh | – |
| 0.1 | 1.00 / 0.90 / 0.00 | 0.46 / 0.90 / 1.61 | 0.01 / 0.01 / 1.70 | 0.42 / 0.78 / 1.63 | – | 0.42 / 0.79 / 1.65 | – | 0.57 / 0.90 / 1.04 | requests veh | – |
| 0.3 | 0.87 / 0.69 / 0.15 | 0.39 / 0.69 / 1.61 | 0.00 / 0.00 / 1.68 | 0.38 / 0.66 / 1.63 | – | 0.38 / 0.69 / 1.66 | – | 0.50 / 0.69 / 1.05 | requests veh | – |

## V1 truck, rho 90 (sumo_confv_90)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.87 / 1.00 / 0.22 | 1.00 / 1.00 / 0.00 | – | 1.00 / 1.00 / 0.00 | – | 0.88 / 1.00 / 0.21 | no request - | – |
| 0.1 | 0.96 / 0.91 / 0.06 | 0.71 / 0.91 / 0.54 | 0.69 / 0.91 / 0.62 | 0.68 / 0.91 / 0.66 | – | 0.47 / 0.91 / 1.56 | – | 0.87 / 0.91 / 0.22 | requests veh | – |
| 0.3 | 0.92 / 0.69 / 0.09 | 0.59 / 0.69 / 0.72 | 0.49 / 0.72 / 1.15 | 0.50 / 0.72 / 1.08 | – | 0.46 / 0.72 / 1.26 | – | 0.68 / 0.72 / 0.55 | requests veh | – |

## V1g close lead, rho 100 (sumo_confg_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 0.99 / 0.00 | 0.61 / 0.99 / 0.87 | 0.59 / 0.99 / 1.01 | – | – | 0.57 / 1.00 / 1.08 | – | 0.58 / 0.99 / 1.05 | requests veh | – |
| 0.1 | 0.99 / 0.91 / 0.02 | 0.59 / 0.91 / 0.87 | 0.58 / 0.91 / 0.92 | – | – | 0.58 / 0.92 / 0.97 | – | 0.58 / 0.91 / 0.91 | requests veh | – |
| 0.3 | 1.00 / 0.70 / 0.00 | 0.50 / 0.71 / 0.97 | 0.53 / 0.76 / 1.03 | – | – | 0.50 / 0.74 / 1.08 | – | 0.54 / 0.70 / 0.82 | requests veh | – |

## V2 red light, rho 100 (sumo_conftl_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | – | – | 0.15 / 0.19 / 1.71 | – | 1.00 / 1.00 / 0.00 | requests tl,veh | – |
| 0.1 | 0.88 / 0.90 / 0.19 | 0.00 / 0.00 / 1.65 | 0.03 / 0.04 / 1.97 | – | – | 0.05 / 0.06 / 1.74 | – | 1.00 / 0.86 / 0.00 | requests tl,veh | – |
| 0.3 | 0.83 / 0.64 / 0.19 | 0.00 / 0.00 / 1.65 | 0.01 / 0.01 / 1.70 | – | – | 0.04 / 0.04 / 1.69 | – | 0.66 / 0.64 / 0.51 | requests tl,veh | – |

## V2 red light, rho 90 (sumo_conftl_90)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | – | – | 1.00 / 1.00 / 0.00 | – | 1.00 / 1.00 / 0.00 | requests tl,veh | – |
| 0.1 | 1.00 / 0.89 / 0.00 | 0.48 / 0.89 / 1.49 | 0.48 / 0.89 / 1.44 | – | – | 0.63 / 0.89 / 0.79 | – | 0.96 / 0.90 / 0.06 | requests tl,veh | – |
| 0.3 | 1.00 / 0.63 / 0.00 | 0.38 / 0.65 / 1.58 | 0.38 / 0.66 / 1.62 | – | – | 0.40 / 0.66 / 1.51 | – | 0.64 / 0.64 / 0.55 | requests tl,veh | – |

## E1 yield, rho 100 (sumo_conf2_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 0.99 / 0.00 | 0.99 / 1.00 / 0.03 | – | 0.79 / 1.00 / 0.70 | – | 1.00 / 1.00 / 0.00 | requests ped | – |
| 0.1 | 0.95 / 0.92 / 0.13 | 0.82 / 0.92 / 0.53 | 0.79 / 0.92 / 0.67 | 0.80 / 0.90 / 0.61 | – | 0.73 / 0.92 / 0.89 | – | 0.82 / 0.92 / 0.59 | requests ped | – |
| 0.3 | 0.86 / 0.62 / 0.27 | 0.75 / 0.65 / 0.58 | 0.60 / 0.36 / 0.67 | 0.63 / 0.42 / 0.67 | – | 0.00 / 0.00 / 0.66 | – | 0.73 / 0.58 / 0.61 | requests ped | – |

## E1 yield, rho 90 (sumo_conf2_90)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.96 / 1.00 / 0.11 | – | 0.82 / 1.00 / 0.59 | – | 1.00 / 1.00 / 0.00 | no request - | – |
| 0.1 | 0.97 / 0.92 / 0.08 | 0.88 / 0.92 / 0.35 | 0.79 / 0.92 / 0.67 | 0.83 / 0.92 / 0.53 | – | 0.80 / 0.89 / 0.59 | – | 0.82 / 0.92 / 0.54 | requests ped | – |
| 0.3 | 0.85 / 0.55 / 0.26 | 0.41 / 0.15 / 0.61 | 0.67 / 0.46 / 0.62 | 0.62 / 0.33 / 0.59 | – | 0.55 / 0.30 / 0.66 | – | 0.67 / 0.37 / 0.53 | requests ped | – |

## B1b crossing, rho 100 (sumo_confpw_100)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 / 0.91 / 0.00 | 1.00 / 0.60 / 0.00 | 0.99 / 0.92 / 0.01 | 0.99 / 0.92 / 0.00 | – | 0.95 / 0.92 / 0.03 | – | 0.38 / 0.98 / 1.16 | requests ped | – |
| 0.1 | 0.87 / 0.79 / 0.08 | 0.38 / 0.79 / 0.87 | 0.65 / 0.82 / 0.31 | 0.73 / 0.82 / 0.20 | – | 0.57 / 0.81 / 0.41 | – | 1.00 / 0.79 / 0.00 | requests ped | – |
| 0.3 | 0.98 / 0.63 / 0.01 | 0.60 / 0.63 / 0.28 | 1.00 / 0.63 / 0.00 | 0.95 / 0.64 / 0.02 | – | 0.98 / 0.63 / 0.01 | – | 0.86 / 0.67 / 0.08 | requests ped | – |

## B1b crossing, rho 90 (sumo_confpw_90)

| eps | rules (ours) | rules no-int | GBM | GBM + do data | GBM + own discovery | Transformer | Transformer + own discovery | (GBM + our ban) | rules request | GBM discovery |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.88 / 0.88 / 0.09 | 1.00 / 0.89 / 0.00 | 0.78 / 0.99 / 0.20 | 1.00 / 0.93 / 0.00 | – | 0.70 / 0.99 / 0.31 | – | 0.84 / 0.96 / 0.13 | requests ped | – |
| 0.1 | 0.96 / 0.77 / 0.03 | 0.87 / 0.82 / 0.08 | 0.90 / 0.82 / 0.07 | 0.87 / 0.82 / 0.09 | – | 0.88 / 0.82 / 0.08 | – | 0.64 / 0.86 / 0.37 | requests ped | – |
| 0.3 | 0.97 / 0.62 / 0.01 | 0.80 / 0.62 / 0.11 | 0.99 / 0.64 / 0.00 | 0.99 / 0.66 / 0.00 | – | 1.00 / 0.63 / 0.00 | – | 0.96 / 0.64 / 0.02 | requests ped | – |

