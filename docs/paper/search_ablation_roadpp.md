# ROAD++ search ablation (folds 0,1,2,3, 8 heads, R + T + list, perception only)

Budget-matched test recall (mean over heads and folds); area = mean recall over FA in (0, 1]; d area = paired difference to the full method per fold; sizes and search time = mean per head.

| variant | heads | @0.05 | @0.25 | @1 | area | d area per fold | kept | R | list | search s |
|---|---|---|---|---|---|---|---|---|---|---|
| full: strict dominance + seed slots, 150 children (`d3hpssofcnlq`) | 32 | 0.322 | 0.572 | 0.738 | 0.628 | +0.000 +0.000 +0.000 +0.000 | 851 | 14 | 837 | 66 |
| no dominance (`d3hpssofcnlndq`) | 32 | 0.310 | 0.570 | 0.727 | 0.622 | -0.018 +0.019 +0.011 -0.037 | 775 | 13 | 762 | 91 |
| no seed slots (`d3hpssofcnlnsq`) | 32 | 0.313 | 0.584 | 0.730 | 0.626 | +0.003 +0.004 -0.018 +0.002 | 810 | 14 | 797 | 209 |
| plain beam (neither) (`d3hpssofcnlpbq`) | 32 | 0.306 | 0.567 | 0.702 | 0.608 | -0.030 +0.016 -0.018 -0.049 | 682 | 13 | 669 | 86 |
| relaxed dominance (0.95) (`d3hpssofcnlrdq`) | 7 | 0.239 | 0.561 | 0.721 | 0.603 | -0.001 | 690 | 13 | 677 | 134 |
| full, 40 children (`d3hpssofcnlc40q`) | 32 | 0.324 | 0.576 | 0.708 | 0.616 | -0.015 +0.009 -0.032 -0.008 | 362 | 12 | 350 | 208 |
| plain beam, 40 children (`d3hpssofcnlpbc40q`) | 32 | 0.307 | 0.521 | 0.640 | 0.556 | -0.069 -0.055 -0.109 -0.055 | 235 | 12 | 224 | 73 |
