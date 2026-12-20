# ROAD++ search ablation (folds 0, 8 heads, R + T + list, perception only)

Budget-matched test recall (mean over heads and folds); area = mean recall over FA in (0, 1]; d area = paired difference to the full method per fold; sizes and search time = mean per head.

| variant | heads | @0.05 | @0.25 | @1 | area | d area per fold | kept | R | list | search s |
|---|---|---|---|---|---|---|---|---|---|---|
| full: strict dominance + seed slots, 150 children (`d3hpssofcnlq`) | 8 | 0.291 | 0.558 | 0.729 | 0.609 | +0.000 | 646 | 13 | 633 | 55 |
| no dominance (`d3hpssofcnlndq`) | 8 | 0.274 | 0.552 | 0.691 | 0.591 | -0.018 | 538 | 12 | 526 | 81 |
| no seed slots (`d3hpssofcnlnsq`) | 8 | 0.284 | 0.576 | 0.718 | 0.612 | +0.003 | 614 | 12 | 601 | 186 |
| plain beam (neither) (`d3hpssofcnlpbq`) | 8 | 0.279 | 0.540 | 0.664 | 0.579 | -0.030 | 458 | 12 | 446 | 76 |
| relaxed dominance (0.95) (`d3hpssofcnlrdq`) | 7 | 0.239 | 0.561 | 0.721 | 0.603 | -0.001 | 690 | 13 | 677 | 134 |
| full, 40 children (`d3hpssofcnlc40q`) | 7 | 0.251 | 0.544 | 0.723 | 0.601 | -0.003 | 309 | 12 | 297 | 205 |
| plain beam, 40 children (`d3hpssofcnlpbc40q`) | 8 | 0.273 | 0.507 | 0.629 | 0.540 | -0.069 | 164 | 9 | 155 | 60 |
