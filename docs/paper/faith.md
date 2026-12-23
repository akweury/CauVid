# C1 faithfulness: is the explanation the decision? (ROAD++, perception only, s211f0)

Each system explains its own test alarms (first frame of an alarm episode; up to 200) at its val operating point of the budget. Size: median atoms. suff ctx: share of held-out contexts without an alarm in which inserting the explanation raises the alarm (is it the reason whatever else holds?); comp: falsifying it removes the alarm. Rules only = R alone or the ranked list (no timing corrector): sufficient by construction, the test checks it. R+T+list adds the timing corrector T (a GBM on context). GBM anchor: the fewest literals raising the alarm in >= 95 % of separate fit contexts (Anchors-style, capped at 30 literals; '>30 (share)': most alarms have no such anchor); occl@5: top 5 of leave-one-out occlusion.

Rules runs: `rph_d3hpssofcnlrgqf-s211f0_*` (fallback `rph_d3hpssofcnlrgf-s211f0_*`); GBM runs: `rph_d3hpssofcnlrgf-s211f0_*`.

## Budget 1 FA/min

| head | rules only: alarms, size | suff ctx | comp | R+T+list: alarms (list / R+T) | suff ctx (list / R+T) | GBM: alarms | anchor size (fail) | anchor suff ctx | anchor comp | occl@5 suff ctx | random suff ctx R / G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AV-Stop | -, - | - | - | 102 (99 / 3) | 1.00 / 0.45 | 80 | >30 (0.57) | 0.76 | 1.00 | 0.13 | - / 0.00 |
| AV-Mov | -, - | - | - | 69 (0 / 69) | - / 0.62 | 87 | >30 (0.98) | 0.55 | 1.00 | 0.01 | - / 0.00 |
| Car:Stop | -, - | - | - | 132 (109 / 23) | 1.00 / 0.46 | 112 | >30 (0.99) | 0.24 | 1.00 | 0.05 | - / 0.00 |
| Car:MovAway | -, - | - | - | 200 (198 / 2) | 1.00 / 0.50 | 200 | >30 (0.80) | 0.53 | 1.00 | 0.08 | - / 0.00 |
| Car:MovTow | -, - | - | - | 200 (200 / 0) | 1.00 / - | 197 | 4 (0.07) | 0.96 | 0.97 | 0.40 | - / 0.00 |
| Car:TurRht | -, - | - | - | 141 (141 / 0) | 1.00 / - | 200 | 3 (0.05) | 0.90 | 0.95 | 0.40 | - / 0.00 |
| Car:TurLft | -, - | - | - | 101 (101 / 0) | 1.00 / - | 187 | 4 (0.20) | 0.90 | 0.90 | 0.14 | - / 0.00 |
| Car:Brake | -, - | - | - | 200 (193 / 7) | 1.00 / 0.59 | 200 | >30 (0.81) | 0.48 | 1.00 | 0.09 | - / 0.00 |

Mean over heads, suff ctx: rules only - (size -), R+T+list 0.94, GBM anchor 0.66, GBM occl@5 0.16.

## Budget 0.25 FA/min

| head | rules only: alarms, size | suff ctx | comp | R+T+list: alarms (list / R+T) | suff ctx (list / R+T) | GBM: alarms | anchor size (fail) | anchor suff ctx | anchor comp | occl@5 suff ctx | random suff ctx R / G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AV-Stop | -, - | - | - | 50 (0 / 50) | - / 0.89 | 63 | >30 (0.95) | 0.47 | 1.00 | 0.01 | - / 0.00 |
| AV-Mov | -, - | - | - | 7 (0 / 7) | - / 0.04 | 53 | >30 (1.00) | 0.25 | 1.00 | 0.04 | - / 0.00 |
| Car:Stop | -, - | - | - | 51 (0 / 51) | - / 0.14 | 30 | >30 (1.00) | 0.07 | 1.00 | 0.02 | - / 0.00 |
| Car:MovAway | -, - | - | - | 70 (0 / 70) | - / 0.04 | 171 | >30 (0.89) | 0.44 | 1.00 | 0.04 | - / 0.00 |
| Car:MovTow | -, - | - | - | 169 (169 / 0) | 1.00 / - | 174 | 5 (0.09) | 0.92 | 0.99 | 0.36 | - / 0.00 |
| Car:TurRht | -, - | - | - | 68 (68 / 0) | 1.00 / - | 200 | 2 (0.06) | 0.93 | 1.00 | 0.66 | - / 0.00 |
| Car:TurLft | -, - | - | - | 59 (59 / 0) | 1.00 / - | 88 | 3 (0.26) | 0.82 | 0.99 | 0.27 | - / 0.00 |
| Car:Brake | -, - | - | - | 74 (0 / 74) | - / 0.69 | 82 | >30 (1.00) | 0.19 | 1.00 | 0.00 | - / 0.00 |

Mean over heads, suff ctx: rules only - (size -), R+T+list 0.60, GBM anchor 0.51, GBM occl@5 0.18.

## Accuracy: the price of faithfulness (recall / FA per min on test, val thresholds; frame AP)

| head | rules only @.25 | R+T+list @.25 | GBM @.25 | rules only @1 | R+T+list @1 | GBM @1 | AP rules only | AP R+T+list | AP GBM |
|---|---|---|---|---|---|---|---|---|---|
| AV-Stop | - | 0.74 / 0.19 | 0.81 / 0.30 | - | 0.94 / 0.95 | 0.93 / 0.56 | - | 0.539 | 0.683 |
| AV-Mov | - | 0.07 / 0.00 | 0.40 / 0.51 | - | 0.57 / 0.76 | 0.67 / 0.95 | - | 0.487 | 0.700 |
| Car:Stop | - | 0.23 / 0.20 | 0.22 / 0.06 | - | 0.51 / 0.58 | 0.54 / 0.43 | - | 0.179 | 0.338 |
| Car:MovAway | - | 0.39 / 0.06 | 0.64 / 0.26 | - | 0.78 / 0.89 | 0.82 / 1.07 | - | 0.386 | 0.515 |
| Car:MovTow | - | 0.65 / 0.42 | 0.63 / 0.44 | - | 0.72 / 0.61 | 0.63 / 0.50 | - | 0.369 | 0.129 |
| Car:TurRht | - | 0.68 / 0.11 | 0.61 / 0.54 | - | 0.78 / 0.32 | 0.73 / 1.07 | - | 0.386 | 0.085 |
| Car:TurLft | - | 0.63 / 0.12 | 0.67 / 0.19 | - | 0.73 / 0.22 | 0.80 / 0.44 | - | 0.271 | 0.153 |
| Car:Brake | - | 0.27 / 0.12 | 0.19 / 0.16 | - | 0.64 / 0.88 | 0.64 / 0.87 | - | 0.195 | 0.249 |

## GBM threshold grid check (recall / FA per min on test; thresholds on val)

Old grid: 120 linear quantiles to .9995; new: + 80 log-spaced tail quantiles + the 50 largest scores. Ties: distinct values among the top 1 % of the GBM's val scores / frames (max tie).

| head | GBM @.25 old | GBM @.25 new | GBM @1 old | GBM @1 new | GBM top-1 % distinct / frames (max tie) |
|---|---|---|---|---|---|
| AV-Stop | 0.81 / 0.30 | 0.81 / 0.30 | 0.93 / 0.56 | 0.93 / 0.56 | 195 / 206 (9) |
| AV-Mov | 0.40 / 0.51 | 0.40 / 0.51 | 0.67 / 0.95 | 0.67 / 0.95 | 203 / 206 (2) |
| Car:Stop | 0.14 / 0.03 | 0.22 / 0.06 | 0.54 / 0.43 | 0.54 / 0.43 | 1305 / 1311 (2) |
| Car:MovAway | 0.65 / 0.29 | 0.64 / 0.26 | 0.82 / 1.07 | 0.82 / 1.07 | 1296 / 1311 (5) |
| Car:MovTow | 0.30 / 0.10 | 0.63 / 0.44 | 0.63 / 0.50 | 0.63 / 0.50 | 503 / 1311 (363) |
| Car:TurRht | 0.51 / 0.42 | 0.61 / 0.54 | 0.73 / 0.95 | 0.73 / 1.07 | 436 / 1311 (308) |
| Car:TurLft | 0.50 / 0.13 | 0.67 / 0.19 | 0.80 / 0.46 | 0.80 / 0.44 | 432 / 1311 (416) |
| Car:Brake | 0.06 / 0.04 | 0.19 / 0.16 | 0.67 / 0.93 | 0.64 / 0.87 | 1305 / 1311 (2) |

## Examples (budget 1)

- AV-Stop rules (list, true alarm): `ego:v<0.5 & ped.v:{bottom<0.7 & off<0.2 & off<0.4@[40-80)}`
- AV-Stop rules (list, true alarm): `veh.any:yaw_r>0.1 & veh.any:hw>=130@[10-20) & tl.any:bottom<0.6`
- AV-Stop GBM (true alarm): anchor of 18 literals `ego:v<0.5 & ego:v<2 & !ped.any:ever:st_RhtPav & veh.any:hw>=130@[10-20) & !veh.any:hw<12 & veh.any:dist_steady@[10-20) & !ped.any:hw<12 & !ped.any:closing>1.2 & ...`; occlusion top 5 `veh.any:hw>=130@[10-20), veh.any:hw<12 (absent), ego:v<0.5, ego:dec>0.5 (absent), ped.any:hw<12 (absent)`
- AV-Mov rules (R+T, true alarm): `veh.v:{h<0.16 & hd_opp@[20-40) & hw<43} & !veh.any:st_OutgoLane` OR `veh.v:{grows>0.05 & lat_in>1.9@[10-20) & st_LftParking@[20-40)} & !ped.any:st_XingFmRht` OR `veh.any:hw<12 & veh.any:seq:st_parking->st_rightParking & veh.v:{closing>2.6 & h<0.16 & hd_opp@[20-40)}`
- AV-Mov rules (R+T, true alarm): `veh.any:opening>0.43@[20-40) & veh.v:{grows>0.05 & hw<12@[0-20)}`
- AV-Mov GBM (true alarm): anchor of 30 literals `!ego:v<0.5 & veh.v:{hw<6.4 & st_OutgoLane} & veh.v:{hw<12 & shrinks>0.05@[20-40)} & veh.any:seq:st_MovAway->st_IncomLane & veh.any:st_MovAway@[20-40) & veh.any:acc>0.5@[20-40) & veh.any:lat_out>0.065@[5-10) & !ped.any:bottom<0.6@[10-20) & ...`; occlusion top 5 `ego:v<0.5 (absent), ped.any:hw>=89@[10-20) (absent), veh.any:hw<6.4@[40-80) (absent), veh.any:hd_right@[0-5) (absent), ped.any:seq:st_Jun->st_BusStop (absent)`
- Car:Stop rules (R+T, false alarm): `veh.any:seq:st_TurRht->st_IncatRht & self:v_obj<1.5@[20-40) & self:st_Brake@[40-80)` OR `self:h>0.08 & self:st_Brake & self:v_obj<1.2e-11@[0-5)` OR `self:z<31 & self:st_Brake & self:v_obj<1.2e-11@[0-5)`
- Car:Stop rules (R+T, false alarm): `self:grows>0.05@[40-80) & self:v_obj<1.5@[0-20) & self:z<31@[0-5)`
- Car:Stop GBM (false alarm): anchor of 30 literals `self:v_obj<1.5@[40-80) & self:seq:st_MovTow->st_Jun & self:h>0.08 & self:v_obj<0.046@[0-20) & !self:v_obj<6.3@[40-80) & !self:v_obj<0.046@[40-80) & !self:st_LftParking & self:v_obj<1.5 & ...`; occlusion top 5 `self:v_obj<0.046@[0-20), self:v_obj<1.5@[40-80), self:v_obj<6.3@[40-80) (absent), self:st_Brake@[40-80) (absent), ego:v<10`
- Car:MovAway rules (list, false alarm): `veh.any:ttc<5.3@[0-5) & veh.any:closing>7.1@[40-80) & self:opening>0.16@[20-40)` OR `veh.any:off>0.2@[5-10) & veh.any:closing>7.1@[40-80) & self:opening>0.16@[20-40)` OR `veh.any:off>0.025@[10-20) & veh.any:closing>7.1@[40-80) & self:opening>0.16@[20-40)`
- Car:MovAway rules (list, true alarm): `veh.any:st_MovTow@[0-20) & self:acc>0.5@[10-20) & self:seq:st_Stop->st_Brake` OR `self:yaw_l>0.05@[0-5) & self:acc>0.5@[10-20) & self:seq:st_Jun->st_Brake` OR `veh.any:lat_in>0.91@[0-20) & self:acc>0.5@[10-20) & self:seq:st_Brake->st_Stop` OR `veh.any:acc>2@[10-20) & self:seq:st_VehLane->st_OutgoLane`
- Car:MovAway GBM (false alarm): anchor of 30 literals `!self:h>0.01@[0-20) & self:seq:st_Jun->st_OutgoLane & !self:v_obj<0.046 & self:seq:st_OutgoLane->st_TurRht & self:v_obj>=0.046 & !self:st_rightParking & !self:st_LftParking & self:latm<9.9 & ...`; occlusion top 5 `self:v_obj>=0.046, self:v_obj<0.046 (absent), self:seq:st_TurRht->st_Brake (absent), veh.any:seq:st_LftParking->st_TurLft (absent), self:st_IncomLane (absent)`
- Car:MovTow rules (list, false alarm): `veh.any:st_LftParking@[40-80) & self:st_IncomLane & self:acc>1@[10-20)`
- Car:MovTow rules (list, false alarm): `self:h>0.08@[0-5) & self:v_obj>=1.5@[20-40) & self:seq:st_Stop->st_IncomLane`
- Car:MovTow GBM (false alarm): anchor of 4 literals `self:acc>2@[0-20) & veh.any:acc>2@[10-20) & self:z>=44 & self:z<79`; occlusion top 5 `self:acc>2@[5-10) (absent), tl.any:off>0.2@[5-20) (absent), veh.any:seq:st_parking->st_VehLane (absent), self:z<79, veh.any:acc>2@[10-20)`
- Car:TurRht rules (list, false alarm): `self:yaw_r>0.2 & self:bottom<0.6@[40-80) & self:grows>0.05@[20-40)`
- Car:TurRht rules (list, true alarm): `ped.any:lat_in>0.1@[5-10) & self:yaw_r>0.2 & self:seq:st_MovAway->st_IncatRht`
- Car:TurRht GBM (false alarm): anchor of 2 literals `ped.any:acc>1@[5-10) & !veh.any:closing>1.2`; occlusion top 5 `self:hw>=89@[20-40) (absent), self:seq:st_XingFmLft->st_MovAway (absent), tl.any:tau_lat<4@[10-20) (absent), self:yaw_r>0.4@[10-20) (absent), self:seq:st_MovTow->st_XingFmLft (absent)`
- Car:TurLft rules (list, false alarm): `self:yaw_l>0.1 & self:off>0.1@[5-20) & self:seq:st_MovLft->st_Jun` OR `veh.any:acc>1@[40-80) & self:yaw_l>0.2` OR `self:yaw_l>0.1 & self:off>0.05@[5-20) & self:seq:st_MovLft->st_Jun`
- Car:TurLft rules (list, false alarm): `ped.any:bottom>0.6 & self:yaw_l>0.05@[20-40) & !ped.count>=4` OR `ped.any:bottom>0.6 & self:tau<6 & self:yaw_l>0.05@[20-40)` OR `self:tau<6@[0-20) & self:yaw_l>0.05@[20-40)`
- Car:TurLft GBM (false alarm): anchor of 6 literals `self:opening>6.2@[0-20) & self:ever:st_XingFmLft & self:st_Jun & !ped.any:seq:st_LftPav->st_Jun & !ped.any:seq:st_MovTow->st_MovAway & !self:st_XingFmRht@[0-20)`; occlusion top 5 `self:yaw_l>0.4@[10-20) (absent), self:seq:st_parking->st_MovLft (absent), self:seq:st_XingFmRht->st_Stop (absent), self:seq:st_Stop->st_XingFmRht (absent), self:st_XingFmRht@[0-20) (absent)`
- Car:Brake rules (R+T, false alarm): `ped.any:seq:st_Jun->st_VehLane & self:dec>1 & self:seq:st_Jun->st_MovAway`
- Car:Brake rules (list, false alarm): `veh.any:st_OutgoLane@[5-20) & cyc.any:v_obj<1.5@[0-20) & self:st_MovAway@[40-80)` OR `cyc.any:v_obj<0.00068 & self:st_MovAway@[40-80)`
- Car:Brake GBM (false alarm): anchor of 18 literals `self:dec>0.5 & self:ever:st_MovAway & ped.any:hd_opp & self:hd_same & ped.any:ever:st_LftPav & !self:h<0.32@[0-20) & !self:acc>0.5 & !veh.any:hw<3.8@[5-10) & ...`; occlusion top 5 `self:hd_same, self:h<0.32@[0-20) (absent), ped.any:ever:st_LftPav, ped.any:hd_opp, self:dec>0.5`
