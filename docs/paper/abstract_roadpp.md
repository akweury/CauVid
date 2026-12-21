# ROAD++ predicate invention for readability (fold 0, R + T + list, perception only, QUICK runs)

rules = R + list; lits = literals of all rules (before -> after); preds = invented predicates (ORs of >= 2 atoms) in the final model; recall = budget-matched test recall; area over FA/min (0, 1]; AP = list frame AP.
size = atoms of the model, each predicate defined once (concepts: variants of one stem count once); expl = atoms (concepts) of the smallest rule explaining a selection onset; reuse = predicates used by >= 2 rules / all; coh = coherent predicates (one subject, <= 3 stems).

| head | variant | R | list | lits | preds | size | expl | reuse | coh | @0.25 | @1 | area | AP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Car:Stop | base | 18 | 424 | - | 0 | - | - | - | - | 0.316 | 0.531 | 0.414 | 0.179 |
| Car:Stop | v1, list cover | 11 | 52 | 1288 -> 180 | 55 | - | - | - | - | 0.367 | 0.556 | 0.422 | 0.173 |
| Car:Stop | v1, list all | 11 | 145 | 1288 -> 446 | 113 | - | - | - | - | 0.300 | 0.527 | 0.380 | 0.178 |
| Car:Stop | v2 coherent, list cover | 14 | 60 | 1288 -> 214 | 46 | 1288 -> 408 (289) | 2.3 -> 4.2 (2.8) | 7/46 | 46/46 | 0.396 | 0.519 | 0.439 | 0.174 |
| Car:Stop | v2 coherent, list all | 14 | 249 | 1288 -> 762 | 138 | 1288 -> 1366 (987) | 2.3 -> 3.4 (2.3) | 27/138 | 138/138 | 0.310 | 0.556 | 0.402 | 0.191 |
| Car:Brake | base | 20 | 644 | - | 0 | - | - | - | - | 0.486 | 0.648 | 0.525 | 0.195 |
| Car:Brake | v1, list cover | 6 | 81 | 1897 -> 246 | 64 | - | - | - | - | 0.488 | 0.655 | 0.519 | 0.218 |
| Car:Brake | v1, list all | 6 | 196 | 1897 -> 565 | 128 | - | - | - | - | 0.455 | 0.640 | 0.513 | 0.219 |
| Car:Brake | v2 coherent, list cover | 15 | 97 | 1897 -> 316 | 54 | 1897 -> 590 (402) | 2.2 -> 4.3 (2.2) | 6/54 | 54/54 | 0.465 | 0.689 | 0.539 | 0.210 |
| Car:Brake | v2 coherent, list all | 15 | 412 | 1897 -> 1221 | 184 | 1897 -> 2042 (1506) | 2.2 -> 3.5 (2.1) | 37/184 | 184/184 | 0.465 | 0.661 | 0.522 | 0.216 |
| Car:MovAway | base | 19 | 1918 | - | 0 | - | - | - | - | 0.547 | 0.785 | 0.622 | 0.386 |
| Car:MovAway | v1, list cover | 20 | 74 | 5597 -> 275 | 51 | - | - | - | - | 0.572 | 0.761 | 0.649 | 0.344 |
| Car:MovAway | v1, list all | 20 | 479 | 5597 -> 1450 | 235 | - | - | - | - | 0.560 | 0.737 | 0.610 | 0.361 |
| Car:MovAway | v2 coherent, list cover | 20 | 84 | 5597 -> 306 | 53 | 4473 -> 629 (385) | 2.3 -> 4.5 (2.8) | 14/53 | 53/53 | 0.569 | 0.739 | 0.633 | 0.350 |
| Car:MovAway | v2 coherent, list all | 20 | 791 | 5597 -> 2364 | 308 | 4473 -> 4303 (2861) | 2.3 -> 3.4 (2.2) | 73/308 | 308/308 | 0.554 | 0.728 | 0.598 | 0.373 |
| Car:MovTow | base | 3 | 70 | - | 0 | - | - | - | - | 0.622 | 0.717 | 0.648 | 0.369 |
| Car:MovTow | v1, list cover | 2 | 16 | 202 -> 52 | 20 | - | - | - | - | 0.614 | 0.696 | 0.649 | 0.320 |
| Car:MovTow | v1, list all | 2 | 31 | 202 -> 91 | 25 | - | - | - | - | 0.597 | 0.696 | 0.644 | 0.347 |
| Car:MovTow | v2 coherent, list cover | 2 | 18 | 202 -> 58 | 17 | 202 -> 129 (85) | 2.3 -> 6.6 (2.9) | 4/17 | 17/17 | 0.593 | 0.674 | 0.619 | 0.310 |
| Car:MovTow | v2 coherent, list all | 2 | 39 | 202 -> 114 | 27 | 202 -> 234 (156) | 2.3 -> 4.6 (2.3) | 5/27 | 27/27 | 0.601 | 0.696 | 0.645 | 0.350 |
| Car:TurRht | base | 7 | 200 | - | 0 | - | - | - | - | 0.748 | 0.780 | 0.747 | 0.386 |
| Car:TurRht | v1, list cover | 4 | 17 | 480 -> 52 | 7 | - | - | - | - | 0.732 | 0.732 | 0.702 | 0.235 |
| Car:TurRht | v1, list all | 4 | 88 | 480 -> 209 | 41 | - | - | - | - | 0.757 | 0.805 | 0.752 | 0.298 |
| Car:TurRht | v2 coherent, list cover | 3 | 14 | 480 -> 41 | 6 | 480 -> 60 (50) | 1.8 -> 3.1 (2.4) | 1/6 | 6/6 | 0.610 | 0.610 | 0.602 | 0.196 |
| Car:TurRht | v2 coherent, list all | 3 | 121 | 480 -> 271 | 52 | 480 -> 471 (346) | 1.8 -> 1.7 (1.4) | 5/52 | 52/52 | 0.756 | 0.829 | 0.774 | 0.283 |
| Car:TurLft | base | 5 | 207 | - | 0 | - | - | - | - | 0.733 | 0.733 | 0.705 | 0.271 |
| Car:TurLft | v2 coherent, list cover | 5 | 22 | 516 -> 69 | 14 | 516 -> 137 (90) | 2.0 -> 3.6 (2.5) | 1/14 | 14/14 | 0.733 | 0.733 | 0.701 | 0.193 |
| Car:TurLft | v2 coherent, list all | 5 | 119 | 516 -> 297 | 64 | 516 -> 547 (388) | 2.0 -> 2.7 (1.2) | 4/64 | 64/64 | 0.732 | 0.767 | 0.726 | 0.276 |
| AV-Stop | base | 9 | 885 | - | 0 | - | - | - | - | 0.758 | 0.944 | 0.786 | 0.539 |
| AV-Stop | v1, list cover | 10 | 8 | 1881 -> 32 | 12 | - | - | - | - | 0.712 | 0.944 | 0.771 | 0.488 |
| AV-Stop | v1, list all | 10 | 270 | 1881 -> 365 | 56 | - | - | - | - | 0.736 | 0.914 | 0.755 | 0.491 |
| AV-Stop | v2 coherent, list cover | 9 | 12 | 1881 -> 41 | 7 | 1881 -> 58 (55) | 1.2 -> 1.3 (1.3) | 0/7 | 7/7 | 0.704 | 0.907 | 0.779 | 0.487 |
| AV-Stop | v2 coherent, list all | 9 | 451 | 1881 -> 769 | 83 | 1881 -> 1048 (912) | 1.2 -> 1.1 (1.1) | 11/83 | 83/83 | 0.745 | 0.943 | 0.777 | 0.487 |
| AV-Mov | base | 20 | 717 | - | 0 | - | - | - | - | 0.255 | 0.691 | 0.426 | 0.487 |
| AV-Mov | v1, list cover | 13 | 29 | 1480 -> 93 | 33 | - | - | - | - | 0.233 | 0.714 | 0.434 | 0.518 |
| AV-Mov | v1, list all | 13 | 135 | 1480 -> 316 | 90 | - | - | - | - | 0.315 | 0.640 | 0.466 | 0.521 |
| AV-Mov | v2 coherent, list cover | 20 | 28 | 1480 -> 91 | 23 | 1480 -> 186 (127) | 1.1 -> 2.5 (1.2) | 4/23 | 23/23 | 0.175 | 0.628 | 0.353 | 0.498 |
| AV-Mov | v2 coherent, list all | 20 | 415 | 1480 -> 737 | 111 | 1480 -> 1168 (924) | 1.1 -> 2.1 (1.2) | 18/111 | 110/111 | 0.172 | 0.611 | 0.347 | 0.504 |

Paired means (the heads every variant with runs has):

| variant | heads | rules | @0.25 | @1 | area | AP |
|---|---|---|---|---|---|---|
| base | 7 | 708 | 0.533 | 0.728 | 0.595 | 0.363 |
| v1, list cover | 7 | 49 | 0.531 | 0.722 | 0.593 | 0.328 |
| v1, list all | 7 | 201 | 0.531 | 0.708 | 0.589 | 0.345 |
| v2 coherent, list cover | 7 | 57 | 0.502 | 0.681 | 0.566 | 0.318 |
| v2 coherent, list all | 7 | 366 | 0.515 | 0.718 | 0.581 | 0.343 |

## Abstract models (v2, list cover)

### Car:Stop

R':

- P8 & self:v_obj<0.046@[0-20) & self:st_Brake@[40-80)  (P 0.75)
- P9 & self:grows>0.05@[40-80) & self:v_obj<1.5@[0-20)  (P 0.79)
- P10 & P2 & self:v_obj<1.2e-11@[0-5)  (P 0.78)
- M1 & self:tau<8@[20-40)  (P 0.83)
- tl.any:off>0.2 & self:v_obj<0.046@[0-20) & self:st_Brake@[40-80)  (P 1.00)
- ped.any:z<22@[10-20) & self:v_obj<1.5@[20-40) & self:st_Brake@[40-80)  (P 0.88)
- self:bottom>0.6@[5-10) & self:ttc<41@[40-80) & self:v_obj<1.5@[5-20)  (P 0.78)
- P11 & P2 & self:tau<6@[20-40)  (P 0.85)
- ped.any:st_Mov*@[5-10) & self:grows>0.05@[40-80) & self:v_obj<0.046@[5-20)  (P 0.83)
- ped.any:lateral_steady@[40-80) & self:ttc<41@[40-80) & self:v_obj<0.046@[10-20)  (P 0.75)
- M1 & P12  (P 0.91)
- P5 & P2 & self:v_obj<1.2e-11@[0-5)  (P 0.75)
- M1 & self:h>0.08@[0-5)  (P 1.00)
- M1 & self:z<31@[20-40)  (P 0.80)

motifs:

- M1 (5) = self:dec>0.5@[40-80) & P1
- M2 (4) = self:v_obj<1.5@[20-40) & self:v_obj<0.046@[0-20)
- M3 (4) = P3 & self:v_obj<1.5@[20-40)

predicates:

- P1 (7 uses) = self:v_obj<1.5@[0-8 s)
- P2 (6 uses) = self:st_Brake@{now, [2-8 s)}
- P3 (5 uses) = self:bottom>0.7@[0-2 s)
- P4 (5 uses) = self:v_obj<0.046@[0-4 s)
- P5 (3 uses) = self:h>{0.04..0.32}@{[0-2 s), [4-8 s)}
- P6 (2 uses) = self:dist_steady@[0-2 s)
- P7 (2 uses) = ped.any:yaw_r>{0.05..0.4}@[0-2 s)
- P8 (1 uses) = ped.any:grows>0.2 | ped.any:st_XingFmRht@[0-2 s) | ped.any:hd_opp@[0.5-1 s)
- P9 (1 uses) = self:latm<0.38@{now, [4-8 s)} | self:bottom>0.7@[0-0.5 s) | self:z<31@[0-0.5 s)
- P10 (1 uses) = self:z<31@[0-4 s)
- P11 (1 uses) = self:latm<0.38@{now, [4-8 s)}
- P12 (1 uses) = tl.any:tau<8@[0-2 s)
- P13 (1 uses) = tl.any:off>{0.05..0.2}@[0-2 s)
- P14 (1 uses) = self:v_obj<{0.00068,0.046}@[0-2 s)
- P15 (1 uses) = self:v_obj<{0.00068,0.046}@[0-2 s)
- P16 (1 uses) = ped.any:st_XingFmRht@[0-2 s)
- P17 (1 uses) = ped.any:from_centre>0.08@[0-0.5 s) | ped.any:z<22@[0.5-2 s) | ped.any:st_BusStop@[0-0.5 s)
- P18 (1 uses) = self:h>0.16@[0-2 s) | self:bottom>{0.6,0.7}@{[0-2 s), [4-8 s)} | self:shrinks>0.05@[0-2 s)
- P19 (1 uses) = veh.any:h>0.16@[0-2 s) | veh.any:z<22@[1-2 s)
- P20 (1 uses) = veh.any:yaw_r>{0.05..0.2}@[0-2 s) | veh.any:seq:st_TurRht->st_IncatRht

### Car:Brake

R':

- M4 & ped.any:z>=57@[40-80)  (P 0.87)
- veh.any:out_lane@[0-5) & P3 & self:dec>1@[5-20)  (P 0.79)
- self:closing>1.2@[0-5) & self:dec>0.5@[0-20) & self:seq:st_IncatRht->st_MovAway  (P 0.75)
- M1 & self:shrinks>0.05@[40-80)  (P 0.78)
- M5 & P7  (P 0.79)
- ped.any:hw>=6.4@[0-20) & P1 & self:opening>3.3@[20-40)  (P 0.77)
- M2 & self:size_steady@[5-20)  (P 0.75)
- veh.any:st_LftParking@[40-80) & P1 & P3  (P 0.83)
- P5 & P4 & self:dec>0.5@[5-10)  (P 0.91)
- veh.any:yaw_l>0.1@[0-5) & self:dec>1@[0-20) & self:st_MovAway@[40-80)  (P 0.85)
- P8 & self:dec>0.5@[10-20) & self:opening>6.2@[0-20)  (P 0.75)
- P9 & self:dec>1@[5-10) & self:seq:st_VehLane->st_MovAway  (P 0.88)
- ped.any:h>0.08@[20-40) & P1 & self:st_MovAway@[40-80)  (P 0.79)
- veh.any:shrinks>0.2@[0-5) & cyc.any:closing>4.9@[0-20) & self:st_OutgoLane@[40-80)  (P 0.78)
- M2 & veh.any:dec>2  (P 0.88)

motifs:

- M1 (5) = ped.any:seq:st_MovTow->st_Xing & P1
- M2 (4) = self:dec>0.5@[5-10) & self:hd_same@[40-80)
- M3 (4) = self:dec>0.5@[0-20) & self:size_steady@[40-80)
- M4 (3) = self:dec>1@[0-5) & self:st_MovAway@[40-80)
- M5 (3) = self:dec>0.5@[5-20) & self:size_steady@[40-80)
- M6 (3) = self:st_MovAway@[40-80) & self:v_obj<6.3@[20-40)

predicates:

- P1 (18 uses) = self:dec>1@[0-2 s)
- P2 (11 uses) = self:dec>{0.5..2}@[0-4 s)
- P3 (5 uses) = self:hw<{3.8,6.4}@[4-8 s)
- P4 (3 uses) = self:st_MovAway@{now, [2-8 s)}
- P5 (2 uses) = tl.any:h>0.08@[0-2 s)
- P6 (2 uses) = self:shrinks>0.05@{now, [2-8 s)}
- P7 (1 uses) = self:closing>0.35@[0-1 s)
- P8 (1 uses) = self:v_obj<{6.3,15}@{now, [2-4 s)}
- P9 (1 uses) = cyc.any:v_obj<{0.00068..15}@[0-2 s) | cyc.any:latm<{13,20}
- P10 (1 uses) = self:opening>{0.43,0.93}@[4-8 s)
- P11 (1 uses) = ped.any:bottom>0.6@[4-8 s) | ped.any:st_Pav@{[0-0.5 s), [1-2 s)}
- P12 (1 uses) = self:dec>1@[0-2 s)
- P13 (1 uses) = self:opening>{0.16..6.2}@[0-8 s) | self:seq:st_VehLane->st_OutgoLane
- P14 (1 uses) = self:to_centre>0.02@[2-4 s) | self:tau_lat<4@[2-4 s)
- P15 (1 uses) = ped.any:lat_in>{0.065..1.9}@[0-4 s) | ped.any:closing>7.1@[2-4 s) | ped.any:seq:st_Wait2X->st_VehLane
- P16 (1 uses) = self:hd_same@[4-8 s) | self:opening>0.16@[4-8 s)
- P17 (1 uses) = self:st_VehLane@{now, [2-8 s)}
- P18 (1 uses) = self:h>{0.04,0.08}@[4-8 s)
- P19 (1 uses) = veh.any:dec>{0.5..3}@[0-4 s)
- P20 (1 uses) = self:off<0.025@{now, [2-8 s)}

### Car:MovAway

R':

- M2 & self:shrinks>0.05@[5-20)  (P 0.90)
- veh.any:st_IncomLane@[5-20) & self:acc>2@[5-20) & self:seq:st_Jun->st_Brake  (P 0.92)
- M4 & P15  (P 0.93)
- veh.any:hw>=43@[40-80) & P9 & self:acc>0.5@[10-20)  (P 0.93)
- self:latm<6.5 & self:z>=31@[5-20) & self:acc>0.5@[40-80)  (P 0.91)
- P16 & self:acc>0.5@[20-40) & self:seq:st_OutgoLane->st_Stop  (P 0.92)
- veh.any:st_VehLane@[0-5) & self:hd_same@[40-80) & self:opening>0.16@[5-20)  (P 1.00)
- M5 & veh.any:seq:st_HazLit->st_Brake  (P 1.00)
- self:tau_lat<4@[0-5) & self:opening>0.16@[10-20) & self:seq:st_Brake->st_Stop  (P 0.94)
- M2 & ped.any:lat_out>0.91@[5-20)  (P 0.93)
- P17 & self:latm<0.38@[40-80) & self:acc>1@[0-20)  (P 1.00)
- M4 & veh.any:lat_out>1.9@[20-40)  (P 1.00)
- veh.any:v_obj<5.8e-13@[40-80) & self:acc>0.5@[10-20) & self:seq:st_Brake->st_Stop  (P 0.94)
- M1 & self:lat_in>0.1@[0-5)  (P 0.92)
- veh.any:off>0.4@[20-40) & self:opening>0.93@[10-20) & self:st_OutgoLane@[20-40)  (P 1.00)
- M5 & veh.any:st_IncatRht@[0-5)  (P 1.00)
- P9 & self:opening>0.16@[10-20) & self:st_Jun@[40-80)  (P 0.94)
- veh.any:v_obj<0.046@[5-20) & P10 & self:st_OutgoLane@[40-80)  (P 0.96)
- self:acc>2@[5-20) & self:seq:st_Jun->st_Brake & !veh.any:st_VehLane  (P 1.00)
- P5 & P6 & P18  (P 1.00)

motifs:

- M1 (5) = self:seq:st_Stop->st_OutgoLane & self:opening>0.16@[20-40)
- M2 (4) = self:seq:st_OutgoLane->st_Stop & self:acc>1@[5-20)
- M3 (4) = P4 & self:shrinks>0.05@[20-40)
- M4 (3) = self:seq:st_Brake->st_Stop & self:opening>0.16@[20-40)
- M5 (3) = self:st_OutgoLane@[20-40) & self:v_obj>=1.5@[10-20)
- M6 (3) = self:acc>1@[10-20) & self:seq:st_Stop->st_Brake

predicates:

- P1 (10 uses) = self:acc>{0.5..3}@[0-8 s)
- P2 (7 uses) = self:acc>1@[0-4 s)
- P3 (5 uses) = self:v_obj>=1.5@[0-2 s)
- P4 (5 uses) = self:z>=31@[0-2 s)
- P5 (3 uses) = self:shrinks>{0.05,0.2}@[0-4 s)
- P6 (3 uses) = self:latm<0.38@{now, [2-8 s)}
- P7 (3 uses) = self:h>0.16@{now, [2-4 s)}
- P8 (3 uses) = self:opening>0.93@[0-4 s)
- P9 (2 uses) = self:z<13@{now, [2-4 s)}
- P10 (2 uses) = self:acc>2@[0-4 s)
- P11 (2 uses) = self:bottom>0.8@{now, [2-4 s)}
- P12 (2 uses) = self:lateral_steady@[0-4 s)
- P13 (2 uses) = veh.any:st_IncatRht@[0-2 s)
- P14 (2 uses) = ped.any:hw>={43,89}@[4-8 s)
- P15 (1 uses) = veh.any:ttc<{2,3.4}@[0.5-2 s)
- P16 (1 uses) = tl.any:off>{0.05..0.2}@[4-8 s) | tl.any:size_steady@[2-4 s)
- P17 (1 uses) = veh.any:hw<43@[0-1 s)
- P18 (1 uses) = self:h<0.32@[0-1 s) | self:bottom<0.9@[0-0.5 s)
- P19 (1 uses) = veh.any:acc>{0.5..3}@[0-8 s)
- P20 (1 uses) = self:st_OutgoLane@{now, [1-8 s)}

### Car:MovTow

R':

- veh.any:opening>0.16@[5-10) & P5 & self:acc>1@[20-40)  (P 0.75)
- P1 & self:z<69@[40-80) & self:acc>2@[10-20)  (P 0.88)

motifs:

- M1 (3) = self:grows>0.05@[10-20) & P2

predicates:

- P1 (5 uses) = self:st_IncomLane@{now, [2-8 s)}
- P2 (5 uses) = self:acc>2@[0-2 s)
- P3 (4 uses) = self:acc>{0.5..2}@[0-4 s)
- P4 (3 uses) = self:acc>1@[0-4 s)
- P5 (1 uses) = self:hd_opp@{now, [2-8 s)}
- P6 (1 uses) = veh.any:bottom>0.8@[4-8 s) | veh.any:st_LftParking@[4-8 s)
- P7 (1 uses) = self:bottom>0.6@[0-0.5 s) | self:hw>=12@[4-8 s) | self:acc>1@[1-2 s)
- P8 (1 uses) = self:hw>={6.4,12}@[4-8 s)
- P9 (1 uses) = self:v_obj>={0.00068..6.3}@[0.5-4 s)
- P10 (1 uses) = veh.any:latm<{0.38,2.5}@{now, [4-8 s)} | veh.any:opening>1.6@[2-4 s) | veh.any:seq:st_VehLane->st_MovAway
- P11 (1 uses) = veh.any:yaw_r>0.1 | veh.any:lat_in>0.18@[0.5-2 s) | veh.any:opening>1.6@[0-0.5 s)
- P12 (1 uses) = veh.any:latm<{0.38,2.5}@{now, [4-8 s)}
- P13 (1 uses) = ped.any:hw>=12@[4-8 s) | ped.any:opening>0.93@[0-1 s)
- P14 (1 uses) = self:off>0.1@[0-0.5 s) | self:v_obj>=6.3@[0.5-1 s)
- P15 (1 uses) = self:h>0.08@[0-2 s)
- P16 (1 uses) = self:ttc<{5.3,41}@[0-4 s)
- P17 (1 uses) = self:grows>0.05@[0.5-4 s) | self:seq:st_Jun->st_IncomLane

### Car:TurRht

R':

- veh.any:dist_steady@[10-20) & self:yaw_r>0.2@[10-20)  (P 0.76)
- self:hw<43@[40-80) & self:yaw_r>0.4@[5-20)  (P 0.80)
- P1 & self:seq:st_MovLft->st_IncatRht  (P 0.80)

motifs:

- M1 (3) = self:grows>0.05@[20-40) & P1

predicates:

- P1 (6 uses) = self:yaw_r>0.2@[0-4 s)
- P2 (1 uses) = self:off>0.2@[0-0.5 s) | self:st_Jun@[4-8 s)
- P3 (1 uses) = self:yaw_r>{0.05,0.1}@[2-4 s)
- P4 (1 uses) = ped.any:hw>=130@[0-0.5 s) | ped.any:lat_out>0.1@[4-8 s) | ped.any:st_Jun@[0.5-1 s)
- P5 (1 uses) = veh.any:z<{44,69}@[2-4 s)
- P6 (1 uses) = self:yaw_r>0.05@[0.5-4 s)

### Car:TurLft

R':

- veh.any:v_obj>=1.2e-11@[40-80) & self:yaw_l>0.2@[20-40) & self:seq:st_Jun->st_OutgoLane  (P 0.93)
- self:lat_in>0.38@[40-80) & self:yaw_l>0.05@[20-40)  (P 1.00)
- M1 & self:from_centre>0.08  (P 1.00)
- self:lat_in>0.065@[40-80) & self:yaw_l>0.05@[20-40) & self:v_obj>=1.2e-11@[40-80)  (P 1.00)
- ego:speed<0.05 & self:yaw_l>0.2@[20-40) & self:seq:st_Jun->st_OutgoLane  (P 0.93)

motifs:

- M1 (3) = P1 & self:seq:st_Brake->st_MovAway

predicates:

- P1 (6 uses) = self:yaw_l>0.1@[0-4 s)
- P2 (1 uses) = self:hd_left@[0-2 s)
- P3 (1 uses) = self:off<{0.025,0.4}@[0-2 s)
- P4 (1 uses) = self:yaw_l>0.4@{now, [0.5-2 s)}
- P5 (1 uses) = veh.any:latm>=20@[0-2 s)
- P6 (1 uses) = self:yaw_l>{0.05..0.2}@[1-4 s) | self:v_obj>=1.5@[4-8 s)
- P7 (1 uses) = self:ttc<5.3@[0-0.5 s) | self:latm<3.8@[0-0.5 s) | self:seq:st_Stop->st_MovTow
- P8 (1 uses) = self:yaw_l>0.2@[0-4 s)
- P9 (1 uses) = self:acc>{0.5..2}@{now, [0.5-2 s)}
- P10 (1 uses) = self:out_lane@[0-0.5 s) | self:seq:st_MovAway->st_Stop
- P11 (1 uses) = self:off<0.025@[0-2 s) | self:tau_lat<1@[0.5-2 s)
- P12 (1 uses) = self:yaw_l>0.2@[2-4 s) | self:hd_left@[0-0.5 s)
- P13 (1 uses) = self:yaw_l>{0.05..0.4}@[0-8 s)
- P14 (1 uses) = self:acc>1@{now, [0.5-2 s)} | self:lat_out>{0.065,0.1}@[0.5-2 s)

### AV-Stop

R':

- veh.v:{dist_steady@[20-40) & hw>=89@[20-40)}  (P 0.90)
- veh.v:{hw>=130@[20-40) & out_lane@[40-80) & v_obj<0.046}  (P 0.91)
- ped.v:{hw>=130@[20-40) & st_LftPav}  (P 0.94)
- veh.v:{hw>=130@[20-40) & latm>=9.9 & off<0.2}  (P 0.95)
- veh.any:latm<3.8@[40-80) & veh.v:{hd_opp & hw>=89@[20-40)}  (P 0.95)
- ped.any:hw>=89@[20-40) & tl.v:{h>0.04@[40-80) & lateral_steady@[40-80)}  (P 0.94)
- ped.v:{hw>=130@[20-40) & hw>=43@[20-40) & off<0.2@[40-80)}  (P 1.00)
- veh.any:dist_steady@[20-40) & ped.any:seq:st_Mov->st_VehLane & !veh.any:st_MovAway  (P 0.95)
- veh.any:hw<89@[40-80) & veh.v:{bottom<0.6@[40-80) & hw>=130@[20-40)}  (P 1.00)

motifs:


predicates:

- P1 (1 uses) = tl.v:{lateral_steady@[40-80) & size_steady} | tl.v:{lateral_steady@[40-80) & off>0.1@[40-80)}
- P2 (1 uses) = veh.any:bottom<0.55@[2-4 s) | veh.any:latm<3.8@[4-8 s) | veh.any:seq:st_Stop->st_MovLft
- P3 (1 uses) = veh.v:{hw>=89@[20-40) & st_rightParking@[40-80)} | veh.v:{hw>=130@[20-40) & latm<13 & left_of_me}
- P4 (1 uses) = veh.any:hw>=43@[4-8 s) | veh.any:v_obj<5.8e-13@[4-8 s)
- P5 (1 uses) = tl.any:lateral_steady@{now, [4-8 s)} | tl.any:size_steady@[4-8 s)
- P6 (1 uses) = veh.any:yaw_r>0.1@[0-2 s)
- P7 (1 uses) = veh.any:st_HazLit@[0-2 s) | veh.any:st_MovTow@[0-2 s)

### AV-Mov

R':

- veh.v:{h<0.16 & hd_opp@[20-40) & hw<12}  (P 0.96)
- veh.v:{hw<12 & shrinks>0.05@[20-40)}  (P 0.95)
- veh.v:{st_LftParking@[20-40) & st_Stop & to_centre>0.02@[10-20)}  (P 0.91)
- veh.v:{hw<12@[0-5) & lateral_steady & st_Jun}  (P 0.97)
- veh.v:{grows>0.05 & hw<12@[0-20)} & P5  (P 0.91)
- cyc.any:st_Stop  (P 0.91)
- veh.any:v_obj<5.8e-13@[10-20) & veh.v:{hw<12@[0-20) & v_obj>=0.046}  (P 0.93)
- P6 & veh.v:{hw<12@[0-20) & v_obj>=0.046}  (P 0.92)
- veh.v:{h<0.16 & hd_opp@[20-40) & hw<43} & !veh.any:st_OutgoLane  (P 0.93)
- veh.any:v_obj>=1.5@[10-20) & P7  (P 0.92)
- veh.any:shrinks>0.05@[10-20) & veh.v:{hw<12@[0-20) & v_obj>=0.046}  (P 0.91)
- veh.any:in_lane@[0-5) & P8  (P 0.94)
- P9 & ped.any:ever:st_VehLane & ego:dec>0.5  (P 0.91)
- P10 & P3 & ped.any:z>=69@[10-20)  (P 0.95)
- veh.any:off<0.025@[5-10) & veh.v:{grows>0.05 & hw<12@[0-20)}  (P 0.90)
- veh.v:{acc>1 & hw<12@[0-5) & st_Jun}  (P 0.92)
- P11 & veh.any:v_obj<1.2e-11@[10-20) & veh.v:{hw<6.4 & v_obj<1.2e-11}  (P 0.93)
- veh.any:in_lane@[10-20) & veh.v:{hw<6.4 & v_obj<1.2e-11}  (P 0.94)
- veh.any:seq:st_rightParking->st_LftParking & veh.v:{off<0.05@[5-20) & to_centre>0.02@[10-20) & z<44}  (P 0.91)
- P1 & veh.v:{h<0.16 & hd_opp@[20-40) & hw<43}  (P 0.92)

motifs:


predicates:

- P1 (4 uses) = ego:speed>{0.05,0.1}
- P2 (3 uses) = veh.any:hw<6.4@[0-2 s)
- P3 (2 uses) = ped.any:hw<12@[0-0.5 s)
- P4 (2 uses) = veh.any:hw<12@[0-4 s)
- P5 (1 uses) = veh.v:{h<0.16 & hd_opp@[20-40) & hw>=6.4} | veh.v:{bottom>0.55 & off<0.05@[5-20) & to_centre>0.02@[10-20)} | veh.v:{off<0.05@[5-20) & to_centre>0.02@[10-20) & ttc<24}
- P6 (1 uses) = tl.any:grows>0.05@[0-2 s)
- P7 (1 uses) = tl.any:from_centre>0.02@[0-2 s)
- P8 (1 uses) = veh.v:{hw<43 & off<0.05@[5-20) & to_centre>0.02@[10-20)} | veh.v:{off<0.05@[5-20) & st_Stop & to_centre>0.02@[10-20)}
- P9 (1 uses) = veh.any:z>=44@{now, [2-4 s)}
- P10 (1 uses) = veh.any:grows>{0.05,0.2}@{now, [0.5-2 s)} | !veh.any:st_HazLit
- P11 (1 uses) = veh.any:closing>7.1@[0-2 s)
- P12 (1 uses) = veh.any:st_IncomLane | veh.any:shrinks>0.2@[0.5-2 s)
- P13 (1 uses) = veh.any:shrinks>0.2@[0.5-2 s) | veh.any:opening>0.43@[2-4 s)
- P14 (1 uses) = veh.any:off<{0.025,0.05}@[0.5-2 s)
- P15 (1 uses) = veh.any:off<0.1@{[1-2 s), [4-8 s)}
- P16 (1 uses) = veh.v:{hw<12@[0-5) & to_centre>0.02} | veh.v:{hw<12@[0-5) & st_Jun & z<44}
- P17 (1 uses) = veh.any:h<0.16@[2-4 s) | veh.any:left_of_me@[2-4 s)
- P18 (1 uses) = veh.any:z<{31,79}@[0-2 s)
- P19 (1 uses) = ped.any:z>={31..69}@{[0-2 s), [4-8 s)}
- P20 (1 uses) = veh.any:z>={22..69}@{now, [0.5-4 s)} | veh.any:v_obj>=1.5@[1-2 s)

