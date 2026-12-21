# ROAD++ predicate invention for readability (fold 0, R + T + list, perception only, QUICK runs)

rules = R + list; lits = literals of all rules (before -> after); preds = invented predicates (ORs of >= 2 atoms) in the final model; recall = budget-matched test recall; area over FA/min (0, 1]; AP = list frame AP.

| head | variant | R | list | lits | preds | @0.25 | @1 | area | AP |
|---|---|---|---|---|---|---|---|---|---|
| Car:Stop | base | 18 | 424 | - | 0 | 0.316 | 0.531 | 0.414 | 0.179 |
| Car:Stop | abstract, list cover | 11 | 52 | 1288 -> 180 | 55 | 0.367 | 0.556 | 0.422 | 0.173 |
| Car:Stop | abstract, list all | 11 | 145 | 1288 -> 446 | 113 | 0.300 | 0.527 | 0.380 | 0.178 |
| Car:Brake | base | 20 | 644 | - | 0 | 0.486 | 0.648 | 0.525 | 0.195 |
| Car:Brake | abstract, list cover | 6 | 81 | 1897 -> 246 | 64 | 0.488 | 0.655 | 0.519 | 0.218 |
| Car:Brake | abstract, list all | 6 | 196 | 1897 -> 565 | 128 | 0.455 | 0.640 | 0.513 | 0.219 |
| Car:MovAway | base | 19 | 1918 | - | 0 | 0.547 | 0.785 | 0.622 | 0.386 |
| Car:MovAway | abstract, list cover | 20 | 74 | 5597 -> 275 | 51 | 0.572 | 0.761 | 0.649 | 0.344 |
| Car:MovAway | abstract, list all | 20 | 479 | 5597 -> 1450 | 235 | 0.560 | 0.737 | 0.610 | 0.361 |
| Car:MovTow | base | 3 | 70 | - | 0 | 0.622 | 0.717 | 0.648 | 0.369 |
| Car:MovTow | abstract, list cover | 2 | 16 | 202 -> 52 | 20 | 0.614 | 0.696 | 0.649 | 0.320 |
| Car:MovTow | abstract, list all | 2 | 31 | 202 -> 91 | 25 | 0.597 | 0.696 | 0.644 | 0.347 |
| Car:TurRht | base | 7 | 200 | - | 0 | 0.748 | 0.780 | 0.747 | 0.386 |
| Car:TurRht | abstract, list cover | 4 | 17 | 480 -> 52 | 7 | 0.732 | 0.732 | 0.702 | 0.235 |
| Car:TurRht | abstract, list all | 4 | 88 | 480 -> 209 | 41 | 0.757 | 0.805 | 0.752 | 0.298 |
| Car:TurLft | base | 5 | 207 | - | 0 | 0.733 | 0.733 | 0.705 | 0.271 |
| AV-Stop | base | 9 | 885 | - | 0 | 0.758 | 0.944 | 0.786 | 0.539 |
| AV-Stop | abstract, list cover | 10 | 8 | 1881 -> 32 | 12 | 0.712 | 0.944 | 0.771 | 0.488 |
| AV-Stop | abstract, list all | 10 | 270 | 1881 -> 365 | 56 | 0.736 | 0.914 | 0.755 | 0.491 |
| AV-Mov | base | 20 | 717 | - | 0 | 0.255 | 0.691 | 0.426 | 0.487 |
| AV-Mov | abstract, list cover | 13 | 29 | 1480 -> 93 | 33 | 0.233 | 0.714 | 0.434 | 0.518 |
| AV-Mov | abstract, list all | 13 | 135 | 1480 -> 316 | 90 | 0.315 | 0.640 | 0.466 | 0.521 |

| variant | heads | rules | @0.25 | @1 | area | AP |
|---|---|---|---|---|---|---|
| base | 8 | 646 | 0.558 | 0.729 | 0.609 | 0.352 |
| abstract, list cover | 7 | 49 | 0.531 | 0.722 | 0.593 | 0.328 |
| abstract, list all | 7 | 201 | 0.531 | 0.708 | 0.589 | 0.345 |

## Abstract models (list cover)

### Car:Stop

R':

- self:tau<6@[20-40) | self:ttc<8.2@[20-40) & self:latm<0.38@[40-80)
- ped.any:seq:st_Pav->st_Jun & self:v_obj<0.00068@[0-20) & self:st_Brake@[40-80)
- self:v_obj<0.00068@[5-20) & self:v_obj<1.5@[20-40) & self:seq:st_VehLane->st_MovAway
- ped.any:lateral_steady@[40-80) & self:ttc<41@[40-80) & self:v_obj<0.046@[10-20)
- self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)} & self:h>0.08@[0-5) & self:dec>0.5@[40-80)
- self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)} & self:dec>0.5@[40-80) & self:seq:st_IncatRht->st_Brake
- self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)} & self:tau<8@[20-40) & self:dec>0.5@[40-80)
- tl.any:tau<8@{now,[0-5),[0-20)} & self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)} & self:dec>0.5@[40-80)
- self:latm<0.38@{now,[40-80)} & self:st_Brake@{now,[20-40),[40-80)} & self:tau<6@[20-40)
- ped.any:yaw_r>0.05@[10-20) & self:v_obj<0.00068@[0-20) & self:st_Brake@[40-80)
- self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)} & self:z<31@[20-40) & self:dec>0.5@[40-80)

predicates (uses):

- (6) self:v_obj<1.5@{now,[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)}
- (5) self:v_obj<0.046@{now,[0-5),[0-20),[5-10),[5-20),[10-20),[20-40)}
- (3) self:st_Brake@{now,[20-40),[40-80)}
- (2) self:h>{0.04,0.08,0.16,0.32}@{now,[0-5),[0-20),[5-20),[10-20),[40-80)}
- (1) self:tau<6@[20-40) | self:ttc<8.2@[20-40)
- (1) tl.any:tau<8@{now,[0-5),[0-20)}
- (1) self:latm<0.38@{now,[40-80)}
- (1) self:v_obj<{0.00068,0.046,1.5,6.3}@{now,[0-5),[0-20),[5-10),[5-20),[10-20),[20-40),[40-80)}
- (1) veh.any:ttc<41@[20-40) | veh.any:seq:st_HazLit->st_Brake | veh.any:seq:st_TurRht->st_IncatRht | ped.any:yaw_l>0.2 | ped.any:yaw_r>{0.05,0.2,0.4}@{now,[0-5),[0-20),[5-10),[5-20),[10-20)} | ped.any:from_centre>{0.02,0.08}@{[0-5),[5-10)} | ped.any:ttc<5.3@[0-5)
- (1) veh.any:yaw_r>{0.05,0.1,0.2}@{now,[0-5),[0-20),[5-10),[5-20),[10-20)} | veh.any:seq:st_TurRht->st_IncatRht | ped.any:z<22@[10-20)
- (1) veh.any:h>0.16@{[0-5),[0-20),[5-10)} | ped.any:closing>{0.35,4.9,7.1}@{now,[0-5),[5-10),[10-20)} | ped.any:yaw_l>0.2 | ped.any:yaw_r>{0.05,0.2,0.4}@{now,[0-5),[0-20),[5-10),[5-20),[10-20)} | ped.any:tau<{2,6,8}@{[0-5),[5-20),[5-10),[20-40)} | ped.any:ttc<{3.4,5.3}@{[0-20),[0-5),[5-10),[20-40)} | ped.any:latm<{2.5,3.8,6.5,9.9,20}@{[0-5),[5-10),[20-40)} | ped.any:st_MovAway@{[5-10),[20-40)} | tl.any:off>{0.05,0.1,0.2}@{now,[0-5),[5-20)}
- (1) ped.any:from_centre>0.08@[0-5) | ped.any:z<22@{[5-10),[10-20)} | ped.any:st_BusStop@[0-5) | self:dec>0.5@[40-80)

### Car:Brake

R':

- veh.any:out_lane@[0-5) & self:hw<{3.8,6.4}@[40-80) & self:dec>1@[5-20)
- self:v_obj<{6.3,15}@{now,[20-40)} & self:dec>0.5@[10-20) & self:opening>6.2@[0-20)
- tl.any:h>0.08@[5-20) & self:dec>0.5@[5-20) & self:seq:st_VehLane->st_MovAway
- veh.any:latm<9.9@[5-10) & self:hw<{3.8,6.4}@[40-80) & self:dec>1@[5-20)
- self:hw<{3.8,6.4}@[40-80) & self:dec>1@[5-10) & !ped.any:st_Wait2X
- veh.any:opening>1.6@{[0-20),[0-5),[5-10)} & self:hw<{3.8,6.4}@[40-80) & self:dec>1@[5-20)

predicates (uses):

- (14) self:dec>1@{now,[0-20),[0-5),[5-20),[5-10),[10-20)}
- (11) self:dec>{0.5,1,2}@{now,[0-20),[0-5),[5-20),[5-10),[10-20),[20-40)}
- (5) self:hw<{3.8,6.4}@[40-80)
- (4) self:st_MovAway@{now,[20-40),[40-80)}
- (2) self:shrinks>0.05@{now,[20-40),[40-80)}
- (1) self:v_obj<{6.3,15}@{now,[20-40)}
- (1) veh.any:opening>1.6@{[0-20),[0-5),[5-10)}
- (1) veh.any:st_IncatRht@{[5-20),[5-10),[10-20)} | self:dec>1@[5-20)
- (1) veh.any:right_of_me@[0-5) | self:dec>1@[5-20)
- (1) self:opening>{0.16,0.43,0.93,1.6,3.3,6.2}@{[0-20),[20-40),[40-80)} | self:seq:st_VehLane->st_OutgoLane
- (1) veh.any:hd_right@[40-80) | ped.any:st_Wait2X@[20-40)
- (1) self:v_obj>=1.5@{[20-40),[40-80)}

### Car:MovAway

R':

- veh.any:hw>=43@[40-80) & self:acc>{0.5,1}@{[5-20),[10-20),[20-40)} & self:seq:st_OutgoLane->st_Stop
- self:bottom>0.8@{now,[20-40)} & self:lateral_steady@{now,[0-20),[20-40)} & self:acc>0.5@[5-20)
- self:v_obj>=0.00068@{[20-40),[40-80)} & self:acc>2@[10-20) & self:seq:st_Jun->st_Brake
- veh.any:hd_left@[5-10) & self:acc>1@[10-20) & self:seq:st_OutgoLane->st_Stop
- self:latm<6.5 & self:z>=31@[5-20) & self:acc>0.5@[40-80)
- ped.any:st_Xing*@[5-10) & self:acc>1@[10-20) & self:seq:st_OutgoLane->st_Stop
- veh.any:off<0.1@[5-20) & self:opening>0.43@[10-20) & self:seq:st_Brake->st_rightParking
- veh.any:seq:st_Brake->st_MovTow & self:v_obj>=1.5@[5-20) & self:seq:st_VehLane->st_Brake
- self:lat_in>0.065@[0-5) & self:opening>0.16@[20-40) & self:seq:st_Stop->st_OutgoLane
- tl.any:lateral_steady@[40-80) & self:acc>1@[10-20) & self:seq:st_OutgoLane->st_Stop
- veh.any:latm<0.38@[0-20) & self:v_obj>=1.5@{[0-5),[0-20),[5-20),[5-10),[10-20)} & self:st_VehLane@[40-80)
- veh.any:lat_out>0.91@[20-40) & self:acc>2@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)} & self:seq:st_Stop->st_Brake
- veh.any:st_IncatRht@[0-5) & self:v_obj>=1.5@[10-20) & self:st_OutgoLane@[20-40)
- veh.any:seq:st_HazLit->st_Brake & self:v_obj>=1.5@[10-20) & self:st_OutgoLane@[20-40)
- self:lat_in>0.1@[0-5) & self:opening>0.16@[20-40) & self:seq:st_Stop->st_OutgoLane
- self:opening>0.16@[10-20) & self:acc>1@[20-40) & self:seq:st_OutgoLane->st_Stop
- veh.any:closing>14@{now,[0-5)} & self:v_obj>=1.5@{[0-5),[0-20),[5-20),[5-10),[10-20)} & self:st_VehLane@[40-80)
- veh.any:st_HazLit@[40-80) & self:acc>1@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)} & self:hd_same@[40-80)
- self:shrinks>{0.05,0.2}@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)} & self:latm<0.38@{now,[20-40),[40-80)} & self:h<0.32@{[0-5),[5-10)} | self:bottom<0.9@[0-5)
- veh.any:acc>{0.5,1,2,3}@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40),[40-80)} & self:latm<0.38@[40-80) & self:acc>1@[5-10)

predicates (uses):

- (10) self:acc>{0.5,1,2,3}@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40),[40-80)}
- (7) self:acc>1@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)}
- (6) self:v_obj>=1.5@{[0-5),[0-20),[5-20),[5-10),[10-20)}
- (3) self:acc>2@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)}
- (3) self:latm<0.38@{now,[20-40),[40-80)}
- (2) self:lateral_steady@{now,[0-20),[20-40)}
- (2) self:shrinks>{0.05,0.2}@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40)}
- (2) self:h>0.16@{now,[20-40)}
- (2) self:opening>{0.16,0.43,0.93,1.6,3.3}@{now,[0-5),[0-20),[5-20),[5-10),[10-20),[20-40),[40-80)}
- (2) self:opening>0.93@{now,[0-5),[0-20),[5-10),[10-20),[20-40)}
- (1) self:acc>{0.5,1}@{[5-20),[10-20),[20-40)}
- (1) self:bottom>0.8@{now,[20-40)}

### Car:MovTow

R':

- veh.any:opening>0.16@[5-10) & self:hd_opp@{now,[20-40),[40-80)} & self:acc>1@[20-40)
- self:st_IncomLane@{now,[20-40),[40-80)} & self:z<69@[40-80) & self:acc>2@[10-20)

predicates (uses):

- (5) self:st_IncomLane@{now,[20-40),[40-80)}
- (3) self:acc>2@{now,[0-5),[0-20),[5-10),[10-20)}
- (3) self:acc>1@{now,[0-20),[5-10),[5-20),[10-20),[20-40)}
- (3) self:acc>{0.5,1,2}@{now,[0-5),[0-20),[5-10),[5-20),[10-20),[20-40)}
- (1) self:hd_opp@{now,[20-40),[40-80)}
- (1) veh.any:bottom>0.8@[40-80) | veh.any:st_LftParking@[40-80)
- (1) veh.any:latm<2.5@[40-80) | veh.any:v_obj>=0.00068@[5-10) | veh.any:seq:st_VehLane->st_Stop
- (1) self:hw>={6.4,12}@[40-80)
- (1) veh.any:opening>{0.43,0.93}@[10-20)
- (1) veh.any:yaw_r>0.1 | veh.any:lat_in>0.18@[5-20) | veh.any:opening>1.6@[0-5) | self:bottom>0.6@[0-5) | self:hw>=12@[40-80) | self:acc>1@[10-20)
- (1) veh.any:latm<{0.38,2.5}@{now,[40-80)} | veh.any:opening>1.6@[20-40) | veh.any:seq:st_VehLane->st_MovAway
- (1) veh.any:dist_steady@[5-10) | self:size_steady@[20-40)

### Car:TurRht

R':

- self:hw<43@[40-80) & self:yaw_r>0.4@[5-20)
- self:yaw_r>0.2@{now,[0-20),[5-10),[5-20),[10-20),[20-40)} & self:grows>0.05@[20-40) & self:ever:st_IncatRht
- veh.any:closing>7.1@[10-20) & self:yaw_r>0.2@{now,[0-20),[5-10),[5-20),[10-20),[20-40)} & self:seq:st_OutgoLane->st_IncatRht
- self:yaw_r>0.2@[20-40) & self:seq:st_IncatRht->st_Jun

predicates (uses):

- (6) self:yaw_r>0.2@{now,[0-20),[5-10),[5-20),[10-20),[20-40)}
- (2) self:yaw_r>0.05@{[5-20),[10-20),[20-40)}
- (1) veh.any:dist_steady@{now,[0-20),[5-10),[5-20),[10-20)}
- (1) self:yaw_r>{0.2,0.4}@{[5-20),[10-20)}
- (1) self:st_Jun@{[20-40),[40-80)}
- (1) ped.any:h>0.08@[5-10) | ped.any:hw>=130@[0-5) | ped.any:lat_out>0.1@[40-80) | ped.any:z<31@{[0-5),[5-10)} | ped.any:st_Jun@[5-10) | self:yaw_r>{0.2,0.4}@{now,[0-5),[0-20),[5-10),[5-20),[10-20)} | self:from_centre>0.08@[5-10)
- (1) veh.any:z<{44,69}@[20-40)

### AV-Stop

R':

- veh.v:{dist_steady@[20-40) & hw>=89@[20-40)}
- veh.v:{hw>=130@[20-40) & out_lane@[40-80) & v_obj<0.046}
- ped.v:{hw>=130@[20-40) & st_LftPav}
- veh.v:{hw>=130@[20-40) & latm>=9.9 & off<0.2}
- veh.any:latm<3.8@[40-80) | ped.any:v_obj<1.2e-11 & veh.v:{hd_opp & hw>=89@[20-40)}
- ped.v:{hw>=130@[20-40) & hw>=43@[20-40) & off<0.2@[40-80)}
- veh.v:{hw>=130@[20-40) & opening>0.93 & v_obj<1.5}
- ped.any:hw>=89@{[5-20),[20-40)} | veh.v:{hw>=130@[20-40) & size_steady & v_obj>=0.046} & tl.any:size_steady@[40-80)
- veh.any:latm<13@[40-80) | veh.any:out_lane@[40-80) | ped.any:bottom<0.55@[5-10) & veh.v:{hw>=130@[20-40) & right_of_me & v_obj<1.5}
- veh.any:bottom<0.55@[20-40) | veh.any:latm<3.8@[40-80) | veh.any:seq:st_Stop->st_MovLft | ped.any:seq:st_Mov->st_MovAway | ped.v:{bottom<0.55 & hw<130 & off<0.4@[40-80)} & veh.v:{hw>=89@[20-40) & st_IncomLane}

predicates (uses):

- (1) veh.any:latm<3.8@[40-80) | ped.any:v_obj<1.2e-11
- (1) ped.any:hw>=89@{[5-20),[20-40)} | veh.v:{hw>=130@[20-40) & size_steady & v_obj>=0.046}
- (1) veh.any:latm<13@[40-80) | veh.any:out_lane@[40-80) | ped.any:bottom<0.55@[5-10)
- (1) veh.any:bottom<0.55@[20-40) | veh.any:latm<3.8@[40-80) | veh.any:seq:st_Stop->st_MovLft | ped.any:seq:st_Mov->st_MovAway | ped.v:{bottom<0.55 & hw<130 & off<0.4@[40-80)}
- (1) ped.v:{opening>0.93@[20-40) & right_of_me} | veh.v:{hw>=130@[20-40) & latm<20 & z>=79} | veh.v:{hw>=130@[20-40) & latm<20 & opening>0.16} | veh.v:{hw>=130@[20-40) & off<0.2 & off>0.05} | veh.v:{hw>=130@[20-40) & off<0.2 & shrinks>0.05} | veh.v:{closing>0.35 & hw>=130@[20-40) & off<0.2} | veh.v:{hw>=130@[20-40) & lat_in>0.065 & off<0.2} | veh.v:{bottom<0.55 & hw>=130@[20-40) & hw>=43@[20-40)} | veh.v:{hw>=130@[20-40) & hw>=43@[20-40) & size_steady} | veh.v:{hw>=130@[20-40) & hw>=43@[20-40) & v_obj<0.00068} | veh.v:{hw>=130@[20-40) & hw>=43@[20-40) & z>=79}
- (1) ped.any:hw>=43@[20-40) | veh.v:{hw>=130@[20-40) & out_lane@[40-80) & v_obj<1.5}
- (1) veh.any:hw>=43@[40-80) | veh.any:v_obj<5.8e-13@[40-80) | ped.any:seq:st_Mov->st_MovAway | ped.v:{off<0.4@[40-80) & tau<2 & z<79@[40-80)} | ped.v:{hw>=3.8@[40-80) & off<0.4@[40-80) & ttc<8.2}
- (1) ped.any:seq:st_RhtPav->st_VehLane | ped.any:seq:st_VehLane->st_Mov | veh.v:{hw>=89@[20-40) & lat_in>0.91} | veh.v:{hd_opp & hw>=89@[20-40)} | ped.v:{hw>=89@[20-40) & v_obj<1.5} | ped.v:{hw>=89@[20-40) & st_Mov*} | ped.v:{hw>=43@[20-40) & hw>=89@[20-40)}
- (1) veh.any:tau_lat<4 | veh.any:hd_left@[40-80) | veh.any:st_Jun@[40-80) | veh.any:seq:st_Jun->st_XingFmLft | veh.any:seq:st_MovTow->st_Jun | ped.any:h<{0.04,0.08}@{now,[0-20),[5-10),[40-80)} | ped.any:v_obj<1.2e-11 | ped.any:v_obj<{0.046,1.5,15}@{now,[0-20),[0-5),[5-20)} | ped.any:latm>={0.38,3.8,6.5,13}@{now,[0-5),[5-10),[20-40)} | ped.any:z>={57,79} | ped.any:yaw_r>{0.05,0.1,0.2,0.4}@{now,[0-20),[5-20),[5-10)} | ped.any:st_XingFmRht@{now,[40-80)} | ped.any:off<{0.1,0.2}@{[0-20),[10-20)} | ped.any:shrinks>{0.05,0.2}@{[0-20),[5-20),[20-40)} | ped.any:size_steady@[40-80) | ped.any:to_centre>0.02@[20-40) | ped.any:hw>=89@{[5-20),[20-40)} | ped.any:latm<6.5@[20-40) | ped.any:lat_out>0.065@[20-40) | ped.any:opening>{0.16,0.43,0.93}@{[0-5),[5-20),[10-20),[20-40)} | ped.any:v_obj>=0.00068@[0-5) | ped.any:st_RhtPav@[20-40) | ped.any:st_LftPav@[0-20) | ped.any:st_Stop@{[0-20),[40-80)} | ped.any:st_Jun@{[5-10),[10-20)} | ped.any:seq:st_Mov->st_VehLane | tl.any:lateral_steady@{now,[40-80)} | ped.v:{hw>=2.1@[40-80) & off<0.2 & off<0.4@[40-80)} | ped.v:{hw>=2.1@[40-80) & latm<6.5 & off<0.4@[40-80)} | ped.v:{hd_left & off<0.4@[40-80) & v_obj>=0.00068} | ped.v:{off<0.4@[40-80) & st_Mov & v_obj>=0.00068} | ped.v:{bottom<0.55 & bottom<0.7 & off<0.4@[40-80)} | ped.v:{bottom<0.7 & off<0.4@[40-80) & shrinks>0.05}
- (1) veh.any:yaw_r>0.1@{now,[0-20)}
- (1) veh.any:st_HazLit@{now,[0-20)} | veh.any:st_MovTow@[0-20)
- (1) veh.any:size_steady@[40-80) | veh.any:lateral_steady@[40-80) | veh.any:hw>={43,89}@{[20-40),[40-80)} | veh.any:dist_steady@[20-40) | veh.any:ever:st_HazLit | ped.any:tau_lat<4@[0-20) | ped.any:hw<43@[0-20) | ped.any:dist_steady@{[0-5),[5-20),[20-40)} | ped.any:seq:st_Mov->st_VehLane | tl.any:lateral_steady@{now,[40-80)} | tl.any:size_steady@[40-80) | ped.v:{latm>=0.38 & off<0.2@[40-80)} | veh.v:{hw>=89@[20-40) & st_rightParking@[40-80)} | tl.v:{lateral_steady@[40-80) & size_steady} | tl.v:{lateral_steady@[40-80) & off>0.1@[40-80)} | ped.v:{opening>0.93@[20-40) & st_MovAway} | ped.v:{off<0.2 & opening>0.93@[20-40)} | veh.v:{hw>=130@[20-40) & latm<13 & left_of_me} | ped.v:{h>0.04 & latm>=2.5 & off<0.4@[40-80)} | ped.v:{latm>=2.5 & off<0.4@[40-80) & st_XingFmRht} | ped.v:{bottom<0.7 & off<0.2 & off<0.4@[40-80)} | ped.v:{bottom<0.7 & latm<9.9 & off<0.4@[40-80)}

### AV-Mov

R':

- veh.any:shrinks>0.05@[10-20) & veh.v:{hw<12@[0-20) & v_obj>=0.046}
- veh.any:hw<12@[20-40) | veh.v:{hw<12@[0-20) & v_obj>=0.046} & veh.v:{h<0.16 & hd_opp@[20-40) & hw>=6.4}
- veh.v:{grows>0.05 & lat_in>1.9@[10-20) & st_LftParking@[20-40)} & !ped.any:st_VehLane | !ped.any:st_Xing*
- veh.any:v_obj<5.8e-13@[10-20) & veh.v:{hw<12@[0-20) & v_obj>=0.046}
- tl.any:grows>0.05@{[0-20),[5-20)} & veh.v:{hw<12@[0-20) & v_obj>=0.046}
- veh.any:ever:st_parking & veh.v:{in_lane@[5-10) & off<0.1@[10-20)} & !veh.any:st_Jun
- veh.any:hw<89@[20-40) & veh.v:{closing>2.6 & h<0.16 & hd_opp@[20-40)} & !veh.any:st_Jun
- veh.any:z>=44@{now,[20-40)} & ped.any:ever:st_VehLane & ego:dec>0.5
- veh.any:grows>{0.05,0.2}@{now,[5-20),[5-10)} | ped.any:yaw_r>0.05@{now,[0-5)} | !veh.any:st_HazLit & ped.any:hw<12@{now,[0-5)} & ped.any:z>=69@[10-20)
- veh.any:closing>7.1@{now,[0-5),[5-20),[10-20)} & veh.any:v_obj<1.2e-11@[10-20) & veh.v:{hw<6.4 & v_obj<1.2e-11}
- veh.any:off>0.4@[40-80) & veh.v:{hw<12@[0-20) & v_obj>=0.046}
- veh.any:tau<3@[0-5) & veh.v:{hw<12@[0-5) & st_Jun & z<31}
- veh.any:st_MovAway@[10-20) & veh.v:{hw<12@[0-5) & st_Jun & z<31}

predicates (uses):

- (5) ego:speed>{0.05,0.1}
- (2) ped.any:hw<12@{now,[0-5)}
- (2) veh.any:hw<12@{now,[0-20),[5-20),[10-20),[20-40)}
- (1) veh.any:hw<12@[20-40) | veh.v:{hw<12@[0-20) & v_obj>=0.046}
- (1) !ped.any:st_VehLane | !ped.any:st_Xing*
- (1) tl.any:grows>0.05@{[0-20),[5-20)}
- (1) veh.any:z>=44@{now,[20-40)}
- (1) veh.any:grows>{0.05,0.2}@{now,[5-20),[5-10)} | ped.any:yaw_r>0.05@{now,[0-5)} | !veh.any:st_HazLit
- (1) veh.any:closing>7.1@{now,[0-5),[5-20),[10-20)}
- (1) veh.v:{h>0.01 & hd_opp@[20-40) & off>0.2@[20-40)} | veh.v:{grows>0.05 & off<0.05@[5-20) & to_centre>0.02@[10-20)}
- (1) ego:dec>0.5 | veh.v:{hw<12@[0-5) & st_Jun & z<44}
- (1) veh.any:st_IncomLane | veh.any:shrinks>0.2@[5-20) | ped.any:dist_steady | ped.any:latm>=13@[0-20) | ped.any:seq:st_Pav->st_MovTow | ped.any:seq:st_Pav->st_Xing | veh.v:{h>0.04 & hw<12@[0-5) & st_Jun}

