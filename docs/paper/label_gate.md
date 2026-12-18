# Simulated annotator bias (SUMO pedestrians, scripts/label_gate.sh)

g0 clean, g1 deterministic distance gate, g2 soft gate. test = gated: the benchmark score; true: the behaviour. Budget-matched recall @0.25 / @1 FA/min and the area (FA <= 1). cue: R rules with a self: distance / size literal.

| head | gate | test | onsets | R+T @.25 / @1 / area | +list @.25 / @1 / area | GBM @.25 / @1 / area | R rules | with cue |
|---|---|---|---|---|---|---|---|---|
| Ped:Mov | g0 | gated | 64 | 0.02 / 0.02 / 0.02 | 0.07 / 0.17 / 0.12 | 0.11 / 0.28 / 0.17 | 6 | 6 |
| Ped:Mov | g1 | gated | 20 | 0.15 / 0.15 / 0.15 | 0.40 / 0.65 / 0.53 | 0.19 / 0.60 / 0.37 | 6 | 3 |
| Ped:Mov | g1 | true | 64 | 0.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.01 | 0.01 / 0.02 / 0.01 | 6 | 3 |
| Ped:Mov | g2 | gated | 9 | -- / -- / -- | -- / -- / -- | 0.10 / 0.40 / 0.21 | 0 | 0 |
| Ped:Mov | g2 | true | 64 | -- / -- / -- | -- / -- / -- | 0.01 / 0.05 / 0.03 | 0 | 0 |
| Ped:Wait2X | g0 | gated | 39 | 0.10 / 0.10 / 0.10 | 0.35 / 0.54 / 0.42 | 0.09 / 0.37 / 0.19 | 3 | 1 |
| Ped:Wait2X | g1 | gated | 38 | 0.63 / 0.63 / 0.60 | 0.71 / 0.71 / 0.67 | 0.81 / 0.89 / 0.80 | 8 | 6 |
| Ped:Wait2X | g1 | true | 39 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.16 / 0.28 / 0.21 | 8 | 6 |
| Ped:Wait2X | g2 | gated | 12 | 0.49 / 0.67 / 0.56 | 0.51 / 0.67 / 0.55 | 0.30 / 0.78 / 0.52 | 33 | 19 |
| Ped:Wait2X | g2 | true | 39 | 0.05 / 0.05 / 0.05 | 0.07 / 0.10 / 0.09 | 0.13 / 0.18 / 0.15 | 33 | 19 |
| Ped:Xing | g0 | gated | 28 | 0.11 / 0.21 / 0.15 | 0.14 / 0.28 / 0.19 | 0.08 / 0.23 / 0.13 | 7 | 2 |
| Ped:Xing | g1 | gated | 11 | 0.64 / 0.64 / 0.62 | 0.82 / 0.82 / 0.73 | 0.41 / 0.85 / 0.59 | 8 | 6 |
| Ped:Xing | g1 | true | 28 | 0.00 / 0.00 / 0.00 | 0.04 / 0.04 / 0.04 | 0.02 / 0.07 / 0.04 | 8 | 6 |
| Ped:Xing | g2 | gated | 4 | -- / -- / -- | -- / -- / -- | 0.07 / 0.28 / 0.15 | 0 | 0 |
| Ped:Xing | g2 | true | 28 | -- / -- / -- | -- / -- / -- | 0.00 / 0.00 / 0.00 | 0 | 0 |

## Ped:Mov g0: R

- `self:h<0.08@[40-80) & self:from_centre>0.02@[0-5) & self:Mov*@[0-20)`
- `ped.any:off>0.1@[0-20) & self:h<0.08@[40-80) & self:Mov*@[0-5)`
- `self:from_centre>0.02@[0-20) & self:z<79@[40-80) & self:Mov*@[5-10)`
- `veh.any:v_obj<0.42@[40-80) & self:h<0.08@[40-80) & self:Mov*@[0-5)`
- `self:h<0.08@[40-80) & self:from_centre>0.02@[0-20) & self:MovAway@[5-20)`
- `self:h<0.08@[40-80) & self:from_centre>0.02@[0-20) & self:Mov*@[0-5)`

## Ped:Mov g1: R

- `self:off<0.2 & self:Mov & self:tau<3@[0-5)`
- `veh.any:latm<2.8 & self:bottom>0.9@[20-40) & self:XingFmLft@[20-40)`
- `self:tau<4@[10-20) & self:lat_in>0.79@[0-20) & self:Mov@[0-20)`
- `self:tau<8@[40-80) & self:z<53@[40-80) & self:Mov@[0-20)`
- `self:Mov & self:tau<3@[0-5) & self:latm<5.7@[40-80)`
- `veh.any:hw>=45 & self:hw<15@[10-20) & self:XingFmLft@[10-20)`

## Ped:Mov g2: R


## Ped:Wait2X g0: R

- `self:latm<5.7 & self:LftPav@[20-40) & self:Mov@[0-5)`
- `veh.any:hw>=8.2@[0-5) & self:Stop@[0-5)`
- `veh.any:tau<8@[40-80) & self:hw<5.1@[20-40) & self:Mov@[0-5)`

## Ped:Wait2X g1: R

- `self:ttc<2.1 & self:latm<5.7 & self:Wait2X`
- `veh.any:latm>=5.7@[20-40) & self:Wait2X & self:bottom>0.7@[0-5)`
- `veh.any:MovAway & self:bottom>0.7@[0-20) & self:Wait2X@[40-80)`
- `veh.any:latm>=10@[5-10) & self:z<21@[0-20) & self:Wait2X@[20-40)`
- `ped.any:off>0.2@[0-5) & self:Wait2X & self:tau<3@[10-20)`
- `self:bottom>0.7@[0-20) & self:lat_in>0.074@[5-20) & self:Wait2X@[40-80)`
- `veh.any:v_obj<-0.013@[40-80) & self:h>0.16@[0-5) & self:Wait2X@[20-40)`
- `self:bottom>0.7@[0-20) & self:tau<6@[5-20) & self:Wait2X@[40-80)`

## Ped:Wait2X g2: R

- `self:Wait2X & self:h>0.32@[5-10) & self:bottom>0.8@[10-20)`
- `bk:dist_junction<15@[0-5) & self:in_lane@[40-80) & veh.any:lat_in>{0.14,0.29}@{[0-5),[5-10)}`
- `veh.any:Stop@[10-20) & bk:dist_junction<15@[5-10) & self:bottom>0.7@[0-5)`
- `ped.any:ttc<8.3@[20-40) & self:ttc<3.5@[20-40) & self:v_obj<-1.1@[5-10)`
- `bk:a_req_stop<{1,1.6,3.2}@{[0-5),[5-10)} & self:Wait2X & self:bottom>0.7@[5-20)`
- `bk:t_junction<0.97@[0-20) & bk:t_junction<1.5@[0-5) & self:h>0.16@[5-20)`
- `veh.any:Brake & self:off>0.1@[0-5) & self:z<21@[5-20)`
- `veh.any:lat_in>0.79@[40-80) & ped.any:hw<3@[0-20) & bk:t_junction<0.97@[0-20)`
- `self:grows>0.2@[40-80) & veh.any:shrinks>0.05@[0-20)`
- `bk:dist_junction<7.9@[0-20) & bk:t_junction<2@[5-10) & self:latm<2.8@[40-80)`

## Ped:Xing g0: R

- `veh.any:hw<15@[40-80) & self:bottom>0.6@[40-80) & self:latm>=5.7@[40-80)`
- `veh.any:hw<8.2@[0-5) & ped.any:Xing@[5-20) & self:lat_out>0.14@[5-20)`
- `veh.any:hw>=95@[40-80) & veh.any:Stop@[5-20) & self:Wait2X`
- `veh.any:latm>=10@[5-10) & ped.any:lat_out>0.29 & tl.any:Green@[5-10)`
- `veh.any:MovAway@[0-5) & ped.any:Xing@[5-10)`
- `veh.any:latm<5.7@[5-10) & ped.any:lat_out>0.29 & tl.any:Green@[5-10)`
- `self:hw<5.1@[5-10) & self:lat_out>0.074@[10-20) & !ped.any:MovTow`

## Ped:Xing g1: R

- `self:bottom>0.7 & self:Xing & self:off<0.4@[40-80)`
- `ego:AV-Mov@[5-10) & self:bottom>0.7 & self:Xing`
- `self:latm<5.7 & self:hw<3@[5-20) & self:Xing@[0-20)`
- `ped.any:from_centre>0.08@[0-20) & self:Xing & self:tau<3@[5-20)`
- `veh.any:bottom<0.55@[0-5) & self:bottom>0.7 & self:Xing`
- `veh.any:lat_in>0.074 & tl.any:tau<3 & self:Xing`
- `self:bottom>0.7 & self:Xing & self:lat_in>0.29@[20-40)`
- `self:bottom>0.7 & self:hw<45@[40-80) & self:Xing@[0-20)`

## Ped:Xing g2: R

