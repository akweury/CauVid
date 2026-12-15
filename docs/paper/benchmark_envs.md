# Benchmark environments: design and progress tracker

Living table (agreed with the user on 2026-12-11). **Update it after every experiment**: a step is ✅ done, 🔄
running / in progress, ⚠️ done with a problem (see the note), ❌ failed, ⬜ not started, — not applicable. The
design discussion is in `notes_experiments_plan.md` sec. 10; per-environment details in the notes linked in the last
column.

Common protocol: head AV-Brake (ego; A1: agent head), rho 1 / 0.9, eps 0 / 0.1 / 0.3 on the cause, independent and
flipped test, do-pairs on the distractor (k = 2, frozen settings of `notes_confounding_noise.md`), thresholds on val
at fixed FA/min budgets. An environment is accepted only by the method-free checks (scene checks + strongest-shortcut
CS), never by the method's results.

## 1. Design

| id | cause | distractor | class relation | shortcut differs by | confounding from | plausible shortcut | tests |
|---|---|---|---|---|---|---|---|
| E1 | junction control, must yield (bk, not an agent) | pedestrian on the sidewalk | different (bk vs ped) | agent class | injected rho | no | the simplest case: a class-level ban suffices |
| B1 | pedestrian crossing (ped) | pedestrian pacing at the curb (ped) | same group | action family (xing vs Mov) | injected rho | weak | ban scope must be the atom family, not the class |
| B1b | pedestrian crossing (ped) | pedestrian waiting at the curb, timed with the event (ped) | same group | action family + earlier | injected, timed | yes | interventions are necessary |
| V1 | lead vehicle brakes (R3; car) | truck in the adjacent lane brakes at the same time (veh) | same group, same family (Brake) | role (lead vs any) | injected rho | yes | binding: the true rule must survive; since p7 (2026-12-14) only via same-vehicle binding `veh.v:{Brake & in_lane}` (no selectors) |
| V1g | lead brakes AND close (two literals) | truck brakes, partial (P_s, R_s 0.6-1) (veh) | same group, same family | selector + a weak parent | injected (P_s, R_s) | yes, partial | the search: shortcut conjunctions vs a two-literal truth; find or certify a tie (sec. 13) |
| V2 | red traffic light (tl) | oncoming vehicles stopping (veh) | different (tl vs veh) | agent class | natural common cause (signal phase) | yes | confounding the simulator makes by itself |
| V3 | cyclist entering the ego's lane (Cyc) | motorbike in the adjacent lane (Mobike) | same group (cyc), other subclass | role / position + speed | injected rho | yes | the cyc group; subclasses inside a group |
| V4 | pedestrian stepping out behind a stopped bus (occluded at the brake) | the stopped bus (Bus) | different (ped vs veh) | visibility over time | natural (occlusion) + injected rho | yes | memory: cause in the past, shortcut in the present |
| M1 | pedestrian crossing OR lead vehicle brakes | waiting pedestrian (correlated with the pedestrian cause only) | mixed | action family | injected rho | yes | a disjunctive truth: keep both true rules |
| M2 | pedestrian crossing (ped) | waiting pedestrian + cyclist at the curb, both timed | mixed | class + family | injected, timed | yes | two intervention targets |
| A1 (optional) | lead car brakes for a pedestrian in front of it (R1 of another driver) | pedestrian on the other side | different | class + position | injected rho | yes | an agent head (Car:Brake) |

Dials on B1b (not environments; x-axis = CS): timing strength (old B1c), lead-time variance (old B1d), P(cue
without an event) (old B1e).

## 2. Progress

Columns:
- gen: generator code + data;
- scene: scene checks (`conf_check.py`);
- do: do-pairs with unchanged brakes;
- CS: strongest-shortcut confounding strength;
- method: frozen settings;
- no-int: ablation without interventions;
- GBM: plain GBM;
- GBM+int: `--pr_gbm_int` data / balance / ban;
- former: `--pr_baseline_model former` (none / ban).

| id | gen | scene | do | CS | method | no-int | GBM | GBM+int | former | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | ✅ | ✅ | ✅ | ✅ 0.49-0.66 (rho 1), 0.03-0.52 (rho 0.9) | ⚠️ old rule language; p7 rerun 🔄 | ⬜ (p7 rerun) | ✅ | ✅ ban / data / balance | ✅ none / ban | `notes_confounding_noise.md`; 2026-12-14: p7 rerun of the int chain (frozen / noint / gban / fban, eps 0 / 0.1 / 0.3) |
| B1 | ✅ | ✅ | ✅ 0 / 40 changed | ⚠️ 0.00 (rho 1 and 0.9, every eps): not confounded at the events | ✅ (old language) | ⬜ | ✅ | ⬜ | ⬜ | `notes_b1_design.md` sec. 1-9, 14; not rerun in p7 (too weakly confounded to be a benchmark) |
| B1b | ✅ | ✅ | ✅ 2 / 46 changed | ⚠️ 0.02-0.07 (rho 1 and 0.9): weak at the events | ⚠️ old rule language; p7 rerun 🔄 | ✅ flipped FA 0.13-0.56 (old) | ✅ | ✅ ban / data / balance | ✅ none / ban | `notes_b1_design.md` sec. 10-17; 2026-12-14: p7 rerun of the int chain |
| V1 | ✅ | ✅ | ✅ 0 / 100 changed | ✅ 1.00 (rho 1), 0.00-0.79 (rho 0.9) | ⚠️ p7 grid done, budget table before the R-alone fix: frozen / noint rerun 🔄 | ⚠️ same | ✅ fooled at rho 1 (flip FA 1.5-1.7) | ✅ ban | ✅ ban rho 1; rho 0.9 eps 0 / 0.3 rerun 🔄 (OOM) | `notes_v1_design.md` |
| V1g | ✅ R_s 1 / 0.8 / 0.6 | ✅ | ✅ | ✅ noise table (truck 0.96) | ✅ R_s 1 / 0.8 / 0.6 x eps 0 / 0.1 / 0.3: flip FA <= 0.06 | ✅ fooled at R_s 1 / 0.8 | ✅ | ✅ ban | ✅ ban; R_s 0.6 eps 0.1 rerun 🔄 (OOM) | `notes_v1g_design.md` |
| V2 | ✅ rho 1 / 0.9 | ✅ | ✅ do(remove) + do(green) | ✅ noise table | ✅ rho 1 (flip FA 0.19 with noise) / 0.9 (0.00) | ✅ fooled with noise | ✅ | ✅ ban; data (do(green)) fooled | ✅ ban | `notes_v2_design.md`; do(green) with cause families 🔄 |
| V3 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| V4 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| M1 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| M2 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | |
| A1 | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ | optional |

## 3. Headline numbers (flipped test @ 0.25 FA/min, P / R / FA/min; filled as results come)

| id | rho / eps | method | no-int | GBM | GBM+ban | GBM+data | former | former+ban |
|---|---|---|---|---|---|---|---|---|
| E1 | 1 / 0.1 | 0.951 / 0.917 / 0.13 | | 0.791 / 0.917 / 0.66 | 0.822 / 0.917 / 0.58 | 0.799 / 0.899 / 0.61 | 0.767 / 0.917 / 0.75 | 0.784 / 0.917 / 0.69 |
| E1 | 1 / 0.3 | 0.863 / 0.619 / 0.27 | | 0.607 / 0.387 / 0.67 | 0.000 / 0.000 / 0.54 | 0.632 / 0.423 / 0.67 | 0.519 / 0.310 / 0.82 | 0.742 / 0.685 / 0.64 |
| B1b | 1 / 0 | 1.000 / 0.899 / 0.00 | 1.000 / 0.478 / 0.00 | 0.993 / 0.912 / 0.00 | 0.366 / 0.981 / 1.19 | 0.993 / 0.918 / 0.00 | 0.968 / 0.925 / 0.02 | 0.498 / 0.943 / 0.66 |
| B1b | 1 / 0.1 | 1.000 / 0.799 / 0.00 | 0.484 / 0.780 / 0.56 | 0.674 / 0.805 / 0.27 | 1.000 / 0.767 / 0.00 | 0.735 / 0.818 / 0.20 | 0.785 / 0.799 / 0.15 | 0.426 / 0.843 / 0.81 |
| V1 | 1 / 0 | 1.000 / 1.000 / 0.00 | 1.000 / 1.000 / 0.00 (val tie) | 0.000 / 0.000 / 1.53 | 1.000 / 1.000 / 0.00 | 0.217 / 0.204 / 1.13 | 0.124 / 0.153 / 1.61 | 0.994 / 1.000 / 0.01 |
| V1 | 1 / 0.1 | 1.000 / 0.611 / 0.00 | 0.455 / 0.904 / 1.61 | 0.000 / 0.000 / 1.71 | 0.877 / 0.904 / 0.19 | 0.417 / 0.777 / 1.63 | 0.098 / 0.121 / 1.66 | 0.882 / 0.904 / 0.18 |
| V1 | 1 / 0.3 | 1.000 / 0.694 / 0.00 | 0.391 / 0.694 / 1.61 | 0.011 / 0.013 / 1.74 | 0.624 / 0.694 / 0.64 | 0.379 / 0.662 / 1.63 | 0.134 / 0.172 / 1.72 | 0.686 / 0.694 / 0.47 |

## Log

- 2026-12-15: wod3d all 754: lidar coverage veh 0.37 / ped 0.77 / cyc 0.66 / tl 0 (veh low: far vehicles beyond the ~75 m lidar labels). Decision (user): far small objects are not considered -> prim_rules --pr_min_box_h (drop road-user frames with box height < share of the image; 0.03 ~ a car beyond ~80 m; traffic lights kept). Plan: per head boxes-only vs +3D, both with --pr_min_box_h 0.03.
- 2026-12-15: wod3d 10-video check: lidar coverage veh 0.52 / ped 0.72 / cyc 0.99 / tl 0 (the association table covers pedestrians only -> always project too); ego speed / acc plausible. prim_rules --pr_wod3d <dir>: measured Z / X / in_lane / closing / ttc / lat_v / v_obj / ego speed over the box estimates where a lidar box is matched (same atom names: boxes-only vs +3D directly comparable), new states dec>c (agent, self:) and ego:v<c / ego:dec>c; off = unchanged vocabulary. Unit test OK.
- 2026-12-15: Waymo v2 columns as assumed; lidar_box also has speed / acceleration. camera_to_lidar_box_association is EMPTY in (at least) segment 1001709... -> wod3d.py falls back to projecting the lidar boxes into the FRONT camera (camera_calibration, pinhole) and greedy IoU >= 0.3 with the camera boxes per frame; toy test exact (2 cars, positions / speeds recovered).
- 2026-12-15: Waymo match, all 798: 754 by index with IoU rate >= 0.5 (median 1.00; 740 at offset 0, 14 at +-1..5); content-search matches unreliable (segments claimed twice) -> discarded; scale/shift fit rescued none. Use the 754, drop 44 (5.5%). New scripts/wod3d.py: per matched video ego [speed, acc, yaw rate] from vehicle_pose and per ROAD++ tube [x, y, z, dist, closing, own speed, own acc, rel heading] via camera_box -> camera_to_lidar_box_association -> lidar_box (world-frame differentiation); toy test exact.
- 2026-12-15: ROAD++ PrimFormer (felis; same split, rules identical to the GBM runs). Recall @0.25 FA (val thr) rules / GBM / PrimFormer; AP GBM / PrimFormer: AV-Stop 0.14 / 0.37 / 0.03 (PrimFormer 0.37 @0.5, 0.69 @1.0); AP 0.44 / 0.34. Car:Stop 0.03 / 0.05 / 0.04; AP 0.11 / 0.08. veh:Brake 0.00 / 0.01 / 0.07; AP 0.10 / 0.08. All three model classes near chance on the agent heads; on AV-Stop the GBM is best, rules lowest recall but the only ones with event P 0.42 at FA 0.21.
- 2026-12-15: Waymo match, first 20 videos: 17 by index with IoU rate 1.00 (ROAD++ boxes = Waymo FRONT camera_box), offset 0. 3 (train_00009/12/18) are the right segment but their ROAD++ boxes are shifted horizontally by a constant (~0.107 of the width in train_00009, same size, same y). waymo_match.py now fits a per-video (dx, dy) by size-matched boxes and stores it ('shift') for the later 3D join.
- 2026-12-15: ROAD++ inputs: plan to add Waymo v2.0.1 perception data (vehicle_pose -> exact ego speed / accel; lidar_box -> other agents' 3D position / speed; map later). ROAD-Waymo trainval = 798 'train_' videos = the 798 Waymo v2 training segments (validation 202 = ROAD++ test, no labels). Hypothesis train_NNNNN = NNNNN-th sorted segment (convert_waymo_to_coco.py sorts the tfrecords); check: scripts/waymo_match.py (ROAD++ boxes vs Waymo FRONT camera_box IoU per frame, content search as fallback). gcloud only via docker (google/cloud-sdk:slim, creds in ~/.gcloud_docker).
- 2026-12-15: fplain on dgx2equus (A100 40 GB): 17 of 66 jobs failed with CUDA OOM (2 former jobs per 40 GB card, 15-19 GB each + backward). Fix: FBAN_PAR=1 on 40 GB cards; conf_noise.sh SKIP_DONE=1 reruns only the failed jobs (v90 5, tl100 5, g80 5, e90 1, g60 1).
- 2026-12-15: ROAD++ agent heads (full, p7, noint, audit; sync 20261214-2253/2254_prim_rules_w20_ag). Both hard for every model: Car:Stop (train/val/test onsets 475/137/101) GBM AP 0.11, @0.25 FA recall R 0.03 (FA 0.06) vs GBM 0.05 (0.10); @1.0 GBM 0.24. veh:Brake (739/209/149) GBM AP 0.10, @0.25 R 0.00 vs GBM 0.007; @1.0 GBM 0.26. Hypotheses all event P <= 0.13 (red & self in ego lane 0.13 / 0.05; ego stops 0.04; another vehicle stops 0.02). Car:Stop audit: 269 kept, 41 groups, 71 indistinguishable; main group: red light vs a crossing vehicle (veh.any:XingFmRht), both with self:Brake@[40-80), case 1, do(tl, veh) - a natural V2-like confounder (cross traffic moves while our light is red), but on 1+1 exclusive val onsets. Conclusion: ROAD++ low-level onset prediction at fixed FA budgets is near-unpredictable for rules and GBM alike; use ROAD++ as a demonstration (audit finds a natural pair; perception-level intervention), not as a budget table.
- 2026-12-14 (night): decision (user): ROAD++ main head = other agents' heads (veh:Brake ~740 / Car:Stop ~475 train onsets, 3-5x AV-Stop). Config configs/hyp/trace_roadpp_agent.json (red light, another vehicle stops / brakes, pedestrian crosses; shortcuts: the ego stops, self at junction / incoming lane / ego lane; precursor self braked). Open gap: no tier-A 'its lead vehicle' relation (abk is SUMO truth) - add a box-based relational primitive if the audit shows the lead as the missing cause.
- 2026-12-14 (night): ROAD++ AV-Stop first run (full, p7, noint, audit; sync 20261214-221014_prim_rules_w20). Onsets train/val/test 158/36/35. Rules R: 3 rules, test recall 0.14 @ FA 0.21; GBM 0.37 @ 0.24 (val thr), AP 0.09 vs 0.44. Hypotheses (test event P / R / FA): red light 0.58 / 0.51 / 0.42 (best simple cause, row P only 0.21 - holds long before the onset), lead stops in lane 0.12 / 0.66 / 5.1, pedestrian crosses 0.17 / 0.14 / 0.72, vehicle at junction 0.21 / 0.83 / 3.3, any vehicle stops 0.20 / 0.94 / 4.0 (= base rate ego moving 0.20 / 0.97 / 4.0). No natural shortcut stands out: every simple atom is far below the 0.7 bar. Audit: 1 indistinguishable pair, red light (big, steady) vs 'traffic light in view (no colour) & pedestrian moves laterally' on 2+2 val onsets -> do(ped, tl). Kept rules mostly 1-onset coincidences (8433 atoms vs 158 onsets). Missing atoms: veh.v:{Stop & IncomLane}, tl.count>=1.
- 2026-12-14 (night): ROAD++ step 4 start. ROAD++ has no AV-Brake label (1 onset): head = AV-Stop. Tier-A language only (bk auto-off without meta/world; --pr_int / flip / --pr_obj_drop / --pr_cs_cause_agent / SUMO hyp configs do not apply). New diagnosis config configs/hyp/trace_roadpp.json (H1 red, H2 lead stops in lane, H3 pedestrian crosses; S1 oncoming stops, S2 vehicle at junction, S3 pedestrian waits, S4 any vehicle stops, S5 parked). First run: prim_rules full AV-Stop, noint, --pr_audit True (disagreement pairs without a ref = natural-shortcut candidates).
- 2026-12-14 (night): V2 do(green) with the cause-family fixpoint (tlc100 frozen): flip FA@0.25 0.00 / 0.23 / 0.26 at eps 0 / .1 / .3 (recall 1.00 / .90 / .64; was 0.00 / 0.30 / 0.66 with one round). Converges in 2 rounds (round 2 bans veh:IncomLane, MovTow, left_of_me, v_obj; at eps .3 also tl:bottom, tl:lateral_steady - cause-agent families banned, harmless here but acquittal is only kept from round 1). gdata (GBM + do rows) still fooled: 0.00 / 1.64 / 1.66. B1b crossing rho 1 Transformer+ban: 0.63 / 1.02 / 0.01 (recall .93 / .85 / .65). Main tables now 33 settings: ours 11/11 + 20/22 in budget, FA 0.06; no int 8/11 + 4/22; GBM 9/11 + 5/22; GBM+ban 6/11 + 8/22; Transformer+ban 8/11 + 9/22.
- 2026-12-14 (late): plain Transformer run type `fplain` (int_chain.sh; no intervention info) so each model class has a before/after pair; queued per GPU with scripts/fplain_queue.sh (FG=1 runs int_chain in the foreground). New table tab_main_before_after.tex (rules noint->ours, GBM->GBM+ban, Transformer->Transformer+ban); Transformer 'before' pending.
- 2026-12-14 20:42: B1b rho 0.9 former+ban: flip 0.925 / 0.00, 0.831 / 0.21, 0.619 / 0.00 (in budget). Summary over 30 settings: ours 10/10 + 18/20 in budget, mean FA 0.06; former+ban 8/10 + 8/20. B1b rho 1 former+ban still running.
- 2026-12-14 18:50: B1b p7 (flip @0.25, R / FA; ours | noint | GBM | GBM+ban; former+ban running). rho 1: .91/.00 | .60/.00 | .92/.01 | .98/1.16; .79/.08 | .79/.87 | .82/.31 | .79/.00; .63/.01 | .63/.28 | .63/.00 | .67/.08. rho 0.9: .88/.09 | .89/.00 | .99/.20 | .96/.13; .77/.03 | .82/.08 | .83/.07 | .86/.37; .63/.01 | .62/.11 | .64/.00 | .64/.02. Shortcut hypotheses weak (waiting pedestrian train P 0.19), as the CS said. V1 rho 0.9 former+ban eps 0 (gallus, FBAN_PAR 1): 1.00 / 0.15. Main tables: + yield (E1) and crossing (B1b) rows; summary over 27 settings: ours 9/9 + 16/18 in budget (misses = yield eps 0.3, bk noise).
- 2026-12-14 17:10: E1 p7 int chain (flip @0.25, R / FA; ours | noint | GBM | GBM+ban | former+ban). rho 1: eps 0 1.00/.00 | 1.00/.00 | .99/.00 | 1.00/.00 | 1.00/.00; 0.1 .92/.13 | .92/.53 | .92/.67 | .92/.59 | .92/.74; 0.3 .62/.27 | .66/.58 | .36/.67 | .58/.61 | .69/.64. rho 0.9: eps 0 all 1.00/.00 except former+ban 1.00/.46; 0.1 .92/.08 | .92/.35 | .92/.67 | .92/.54 | .92/.50; 0.3 .55/.26 | .16/.61 | .46/.62 | .37/.53 | .48/.54. Ours = the true rule `bk:must_yield & bk:t_junction<2.6` (+1) at every eps; its FA 0.26-0.27 at eps 0.3 is the bk noise itself (control flipped both ways: the true rule's own ind precision 0.83), not the pedestrian (do arms 0.77 / 0.75). B1b rho 1 (only gban so far): ours .91/.00, .79/.08, .63/.01; GBM+ban .98/1.16, .79/.00, .67/.08.
- 2026-12-14 16:25: V1 rho 0.9 rerun (R-alone budget table): ours flip 1.000 / 0.00, 0.911 / 0.06, 0.694 / 0.09 (unchanged); noint 1.000 / 0.00, 0.911 / 0.54, 0.694 / 0.72 (was 1.36 / 1.42 with the old budget table: still fooled); former+ban 0.911 / 0.34, 0.720 / 0.49; flip eps 0 OOM again (40 GB card). Main tables: no dagger left; summary over 20 settings: ours 6/6 + 14/14 in budget, mean FA 0.05.
- 2026-12-14 16:20: g60 former+ban eps 0.1 rerun: flip 0.942 / 0.17 (in budget). do(green) with cause families (one round): flip FA 0.00 / 0.30 / 0.66 (was 0.00 / 1.29 / 1.46); leftovers = oncoming-car state families not implicated in round 1. Summary table now 18 settings (ours 6/6 + 12/12 in budget).
- 2026-12-14 16:03: V1 rho 1 frozen / noint rerun with the R-alone budget table: identical flip numbers (ours 1.000 / 1.000 / 0.00, 1.000 / 0.904 / 0.00, 0.872 / 0.694 / 0.15; noint 0.27 / 1.61 / 1.61); dagger removed from the rho 1 rows. eps 0.3: R +2 rules, do arms 0.710 / 0.700.
- 2026-12-14 (late): v90_fban: 3 of 6 jobs (flip eps 0 / 0.3, ind eps 0.3) CUDA OOM on a 40 GB card (6 former jobs at once). int_chain.sh: FBAN_PAR (default 2) former jobs at a time; predict batch 1024. Rerun pending.
- 2026-12-14 (late): partial shortcuts + do(green). Flip @0.25, R / FA (ours | noint | GBM | GBM+ban | former+ban). g80: eps0 .99/.02 | .99/.26 | .99/.09 | 1.00/.33 | -; 0.1 .92/.06 | .93/.45 | .94/.23 | .94/.32 | -; 0.3 .69/.06 | .76/.54 | .77/.38 | .76/.56 | .75/.35 (former+ban flip: eps 0 .99/.17, 0.1 .90/.02, 0.3 .75/.35; its ind eps 0.1 run OOM). g60: eps0 .99/.04 | .99/.01 | .99/.14 | 1.00/.33 | .99/.14; 0.1 .92/.02 | .94/.14 | .97/.24 | .94/.15 | OOM; 0.3 .71/.01 | .78/.14 | .79/.27 | .77/.25 | .79/.23. tl90: eps0 all 1.00/.00; 0.1 .89/.00 | .89/1.49 | .89/1.44 | .90/.06 | .90/.43; 0.3 .63/.00 | .65/1.58 | .66/1.62 | .64/.55 | .59/.00. g100 former+ban: .99/1.01, .91/.98, .70/.67. Shortcut harm falls with the confounding strength (noint FA at eps 0.1: g100 .87, g80 .45, g60 .14); ours stays <= 0.06 everywhere. GBM+ban is worse than plain GBM at eps 0 on g80 / g60 (0.33 vs 0.09 / 0.14). do(green) rerun (source-brake ordering): the pairs now separate the hypotheses (H1 red 2/0, H3 oncoming brakes 0/2), 63 of 199 rules dropped, but `veh.v:{Brake@[5-20) & hw<7.1@[5-20) & hw>=5.2}` alarmed in the green arm of fewer than 2 pairs, survived and entered R: flip FA 1.87 (eps 0.1) / 1.57 (0.3); gdata (GBM + do rows) 1.64 / 1.66. Proposed: in cause mode one alarm in a cause-off arm (no brake there by construction) suffices. g60 fban eps 0.1 OOM (6 runs on one GPU): predict batch 4096 -> 1024.
- 2026-12-14: V1 p7 grid (rho 1 / 0.9, eps 0 / 0.1 / 0.3): frozen R `veh.v:{Brake & hw>=2.4 & off<0.025}` without selectors, flip 1.000 / 1.000 / 0.00 (rho 1, eps 0), 0.872 / 0.694 / 0.15 (eps 0.3); GBM fully fooled at rho 1; noint at rho 0.9 correct at eps 0 but fooled at 0.1 / 0.3. g100 p7 grid with the new budget table: frozen flip 1.000 / 0.988 / 0.00 (eps 0) ... 1.000 / 0.699 / 0.00 (0.3), ind FA 0.01. do(green) first run inert (1 informative pair of 2): pairs now ordered by source-video brakes.
- 2026-12-14: V2 tl100 p7 grid eps 0 / 0.1 / 0.3: frozen R = red & near (invariant on the do arms); noint and GBM fooled at 0.1 / 0.3; frozen R alone flip 0.835 / 0.643 / 0.19 at 0.3 (former+ban 0.925 / 0.631 / 0.08, GBM+ban 0.658 / 0.643 / 0.51). Open: budget-table timing threshold theta 0 exceeds the budget on test at 0.3 (FA 1.12); a noise-patch rule with `!veh.any:Jun` (distractor state) is invisible to do(remove). g100 ind FA 0.16 = the same theta 0, accepted. noise_table.py + preflight.sh added.
- 2026-12-13: p7 + rule-level deletion check (0.05) + share ranking: V1g g100 frozen flip 0.940 / 0.988 / 0.09 (eps 0), 0.952 / 0.913 / 0.06 (eps 0.1), invariant on the do arms; GBM / GBM+ban flip FA ~1.0. R = veh.v:{Brake & off<0.025 & z<43}. Open: ind FA 0.16. V2 tl100 unchanged.
- 2026-12-13: language p7 (the user): centre / largest / lead removed, same-agent bound atoms (--pr_bind); also atomic deletion files (parallel-run JSONDecodeError). All V1g / V2 runs need a rerun in p7.
- 2026-12-13: describe test on 200 deletion videos: tl100 eps 0.1 frozen 0.913 / 0.926 / 0.14 and invariant (GBM+ban 1.0 / 0.91 / 0); g100 regressed to 0.915 (veh.lead stems banned) -> share criterion --pr_int_desc_frac 0.5, rerun pending.
- 2026-12-12: re-search after the ban works. V1g g100: frozen 0.993 / 0.993 / 0.01 (flip 0.972), invariant on the do arms; eps 0.1 beats every baseline. V2 tl100: frozen 1.0 at eps 0 (light rule recovered); at eps 0.1 noise-patch rules use unbanned selectors of the oncoming car (ban from only 2 pairs) -> describe-test over more deletion videos proposed.
- 2026-12-12: V2 conf_bench rho 1 / 0.9: at 0.9 rules = GBM = 1.0 (true rule Red & a_req_stop); at 1.0 the rules are fooled (oncoming-car brake, flip 0.00) and the GBM is not (1.00) -> int chain on conftl_100 next.
- 2026-12-12: prim_rules --pr_int_research (re-search after the entity ban, default True); V1g g100 frozen rerun on /storage-02 pending.
- 2026-12-12: V1g R_s 1 frozen / noint / GBM+ban / former+ban (on /storage-02; flipped test missing): do-arm test exposes the no-int binding shortcut (truck gone: recall 1.00 -> 0.00); frozen R invariant (0.85 both arms) but recall 0.82 < GBM+ban 1.00: the entity ban removes veh.any:z<43 and the lead-bound true rule was never in the pool -> re-search after the ban proposed.
- 2026-12-11: V1g full grid (R_s = P_s 1 / 0.8 / 0.6) conf_bench default runs: rules beat GBM everywhere (flip FA 0.02-0.07 vs 0.19-0.88); GBM fooled only at 1.0; at 1.0 R binds the distance literal to the truck (`veh.lead:Brake & veh.largest:out_lane`), invisible to the flipped test.
- 2026-12-11: V2 small run `sumo_conftl_t` passes all six scene criteria (oncoming Brake 1.4 s before the ego's brake, 0 / 131 cue onsets without a brake in train); full grid rho 1 / 0.9 next.
- 2026-12-11: V2 generator written (`--confound_kind tlveh`): one oncoming car, no amber, P_s / R_s dial (`--confound_ps`), noise on the cause `prim_rules --pr_tl_noise`, do-pairs on both sides (`run.py --do_target distractor|cause`); configs `sumo_conftl_{100,90,80,60}[_flip]`, `audit_conftl.json`, `trace_conftl.json`. Route-file check passes; small run `sumo_conftl_t` pending.
- 2026-12-11: V1g small runs 1-3: close / far gaps tuned (3.0-3.8 s / 5.8-7.0 s, R3 gate 50 m); run 3 passes (truck Brake before 0.97 of the brakes, far-lead brakes about 5%); full grid 60 / 80 / 100 next.

- 2026-12-11: V1 counterexample curve at eps 0.1: method flat (P 1.00, FA 0) up to eff. rho 0.992; the GBM never recovers (FA 0.66-1.51 up to eff. rho 0.956); no-int not monotone. From N 50 the method adds a weak "near junction" rule (FA 0.20 at N 100): to fix.

- 2026-12-11: V1g (graded V1, `--confound_kind vehvehg`, `--confound_ps`) written; route-level probabilities checked; small run next.

- 2026-12-11: V2 design draft (red light vs oncoming cars stopping; split signal program for counterexamples); new scene criterion 6 (no cue without an event) from the B1 / B1b lesson.

- 2026-12-11: B1 `_cs2` (it had run; I checked the wrong folders): strongest-shortcut CS 0.00 everywhere; the reference shortcut `ped.count>=1` is refuted by the data (alone tp/fp 69/501). With B1b (0.02-0.07), only E1 (0.49-0.66) and V1 (1.00) are confounded at the event level.

- 2026-12-11 (correction): the GBM+int / former results logged as "B1" are E1 (`sumo_conf2_*`, the conf_noise.sh default prefix; B1 = `sumo_confp_*`). B1 GBM+int, former and `_cs2` were never run.

- 2026-12-11: V1 complete (frozen / no-int / GBM / GBM+ban / GBM+data / former / former+ban, CS): binding passes, baselines fooled at rho 1, our ban rescues GBM and former; no-int rules fooled with noise. B1 / B1b GBM+int and former done; B1b CS after the fix only 0.02-0.07 (weakly confounded at the events). conf_noise summaries quoted form A in precise mode (fixed). Counterexample curve at eps 0 measures only the GBM (rules perfect at every N); rerun at eps 0.1.

- 2026-12-11: `--pr_counterex N` (counterexample curve) implemented; V1 curve queued.
- 2026-12-11: V1 baseline (old defaults, no int): rho 1 rules take `veh.largest:Brake` (binding shortcut, flipped FA 1.59), GBM fully fooled (flipped recall 0); rho 0.9 both perfect.
- 2026-12-11: V1 full data + do-pairs on felis (0 / 100 pairs with a brake changed); all runs queued (screen v1all). (Correction: /storage-01 is shared; the atoms are a symlink into the builder's local cache, see `atoms_share.sh`.)
- 2026-12-11: V1 small run 3: all five scene criteria pass; full generation next.
- 2026-12-11: V1 small run 2: criteria 1, 2, 4, 5 pass; half the brakes in the first 2 s; fixed (longer arms, trigger tied to the junction).
- 2026-12-11: V1 small run 1: brakes without C or D (R2 hazard stops), truck Brake before only 0.49 of the brakes; fixed (R2 off, ego tau 2, trigger on the lead car).
- 2026-12-11: V1 generator (`--confound_kind vehveh`), configs and conf_check support written; routes checked locally.
- 2026-12-11: table created; E1 / B1 / B1b filled from the earlier notes; CS rerun and GBM+int running on felis.
