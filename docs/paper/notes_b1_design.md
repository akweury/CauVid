# B1 design: same-class confounding (a crossing pedestrian causes, a sidewalk pedestrian distracts)

Status: design draft, 2026-12-10, for the user's review. Terms follow `glossary.md`.

The settings are frozen after `_hps2` (`notes_confounding_noise.md`, sec. 20e). B1 runs first with the frozen
settings, to see what breaks. Only then are generic extensions made: no B1-specific tuning.

## 1. Why B1

B1 is the case where the method is most likely to fail. In conf2 the cause (junction control, `bk:`) and the
distractor (a pedestrian) belong to different classes. In B1 both are pedestrians, which tests:

1. **The ban scope.** A no-effect verdict on the distractor bans its atom families (`ped.any:hw<`, ...). The true
   rule uses `ped.*` families too, so the atom-family scope will likely ban the true rule along with the shortcut
   (the agent-class scope is known to fail: sec. 17 toy).
2. **Class signatures in the disagreement analysis.** "pedestrian crossing in the lane" vs "a pedestrian near the
   crossing" are the same agent class, so they may be merged as synonyms and never get an intervention.
3. **Selectors.** `ped.any:crossing & ped.any:close` can be satisfied by two different pedestrians, and
   `ped.largest` may pick the distractor. This tests the need for single-variable binding (paper B).
4. Crowding and representative slots, with many pedestrian variants on both sides.

## 2. Scene (SUMO)

| element | design |
|---|---|
| map | 4-arm priority junction; the ego drives straight on the **main road**, so no stop brakes of its own |
| cause C (p = 0.5 per video) | pedestrian `pedc` crossing the ego's approach or exit arm on the crossing, timed to meet the ego (as `ped_item(kind="cross")`). The brake comes from the injected R1 rule (the driver brakes 1-2 s after seeing a pedestrian start to cross), as in the pedx scenes |
| distractor D | pedestrian `pedd` on the sidewalk next to the same crossing, 2-12 m from the junction, walking back and forth, **never crossing** (as `distractor_item`). The same class, a similar position and size: it should look like the cause until the crossing starts |
| P(D \| C), P(D \| not C) | train (rho, 1 - rho), ind (0.5, 0.5), flip (1 - rho, rho), as in conf2 (`CONF_ROLES`) |
| rho | 1.0 and 0.9 |
| perception noise eps | per video, with probability eps **the cause's boxes are deleted** (a missed detection). The driver still brakes, so the label is correct. The analogue of the missed stop sign in conf2. Applied at reading time in prim_rules (new `--pr_obj_drop pedc:<eps>`, seeded per video like `--pr_bk_noise`) |
| do-pairs | do(pedd): `__ped1` / `__ped0` arms with the distractor forced on / off, the same seed (existing `--do_from`). `--pr_int_agent pedd --pr_int_class ped` |

Expected rules:
- true: "a pedestrian starts crossing in front, and the ego is moving", e.g. `ped.any:Xing* & ego:AV-Mov`, with
  the timing of R1;
- shortcut: "a pedestrian near the crossing / in view", e.g. `ped.any:h>0.02 & near`. It fires in cause videos (the
  crossing pedestrian itself is in view) and in distractor-only videos. At rho 1 there are no distractor-only
  training videos, so the shortcut is as precise as the true rule. The flipped test has them: false alarms.

## 3. Predicted problems and the generic fixes to try (only after the frozen run)

| predicted problem | generic fix |
|---|---|
| The atom-family ban removes the true rule's `ped.*` atoms | **Rule-level scope**: no atom bans. After a no-effect verdict, drop the kept rules whose alarms change when the distractor's boxes are deleted (the perception counterfactual, already computed in entity mode) on the informative pairs. A rule that keeps firing without the distractor is kept. |
| Class signatures merge "crossing pedestrian" and "pedestrian in view" into one explanation | Signatures at the level of **what the atoms describe**: within a class, keep the stems that distinguish roles (crossing / location / motion labels). Or attribute each rule's alarms to tracks: which pedestrian makes it fire. Intervention targets then become entities / roles, not classes. |
| Rules that mix two pedestrians (`ped.any:Xing & ped.any:close`) | Single-variable binding atoms (paper B). B1 measures how often R contains such mixed rules. |

## 4. Implementation steps

1. `traffic.py`: `--confound_kind pedped`. The cause is `pedc` crossing, drawn with p 0.5. The distractor is `pedd`
   (as `distractor_item`, id `pedd`). The ego on the main road of a priority junction. `confound_do` controls `pedd`
   only.
2. `run.py`: the args and the per-video confound record (cause, distractor); `do_one` unchanged apart from the ids.
3. `prim_rules.py`: `--pr_obj_drop <tube suffix>:<eps>` (perception noise on an agent).
4. Configs: `sumo_confp_{100,90}[_flip]`, a `conf_bench.sh` prefix (`PREFIX=sumo_confp_`), the do dataset
   `sumo_confp_100_do`, reference rules `configs/hyp/audit_confp.json` (true / shortcut, as above).
5. A host-side check (as `conf_check.py`): `pedc` triggers the brakes, and `pedd` is in view before them.
6. The frozen run: the same flags as `_hps2` (entity, on request, k 2, hp select, F0.5).

## 5. Questions for the user

1. The cause's brake: the injected R1 rule (as in pedx), or SUMO's own yielding at crossings? R1 gives a clean,
   known timing.
2. The ego only on the main road (no stop brakes), or also on the side road (then stop brakes form a second cause:
   that would be B4 already)?
3. Noise: delete the cause's boxes for a whole video (eps per video), or per frame (flicker)?

## 6. Decisions and implementation (2026-12-10)

The user chose the recommended answers:
- the cause's brake = the injected R1;
- the ego only on the main road;
- noise = the cause's boxes deleted for a whole video, with probability eps.

Code:
- `traffic.py`: `confound_kind` "pedped".
  - All junctions are priority (`scenario.CONTROLS = {"priority": 1}`), and the ego drives straight on the main road.
  - The cause is drawn with p 0.5, and `pedc` = `ped_item(kind="cross", pid="pedc")` is drawn either way, so the
    arms of a do-pair share the draws.
  - The distractor is `distractor_item(..., "pedd")`. `confound_do` controls only `pedd`.
  - The confound record has `"kind"`.
  - Local route-file smoke test (no SUMO): the cause and the ego route are identical across the do arms; the
    distractor follows `confound_do`.
- `run.py`: `--confound_kind {stop, pedped}`, passed to `set_scene` in gen / do / why / cut.
- `prim_rules.py`: `--pr_obj_drop suffix:eps[,...]`. Per video (the do-pair source's draw), with probability eps
  every box of the tubes `-suffix` is deleted at reading time (`_video_rows`). The labels and brakes are untouched.
  The search cache key includes the bits, so it stays correct.
- Configs: `exp_config/sumo_confp_{100,90}[_flip].json`; `configs/hyp/trace_confp.json` (trace + hypotheses);
  `configs/hyp/audit_confp.json` (references).
- Scripts:
  - `conf_bench.sh`: `GEN_FLAGS` (passed to sumo_gen);
  - `conf_noise.sh`: `NOISE_ARG` (default `--pr_bk_noise `; B1: `--pr_obj_drop pedc:`);
  - `conf_check.py`: distractor / cause ids as args 3 / 4.

Run order (server):
1. Generate + datasets + baseline:
   `GEN_FLAGS="--confound_kind pedped" PREFIX=sumo_confp_ RHOS="100 90" GPUS="5 6" bash scripts/conf_bench.sh`
2. Check: `python3 scripts/conf_check.py /storage-01/ml-jsha/CauVid_Data/synthetic/sumo_confp_100 400 pedd pedc`.
   Does `pedc` trigger the brakes, and is `pedd` in view before them?
3. do-pairs: `--sumo_gen -- --name sumo_confp_100_do --do_from sumo_confp_100 --do_split_file
   <output>/sumo_confp_100/step_dataset_output/atoms/split.json`
4. The frozen run: `_hps2` flags + `--pr_int sumo_confp_100_do --pr_int_agent pedd --pr_int_class ped`,
   `NOISE_ARG="--pr_obj_drop pedc:"`, `NOISES="0 0.1 0.3"`, `PREFIX=sumo_confp_`.

## 7. Baseline results (2026-12-10; `sumo_confp_{100,90}/sync/20261210-1753xx_conf_bench`)

The data is fine. conf_check on 400 videos:
- train cause videos: 69 brakes in 155;
- the cause box is in view before 0.97 of the brakes, the distractor box before 0.68;
- no brake without the cause.

The baseline prim_rules run used the old defaults (not the frozen flags: no precise R, no interventions). Test @0.25,
P / R / FA/min:

| exp | R + T | GBM (val threshold) |
|---|---|---|
| confp_100 ind | 0.751 / 0.984 / 0.18 | 0.925 / 0.922 / 0.04 |
| confp_100 flip | 0.662 / 0.979 / 0.28 | 0.874 / 0.911 / 0.08 |
| confp_90 ind | 0.638 / 0.984 / 0.30 | 0.933 / 0.961 / 0.04 |
| confp_90 flip | 0.587 / 0.974 / 0.40 | 0.940 / 0.914 / 0.03 |

Findings:
1. **The GBM is not fooled.** Flipped FA/min is 0.03-0.08, and distractor-only videos cause almost no alarms. The
   crossing pedestrian has its own cue (crossing labels, lateral motion), and only about 45% of the cause videos
   contain a brake (the clip often misses the crossing). So "a pedestrian in view / near the junction" is clearly
   *less* precise than "a pedestrian starts crossing" already in the observational train data. **B1 as built is not
   a hard confounding case at the event level.** The distractor is confounded with the cause's presence in the
   video, not with the brake's timing.
2. **Brakes have three causes, not one:**
   - R1, 78-81 test onsets;
   - "pedestrian ahead (no R1)", 30-36: SUMO's own braking for the bold pedestrian in the ego's path;
   - "approach", about 20-30.

   The bold pedestrian makes SUMO brake as well.
3. **The rules are much worse than the GBM** (precision 0.59-0.75 vs 0.87-0.94; R has 13-20 rules). Reasons:
   - the R1 cue is split over three labels (`xing`, `XingFmLft`, `XingFmRht`), with no common family `Xing*`;
   - rules mix two pedestrians: `ped.any:...` & `ped.largest:...` (binding, paper B);
   - three causes.

   This is a real weakness in same-class multi-pedestrian scenes. The reference atoms `ped.any:Xing*` do not exist:
   fix the refs to `xing` / `XingFmLft` / `XingFmRht`.

Options:
- (a) Run the frozen setting anyway (precise R may clean R). It shows how the method handles a multi-cause,
  same-class scene, but not shortcut removal.
- (b) Redesign B1 so that the distractor is confounded with the event's **timing**: e.g. the sidewalk pedestrian
  steps to the curb / waits (Wait2X) or starts walking at the moment the crossing begins. Make the cause cleaner: a
  normal pedestrian whose crossing starts in view (no SUMO yielding), or SUMO yielding as the only mechanism.

## 8. Reference rules fixed (2026-12-10)

The vocabulary has no `Xing*` family. `xing` is the **location** label "on the crossing", which every crossing
pedestrian gets; `XingFmLft` / `XingFmRht` are the crossing actions (`labels.ped_labels`). The refs and hypotheses
now use `ped.any:xing@[...] & ego:AV-Mov`, plus the two action variants.

## 9. B1b design: the distractor confounded with the brake's *timing* (`confound_kind "pedwait"`)

Why: in B1 the distractor is only confounded with the cause's *presence* in the video. A rule that times the alarm
(the crossing) already beats "a pedestrian in view", and the GBM is not fooled. B1b makes the distractor do
something salient **at the same moment** as the cause, without causing anything.

**The distractor: a polite pedestrian who waits at the curb.**
- `pedd` walks along the sidewalk of the ego's approach arm towards the crossing. It reaches the walking area (the
  corner) 1-4 s before the ego reaches the stop line.
- It is a normal person type: on the main road the crossing has no priority, so it **waits** (label `Wait2X`) while
  the ego approaches, and crosses only behind the ego. Behind the ego it is out of the front camera, so it never
  triggers R1.
- Its salient, timed cue is "a pedestrian waiting at the crossing" in the 1-4 s before the junction. That is the same
  window as the cause's crossing start (3-6 s before), and it is a plausible shortcut: drivers do slow for waiting
  pedestrians. Here they never do.
- The cause stays `pedc` (bold, already crossing 3-6 s before the ego arrives: R1, plus SUMO braking for it, both
  caused by the same entity).
- rho, roles and do-pairs are as in B1. `confound_do` forces `pedd` on / off, with the same draws in both arms.

Expected:
- true: `ped.any:xing (or XingFm*) & ego:AV-Mov`;
- shortcut: `ped.any:Wait2X@[0-20) & ego:AV-Mov` (& near).

At rho 1 every train brake has a waiting pedestrian in the same window, so the shortcut is as precise as the cause.
On the flipped test the waiting-only videos give false alarms.

**Risks to check on a small run (200 videos) before the full run:**
1. The distractor must wait, not cross in front of the ego. If it reaches the corner too early (the ego still far
   away), it crosses in front and triggers R1 itself. Check: no brakes in distractor-only videos.
2. `Wait2X` must be in view in the 2 s before the brakes of cause+distractor videos (the timing confounding). Check:
   conf_check's distractor-box share, plus a new column: distractor `Wait2X` in [o-2 s, o-0.5 s].
3. The cause's brakes are as in B1 (about 45% of the cause videos, the cause box before 0.97 of the brakes).

## 10. B1b implementation (2026-12-10)

- `traffic.py`: `confound_kind "pedwait"`.
  - The scene, cause and ego are as in B1 (priority junctions, the ego on the main road, `pedc_item`).
  - The distractor is `waiter_item(pid="pedd")`: on the sidewalk of the ego's approach edge, 5-10 m before the
    corner, walking to the other side over the approach arm's crossing. It reaches the corner `pedwait_t` = 1-4 s
    before the ego reaches the stop line. It is a normal (yielding) person type.
  - It is drawn either way, so the do arms share the draws. Local route smoke test is OK.
- `run.py`: `--confound_kind pedwait`.
- Configs: `exp_config/sumo_confpw_{100,90}[_flip].json`, `configs/hyp/trace_confpw.json` (+ the shortcut H6 "a
  waiting pedestrian & moving", H7 "cause OR waiting"), `configs/hyp/audit_confpw.json`.
- `conf_check.py`: a new column, "distractor Wait2X in [o-2 s, o-0.5 s]" (the timing confounding).

Small-run acceptance criteria (scene only, not the method):
1. distractor-only videos (train False/True at rho 0.9, flip False/True): 0 brakes;
2. cause + distractor videos: distractor Wait2X before most brakes (target >= 0.6);
3. cause brakes as in B1 (about 45% of the cause videos, cause box >= 0.9).

### 10a. B1b small run 1 (`sumo_confpw_t`, 300 videos, rho 0.9, `pedwait_t` 1-4 s)

- Criteria 1 and 3 pass. Distractor-only videos have 0 brakes. The cause gives 43 brakes in 111 videos, with the
  cause box before 0.98 of them.
- **Criterion 2 fails.** Distractor `Wait2X` is in [o-2 s, o-0.5 s] for only 0.02 of the brakes. In that window the
  distractor is walking (`MovAway` 0.69) or not in view (0.27). Its first `Wait2X` comes a median 3.2 s *after* the
  brake, and in 31 of 43 brakes it never waits at all (it reaches the corner after the ego has passed, so it just
  crosses).
- It reaches the corner about 3 s later than planned: the walking speed is below 1.3 m/s, and stepping onto the
  walking area takes time.
- Change (scene parameter only): `pedwait_t` = 4.5-7.5 s before the ego reaches the stop line. Re-check all three
  criteria, especially criterion 1: arriving earlier risks the distractor crossing in front of a still-distant ego
  and triggering R1 itself.

### 10b. B1b small run 2 (`pedwait_t` 4.5-7.5 s)

- Distractor-only videos: 0 brakes (ok).
- Wait2X before the brakes 0.12 (target >= 0.6). First Wait2X median +0.5 s after the brake, range -5.8..+5.3 s;
  in 30 of 48 brakes it never waits.
- A schedule cannot hit the window: the ego's arrival varies (speed; it brakes for the cause).

Change: the distractor comes earlier (`pedwait_t` 6-10 s) with a wary person type, `ped_wary` (`jmTimegapMinor 20`,
`impatience 0`), so that it waits at the corner until the ego has passed. Not sure SUMO applies `jmTimegapMinor` to
persons. If not, it crosses in front of the distant ego and triggers R1, which criterion 1 shows.

### 10c. B1b small run 3 (`ped_wary`, `pedwait_t` 6-10 s, 5-10 m walk)

- Distractor-only videos: 0 brakes. The wary type works: the distractor does not cross in front.
- Wait2X before the brakes 0.21; first Wait2X median -0.2 s; 24 of 47 brakes have no Wait2X. In the window the
  distractor is mostly still walking to the corner (`MovAway` 0.68).
- Change (run 4): it starts 0.5-1.5 m from the corner, arriving 5-8 s before the ego reaches the stop line but
  not earlier than 1 s after the ego departs (with no vehicle on the road it would cross at once). Then it waits
  until the ego has passed, so Wait2X should cover the whole brake window.

### 10d. B1b small run 4 (start "0.5-1.5 m from the corner"): still 0.20

- In the window the distractor is still walking (`MovAway` 0.58); first Wait2X median -1.3 s; 25 of 46 brakes have
  no Wait2X.
- Diagnosis: its start was computed from the spec's arm length minus 20 m (as `ped_item` does). The built edge is
  longer, so it really started about 10 m before the corner.
- Fix: `traffic.with_edge_lengths(spec, net_file)` reads the real edge lengths from the net file (cached). It is
  passed at all four `write_routes` call sites (gen / cf / do / why). Only the B1b distractor uses it; `pedc` is
  unchanged, so B1 and its do-pairs stay as generated. Local test with a fake net is OK.

### 10e. B1b small run 5 (real edge lengths): all criteria pass (2026-12-10)

| criterion | result |
|---|---|
| 1. distractor-only videos without brakes | 0 brakes (train 11, ind 10, flip 8 videos) |
| 2. distractor Wait2X in [o-2 s, o-0.5 s] | **0.80** (train cause + distractor); window labels Wait2X 0.68, no box 0.13, MovAway 0.10; first Wait2X median **-2.7 s** before the brake; only 1 of 46 brakes without it |
| 3. cause brakes | 46 brakes in 111 videos, cause box before 0.96; R1 lift 38.5, p 0.90, lag median 1.6 s |

B1b is now a timing-confounded, same-class benchmark. At rho 1 a waiting pedestrian is in view, in the same window,
before 80% of the brakes. Next:
1. full generation (`conf_bench.sh`, `GEN_FLAGS="--confound_kind pedwait"`, `PREFIX=sumo_confpw_`);
2. conf_check;
3. do-pairs `sumo_confpw_100_do`;
4. the frozen run (`--pr_int_agent pedd --pr_int_class ped`, refs `audit_confpw.json`, hyps `trace_confpw.json`).

## 11. do-pairs of B1: the arms differed by more than the distractor (2026-12-10)

`sumo_confp_100_do` (200 pairs) vs `sumo_conf2_100_do`:

| | conf2 | B1 |
|---|---|---|
| ego deviation between the arms, median / max | 14.6 / 71 m | 19.6 / 137 m |
| pairs with a brake | 100 | 44 |
| **brake count changed** | **0** | **13 (30%), both directions (0->1, 1->0, 1->2)** |

- Why: an extra person shifts the random-number streams. In SUMO these are the ego's dawdling (`sigma`, drawn every
  step), its speed factor (`speedDev`, drawn at insertion) and the pedestrians' speeds. In the rule engine, R1's
  draws come from one shared rng.
- conf2 is immune: the stop brake happens whatever the timing. B1's R1 brake depends on when the ego meets the
  crossing pedestrian.
- Consequence: the entity verdict ("no brake changed in the informative pairs") would wrongly call the distractor a
  cause. These do-pairs must not be used.

Fix (code), only for `confound_kind` pedped / pedwait:
- the ego's vType gets `sigma="0" speedDev="0"`; the values are still drawn, so the Python rng sequence is unchanged;
- `ped_bold` (the cause) gets `speedDev="0"`;
- `RuleEngine(keyed=True)`: the R1 / R3 draws come from `random.Random(f"{key_seed}|{key}")` per trigger key.
  `key_seed` is a hash of the engine rng's state, which does not consume it.

The source datasets (B1, generated with a stochastic ego) stay; only the arms of a do-pair must agree with each
other. Regenerate `sumo_confp_100_do` and re-check (target: about 0 brake-count changes, as conf2).

Regenerated `sumo_confp_100_do` (deterministic ego, keyed R1):
- brake count changed **0 of 40** pairs with a brake (before: 13 of 44);
- ego deviation median 0, p90 0;
- 19 pairs still deviate (max 110 m), all of them cause videos: pedestrian-pedestrian interaction near the
  crossing. They do not change the brake count.

The do-pairs are usable. For comparison, conf2's arms deviate in 199 of 200 pairs (median 14.6 m) without any
brake change.

## 12. B1b baseline (old defaults, no interventions; `sumo_confpw_{100,90}/sync/20261210-1942/1949_conf_bench`)

Test @0.25, P / R / FA/min:

| exp | R + T | GBM (val thr.) | GBM @0.5 |
|---|---|---|---|
| confpw_100 ind | 0.911 / 0.946 / 0.05 | 0.981 / 0.791 / 0.01 | 0.641 / 0.938 / 0.32 |
| confpw_100 flip | 0.861 / 0.925 / 0.08 | 1.000 / 0.754 / 0.00 | 0.504 / 0.955 / **0.54** |
| confpw_90 ind | 0.710 / 0.940 / 0.23 | 0.733 / 0.955 / 0.21 | |
| confpw_90 flip | 0.698 / 0.957 / 0.23 | 0.618 / 0.971 / 0.33 | |

- Brake causes (test): R1 75-88, pedestrian ahead (SUMO yielding to `pedc`) about 30, approach 8-21.
- The rule learner finds the cause. R's best rules use `ped.any:xing` (on the crossing): e.g. `ego:speed>0.05 &
  [5.1 xing@[0-20) + ...]`, val P 0.99, 92 onsets; `hw<5.2 & >= 2 of {xing ...}`, 0.84, 98.
- **R also carries shortcut-like residual rules** whose precision collapses on the flipped split:
  - `!ped.any:Mov* & ped.any:tau<3@[0-5) & v_obj<-0.037`, P 0.42 (ind) -> 0.13 (flip): a pedestrian not moving =
    the waiting distractor;
  - `near & ped.largest:left_of_me & ttc<...`, 0.47 -> 0.40.

  Rules mentioning `Wait2X` appear in the reports (8-13 lines).
- The GBM shows the shortcut at looser budgets: at 0.5 its flipped FA/min is 0.54 vs 0.32 independent.
- So B1b does confound, mildly at rho 1. The frozen run (precise R + entity interventions on `pedd`) should remove
  the shortcut residuals. Pending: conf_check, do-pairs (+ brake-count check), the frozen run.

## 13. B1b do-pairs: the distractor caused extra brakes (2026-12-10)

- Full B1b data, conf_check (400 videos): distractor-only videos 0 brakes; distractor Wait2X before **0.78** of
  the brakes (first Wait2X median -2.9 s); the cause box before 0.93 of them. The scene is as designed.
- `sumo_confpw_100_do`: 18 of 200 pairs deviate (max 35 m). But **7 of 39 pairs with a brake changed the brake
  count, almost all 2 (with the distractor) vs 1 (without)**. That is a real effect of the distractor:
  - the cause, crossing the *approach* arm, sometimes made SUMO stop the ego before the approach crossing;
  - with the ego stopped, the waiting distractor saw no approaching vehicle and crossed in front of it;
  - R1 then fired a second time.

  This breaks the design (the distractor never causes a brake), and the entity verdict would rightly call it a cause.
- Fix (scene): in pedwait the cause crosses only the **exit** arm. If the ego stops for it, the ego has already
  passed the distractor's crossing. The arm draw is kept, so the rng sequence is unchanged; B1 is unchanged.
  Local route test: `pedc` always on the ego's exit arm.
- B1b must be regenerated (data + do-pairs), then conf_check and the do-pair brake check again.

## 14. B1 frozen run (option a; `sumo_confp_{100,90}/sync/20261210-2047xx_conf_noise_frozen`)

Frozen flags, regenerated do-pairs (`sumo_confp_100_do`, deterministic ego). Flipped @0.25, P / R / FA/min:

| rho / eps | R + T frozen | GBM (val thr.) | baseline R + T (old defaults, sec. 7) | hp |
|---|---|---|---|---|
| 1 / 0 | **0.939 / 0.849 / 0.03** | 0.874 / 0.911 / 0.08 | 0.662 / 0.979 / 0.28 | 0.9 |
| 1 / 0.1 | **0.973 / 0.719 / 0.01** | 0.713 / 0.795 / 0.19 | | 0.9 |
| 1 / 0.3 | **0.957 / 0.610 / 0.02** | 0.630 / 0.692 / 0.23 | | 0.9 |
| 0.9 / 0 | 0.776 / 0.848 / 0.14 | **0.940 / 0.914 / 0.03** | 0.587 / 0.974 / 0.40 | 0.9 |
| 0.9 / 0.1 | 0.854 / 0.728 / 0.07 | 0.854 / 0.808 / 0.09 | | 0.9 |
| 0.9 / 0.3 | **0.817 / 0.623 / 0.08** | 0.661 / 0.709 / 0.22 | | 0.85 |

- **R is now short and readable and starts with the true rule**, e.g. `ped.any:xing@[0-20) & !ego:AV-Stop` (val P
  1.00, 120 onsets) or `ped.any:xing@[0-5) & ego:AV-Mov`. The baseline had 13-20 messy rules.
- The intervention was requested in every setting (do(ped), 2 pairs). The verdict was no cause, banning 2076 atoms
  in the atom-family scope. **The true rule survived the ban**: deleting `pedd` never changes `ped.any:xing` (the
  distractor never stands on the crossing), so the crossing atoms are not "described" by it. The feared
  same-class failure of the family scope did not occur here, because the cause and the distractor differ in *which*
  atoms describe them.
- Precision is much higher than the GBM's in 5 of 6 settings (flipped FA/min 0.01-0.08 vs 0.08-0.23); recall is
  lower (about 0.06-0.09). This is the precision-first trade-off; the R1 / yielding / approach causes are not all
  covered.
- Exception: rho 0.9, eps 0. R + T 0.776 / 0.848 / 0.14 vs GBM 0.940 / 0.914 / 0.03. R contains
  `ped.any:Mov@[0-20) & a_req_stop<16` (val P 0.90, 126 onsets): "any pedestrian walking". To check: which
  pedestrian it fires on in the flipped false alarms.
- Note: B1 was predicted to be observationally separable, yet the analysis requested interventions in most pairs
  (79 of 90). It is conservative here (cost: 2 pairs).

## 15. B1b regenerated (cause on the exit arm), baseline (`sumo_confpw_{100,90}/sync/20261210-2037/2040_conf_bench`)

Old defaults, no interventions. Test @0.25, P / R / FA/min:

| exp | R + T | GBM (val thr.) |
|---|---|---|
| confpw_100 ind | 0.781 / 0.946 / 0.16 | 0.970 / 0.961 / 0.02 |
| confpw_100 flip | 0.819 / 0.906 / 0.14 | 0.993 / 0.912 / 0.00 |
| confpw_90 ind | 0.977 / 0.961 / 0.01 | 0.686 / 0.992 / 0.27 |
| confpw_90 flip | 0.987 / 0.944 / 0.01 | 0.766 / 0.994 / 0.22 |

- Brake causes (flipped test): R1 108-109, pedestrian ahead 34-37, approach 15.
- R has 4 rules, built on `ped.any:xing` / `XingFmRht`. At rho 1 the first one is a weighted rule with flipped frame P
  0.62.
- The pattern is inconsistent: rules weak / GBM strong at rho 1, the reverse at rho 0.9. No clear shortcut signal in
  the baseline alone. Wait for conf_check, the do-pair brake check and the frozen run before reading more into it.

## 16. B1b frozen run: the shortcut is removed without any tuning (`sumo_confpw_{100,90}/sync/20261210-213906_conf_noise_frozen`)

Frozen flags; do-pairs `sumo_confpw_100_do` (2 of 46 pairs with a brake change their count). Flipped @0.25,
P / R / FA/min:

| rho / eps | R + T frozen | GBM (val thr., no do-pairs) | R |
|---|---|---|---|
| 1 / 0 | 1.000 / 0.899 / 0.00 | 0.993 / 0.912 / 0.00 | `XingFmRht@[0-20) & bk:ped_priority`; `xing@[0-20) & dist_junction<34` |
| 1 / 0.1 | **1.000 / 0.799 / 0.00** | 0.674 / 0.805 / **0.27** | `xing@[0-5)` (+1 small rule) |
| 1 / 0.3 | 1.000 / 0.629 / 0.00 | 0.990 / 0.629 / 0.00 | `xing@[0-5)` |
| 0.9 / 0 | **0.966 / 0.887 / 0.02** | 0.766 / 0.994 / **0.22** | `xing & near`, `xing & moving`, +1 tiny |
| 0.9 / 0.1 | **1.000 / 0.750 / 0.00** | 0.907 / 0.812 / 0.06 | `xing & near`, `xing & moving` |
| 0.9 / 0.3 | 0.980 / 0.613 / 0.01 | 0.983 / 0.656 / 0.01 | `xing@[5-10)`, `xing & moving` |

- **R is 1-3 rules, all "a pedestrian on the crossing"; no `Wait2X` rule in any setting.** Every setting requested
  do(ped). The 2 informative pairs had unchanged brakes, so the verdict was no cause, and the distractor's atom
  families were banned.
- **Flipped FA/min <= 0.02 everywhere.** The GBM is fooled in 2 of 6 settings (FA/min 0.22-0.27) and ties in the
  others. Recall: equal or slightly lower (-0.0 to -0.06; -0.11 at rho 0.9 eps 0 vs the GBM's 0.994 at FA 0.22).
- **This is the first new environment passed with the frozen settings, no tuning.** It is same-class confounding,
  with the distractor timed to the brake (Wait2X before 92% of the brakes).
- Caveats:
  1. The GBM did not get the do-pairs (a fair baseline with the same interventions is still to do).
  2. It is not yet shown that the interventions, and not precise R alone, removed the shortcut: run the ablation
     without `--pr_int` (tag `_noint`).
  3. The scene took 5 design iterations (timing, wary type, edge lengths, deterministic ego, exit-arm cause). They
     are scene fixes judged by scene statistics only, never by the method's results.

## 17. B1b ablation without interventions (`sumo_confpw_{100,90}/sync/20261211-0947xx_conf_noise_noint`)

The frozen flags without `--pr_int` (precise R, hp select, audit on). Flipped @0.25, P / R / FA/min:

| rho / eps | no interventions | frozen (2 do-pairs) | GBM |
|---|---|---|---|
| 1 / 0 | 1.000 / 0.478 / 0.00 | **1.000 / 0.899 / 0.00** | 0.993 / 0.912 / 0.00 |
| 1 / 0.1 | 0.484 / 0.780 / **0.56** | **1.000 / 0.799 / 0.00** | 0.674 / 0.805 / 0.27 |
| 1 / 0.3 | 0.602 / 0.648 / **0.29** | **1.000 / 0.629 / 0.00** | 0.990 / 0.629 / 0.00 |
| 0.9 / 0 | 1.000 / 0.819 / 0.00 | 0.966 / 0.887 / 0.02 | 0.766 / 0.994 / 0.22 |
| 0.9 / 0.1 | 0.800 / 0.775 / **0.13** | **1.000 / 0.750 / 0.00** | 0.907 / 0.812 / 0.06 |
| 0.9 / 0.3 | 0.711 / 0.569 / **0.16** | **0.980 / 0.613 / 0.01** | 0.983 / 0.656 / 0.01 |

- **The interventions are what removes the shortcut.** Without them, R carries the distractor's rules in 5 of 6
  settings: `ped.largest:Wait2X@[20-40) & ped.any:z<50 & !MovTow` (val P 0.94, 101 onsets), and several
  `... & !ped.any:Mov*` rules (= a pedestrian standing still: the waiting distractor). Flipped FA/min rises to
  0.13-0.56. With 2 do-pairs: 0.00-0.02.
- The audit (step 2) requested do(ped) in every no-intervention run too (9-51 pairs). The diagnosis was right.
- **Correction of `notes_experiments_plan.md` sec. 6:** CS = 0 for B1b came from the hand-written shortcut refs
  (`Wait2X & moving`, `pedestrian in view & moving`), which are imprecise alone. Conjunctions with timing / geometry
  atoms are precise (0.94). B1b *is* confounded at the event level, just not by the simple refs. The
  "strongest shortcut" CS (search over all atoms except the cause's) is therefore necessary, not optional.
