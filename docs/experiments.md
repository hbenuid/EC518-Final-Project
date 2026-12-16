# Experiments

What runs on the arm, what gets measured, and how each result maps to the proposal's questions (Q1–Q4) and hypotheses
(H1–H3). The hypotheses:

- **H1.** Most of the sim-to-real gap comes from the drives, after the encoders.
- **H2.** The delta action model and actuator reality shaping both reduce the gap more than domain randomization
  alone.
- **H3.** A delta action model trained on OptiTrack data closes much more of the gap than one trained on encoder data.
  Not tested directly since Dec 8: the encoder-fitted model (M2) was dropped, because the encoders follow the sim within
  about 1–2° while OptiTrack sees the shoulder and elbow 5–6° off (`PLAN.md` D11). That agreement is H3's premise, and
  the report states it as such.

Scope as of the re-plan (`PLAN.md`): **base_yaw** works now. **shoulder_pitch and elbow_pitch** are expected by about
Dec 1. Reaching is therefore a **3-DOF position reach** (yaw + two pitches), and every method is also scored on single
joints, so a result exists even if the shoulder or elbow is late. Since Nov 17 the wrist and gripper are drivable in
sim too. Driving them on the arm is a *Could* in `PLAN.md`'s priority order. The protocols below are written for the
three DRIVEN joints, and the single-joint ones apply to a wrist joint as they stand.

## Definitions

For a joint *j* and a trial with commanded targets *u(t)*:

- `q_sim(t)`: the joint angle when *u(t)* is replayed open-loop through the simulator's actuator model (`docs/sim.md`).
- `q_enc(t)`: the encoder angle, `counts / (16384 · reduction) · 2π`, minus the session's zero.
- `q_mocap(t)`: the joint angle from OptiTrack, the relative rotation of the child rigid body about the joint axis
  fitted in that session (`docs/mocap.md`).

Gap decomposition, per joint, per trial:

| quantity | meaning |
|---|---|
| `e_total = q_mocap − q_sim` | the sim-to-real gap |
| `e_motor = q_enc − q_sim` | the part the motor side shows: driver tracking, motor dynamics |
| `e_drive = q_mocap − q_enc` | the part only ground truth sees: backlash, belt stretch, compliance |

Each trial is summarized by the RMS of each over time. Step responses also get the steady-state error and settling
time. Reversals also get the hysteresis width.

**H1 holds for joint *j*** if `RMS(e_drive) > RMS(e_motor)`. Report it per joint and per drive type (cycloidal vs
belt).

## E0: bench bring-up (no science, all prerequisites)

1. Read each driver's firmware version (0x40). V1.0.9 is needed for auto-report (0x01), current readback (0x38) and
   the heartbeat (0x98), as listed in `docs/hardware.md`. Then map CAN id → joint: move each motor a small step from
   the CLI and see which joint turns.
2. Confirm each `reduction`. Command N motor turns, then measure the joint with OptiTrack or a protractor.
3. Confirm the **sign** of each axis against the URDF (positive motion in the viewer = positive on the arm).
4. Measure the CAN round-trip time and the achievable encoder polling rate for 1 and 3 motors.
4b. **Stream 0xF5 targets at 50 Hz** (one joint, slowly first) and log the encoder. The sim assumes the driver
   re-plans its trapezoid from its current speed on every new target and decelerates to stop on it. Streaming the
   reference's next value then lags by up to ~6° at 60 °/s, and a policy has to lead its targets (`docs/sim.md`,
   "Environments"). If the driver instead keeps its speed between targets, or stops first, change
   `components.RampCommands` to match before trusting any sim-to-real number.
5. **Where the arm may go.** Since Dec 7 (the user's call) the joints keep the dashboard's saved Min / Max, speed and
   ramp, and no separate safe box: inside those limits the arm can still reach the table and itself (the shoulder at
   its Max with the elbow out puts the wrist 7 cm below the table top), so every run is checked pose by pose in sim
   instead (`simgap.record.safety`): inside the URDF's range for a trial, held with 20 % of each motor's torque to
   spare (`simgap.sim.actuator.holdable`), every part 5 cm off the table and 1 cm from every part it can reach, with
   each moving joint 10° either side, the measured gap between the real arm and the model. The reach's targets
   (E2) are drawn where that check passes.
6. Write the MKS driver settings in use (work mode, current, the driver's own position-loop settings if exposed) into
   `docs/hardware.md`. They are part of the "real" being matched. The sim's torque caps assume the 48 mm motors
   (base_yaw, shoulder) at **2000 mA** working current, their 17HS19-2004S1 rating: check the motor labels, set it,
   and update `src/simgap/sim/constants.py` if either differs.

## E1: single-joint gap (Q1, Q2, H1)

One joint moves while the others are held, for each assembled joint. Every move keeps the dashboard's saved speed
(15 °/s) and ramp (acc 1: 78 °/s² at base_yaw, 22 at the shoulder, 21 at the elbow), the user's call Dec 7, so the
command set was re-cut for it that day, before anything was recorded (`configs/e1.toml`).

Command set (the train/test split is fixed in config **before** recording):

| trajectory | params | split |
|---|---|---|
| Steps | ±2°, ±5°, ±20° from 3 start angles, both directions (reversals expose backlash), each held 1.5 s after its move ends | train, except one start angle held out for test |
| Test sinusoid | 10° amplitude, 6 s period, 30 s (5 cycles), 5 runs | **test** |
| Sinusoids | 2–15° amplitude, 3–8 s period, a grid that excludes the test pair, within 90 % of the joint's speed and ramp | train |
| Chirp | 0.1–1 Hz, its amplitude shrinking to stay within 90 % of the joint's speed and ramp | train |

[3]'s test sinusoid (20°, 2.5 s, 8 cycles) needs 126 °/s², more than any of the three ramps gives, so the test
sinusoid is this project's and the single-joint numbers do not sit next to [3]'s table. [3] has no step experiment
either: the steps are this project's, added because reversals separate backlash from lag.

Five repeats each. The shoulder runs at two loads, unloaded (the arm folded) and loaded (stretched within the safe
box), because the gap there is expected to depend on gravity.

**All three joints at once** (the user's call, Dec 7): base_yaw, the shoulder and the elbow together, the wrist at its
preset, for the 3-DOF reach's delta models, where the joints load each other. Per seed, 12 random poses in a box
reached all at once and held ("hops"), then 60 s of a smooth random path per joint streamed at 50 Hz ("wander"),
each twice; seed 5 is test. The whole box, and 10° past it, is checked in sim first, so any path inside it is safe
whatever each joint's timing. About 22 min.

**Every joint at once** (the user's call, Dec 7): the same with forearm_roll, wrist_pitch and wrist_roll free too, at
the dashboard's 30 °/s and ramp, in a box that keeps base_yaw within ±45°, the shoulder −100..−65°, the elbow
−10..40°, forearm_roll ±60°, wrist_pitch −60..20° and wrist_roll ±70°. Three choices: hops only (`every-hops`), wander
only (`every-wander`), or both (`every`, about 21 min). Six joints are too many for a grid, so the box is checked at
every corner and 1500 seeded random poses, 10° past each side. The gripper's gap to the forearm is measured on the
meshes' surfaces (`simgap.sim.clearance`): 11–14 mm over the wrist's range, under 1 cm only with wrist_roll at +100°
or more, hence its ±70°.

Outputs: the `e_total` / `e_motor` / `e_drive` table per joint and trajectory, and plots of `q_sim`, `q_enc` and
`q_mocap` overlaid. `q_sim` comes from the recording alone (`simgap.record.replay`, `docs/data.md`).

**Gap split on Lab 1's training runs** (Dec 16, `uv run python -m simgap.analysis.report --only gap`, the report's
Table III). E1 itself was not run after Dec 8 (D11), so the split is taken on the delta model's clips: the DR policy's
30 training runs of `data/2026-12-08_e2`, 35 min, five joints (wrist_roll left out, its drive slipped). `q_sim` is the
clips' replay of the commands. Per joint, mean and RMS in URDF degrees:

| joint | e_motor mean / RMS | e_drive mean / RMS | e_drive about each run's mean | e_drive 5-95 % | e_total RMS |
|---|---|---|---|---|---|
| base_yaw | +0.0 / 0.6 | +0.3 / 0.9 | 0.8 | -0.9 .. 1.6 | 1.1 |
| shoulder_pitch | +0.1 / 1.5 | +5.6 / 5.8 | 1.2 | 3.7 .. 7.5 | 6.0 |
| elbow_pitch | 0.0 / 2.1 | +5.4 / 5.9 | 2.3 | 0.1 .. 7.9 | 6.2 |
| forearm_roll | 0.0 / 1.4 | +0.4 / 2.1 | 1.9 | -2.4 .. 4.4 | 2.4 |
| wrist_pitch | 0.0 / 1.1 | +0.4 / 1.2 | 1.1 | -1.4 .. 2.0 | 1.6 |

H1 (offset included) holds on all five joints, by a wide margin only at the shoulder and elbow. Their e_drive is mostly
an offset that changes little within a run, but it depends on the pose: the shoulder's correlates 0.77 with its own
angle. The encoders' mean is under 0.1° on every joint, so they hold none of the offset: H3's premise.

## E2: closing the gap (Q3, Q4, H2, H3)

The comparison runs on one task, the **6-joint pose reach** (`ArmReachPose`: the tip to a target position and
orientation, the gripper held). The user decided this on Dec 8 (`PLAN.md` D11). Each policy runs on the arm through a
live policy loop (D12).

| # | method | needs real data? |
|---|---|---|
| M0 | nominal policy / nominal joint controller (driver's own position mode) | no |
| M1 | domain randomization | no |
| ~~M2~~ | ~~M1 + delta action model fitted on encoder data~~ **Dropped Dec 8** (D11): the encoders follow the sim closely | |
| M3 | M1 + delta action model fitted on **OptiTrack** data | yes (the DR policy's runs on the training targets) |
| ~~M4~~ | ~~M1 policy with actuator reality shaping on each joint~~ **Dropped Dec 8** for time (D11) | |

M2 and M3 were to be fitted on the **same** recorded rollouts, differing only in which angle they treat as the real
state, to isolate the sensor (H3). M2 was dropped on Dec 8 (the user, `PLAN.md` D11): the encoders follow the sim closely: in the Dec 7 every-joint hops they stayed within about 1–2° of the simulated joint on every joint (RMS 0.85–1.85°), while OptiTrack read the shoulder about 5.4° and the elbow about 6.3° off, a gap the encoders cannot see. A delta model
fitted on encoder angles would have almost nothing to correct.

**The live policy loop** (`simgap.record.policy`; it runs from the recording window, `simgap.record.window`). Every 20 ms it reads the six
encoders, builds the sim's observation from them, asks the policy for each joint's speed, moves each joint's target as
the sim does and sends it at the dashboard's speed and ramp. Before anything moves, the same policy runs in sim from
where the arm stands through the same targets and back, and every pose is checked as a route is. On the arm, how far
each joint is from the preview's path is measured and logged, but stops nothing: until Dec 8 a joint more than 10°
off stopped the run, and the user removed that stop ("where the simulator arm is shouldn't interfere with the
recording run") after it stopped `all train` 65 s into train-2, with the real elbow turning back half a second before
the sim's. Past 10° the arm is outside the poses the check covered (its slack), so the window turns the preview and
its text red. The arm may lag the sim, so a pose is compared with the preview's from 2 s before to 0.5 s after the
same moment, the closest counting; the window shows the three arms (encoders, OptiTrack, the preview) together.

**Reaching.** Targets are pose targets, drawn where the sim check passes (E0 step 5). The training targets (used to record the rollouts the delta models
fit) and the 10 held-out **test targets** are disjoint, fixed in config before recording. Each method runs each test
target 3 times.

They are `configs/pose_targets.toml` (P3, Dec 8, `simgap.record.pose_targets`): 30 training and 10 test targets,
spread evenly over the whole safe range (k-means over the tips' poses, the candidate nearest each centre), no training
target within 10 cm of a test one. 45 more training targets were appended the same day, before any run on the arm
(the user's call; `--more 45 --seed 2 --check-with` the DR policy, runs train-7 to train-15): fresh draws under the
same rules, at least 9 cm from every test target and 11 cm from the first 30, placed where those leave room. Every
training run was then checked chained, as `all train` runs them, with the DR policy; two new targets failed (train-38
needed 87 % of a motor's torque, train-57 brought the gripper 7 mm from the upper arm) and were swapped for the
nearest spare candidates. With 75 training targets, two rounds
of `all train` give the delta model 150 clips: ASAP's ~100 for 4 joints, scaled to 6. Each test target is a run of
its own; the training targets go five to a run, in a random order, so the arm makes varied moves for the delta
models. Run alone, a run starts at the preset and goes back
to it. In a group (below, the user's call, Dec 8) the runs chain: each starts where the one before ended, so a test
target is reached from the previous test target, not from the preset. Both policies still meet the same targets in
the same order, but each from where it ended the target before, a few centimetres apart; this is also how the
policies were trained (a new target every few seconds, from wherever the arm is).

**test-07 is left out of both groups** (the user's call, Dec 8, `simgap.record.policy.LEFT_OUT`). The nominal policy
(`posedash_v4b_s2`) ends it with the shoulder at −150°, near its −152° limit, and every way back from there puts the
gripper into the table, so its check fails and nothing would move. Both policies are compared on the same 9 test
targets. The targets file itself is unchanged: test-07 is still a test target, never used to fit anything.
**nominal + Δ's group also leaves out test-04** (the user's call, Dec 9, `simgap.record.policy.LEFT_OUT_BY_METHOD`):
that policy ends it with the shoulder at −141.5° and the elbow at 84°, and every way back from there takes the
gripper 2.5 cm over the table. A group refuses to start if any of its runs fails its check, so without this the
other 8 could not run together. The other methods' groups keep test-04.

**Running it** (P5), robotic-arm's dashboard closed: `uv run python -m simgap.record.window`, optionally opening on a
policy, session, method and run (`--checkpoint runs/posedash_v4b_delta_s0/model_1198.pt --session data/2026-12-09_e2c
--method nominal_delta --run "all test"`). Name the policy's
checkpoint, pick a run of `configs/pose_targets.toml` (`test-04`, `train-2`) and the method (`dr`, `nominal`, ...),
then Check (the preview from the preset, every pose checked; optional since Dec 8, the user's call, as Run checks each run again from where the arm stands) and Run (connect, the encoders against OptiTrack, the
preview again from where the arm stands, a last confirmation). The policy is asked as often as it was trained to be
(every 0.1 s for v4b). After the run's targets, each joint goes back to the preset, one at a time, checked again from
where the arm stopped; if that check fails, nothing moves and the arm is brought back from the dashboard. The way back
keeps every part 4 cm off the table, not the 5 cm the policy's own poses keep (`simgap.record.policy.BACK_FLOOR_M`,
the user's call, Dec 9: DR + Δ's test-04 ends where no way back keeps the gripper more than 4.4 cm over the table);
the arm itself and the torque are checked as before. The first
run on the arm moves one joint (`move only`: base_yaw), with the method `first`, so it is never taken for a test. A
run's trial is `e2_pose_<method>_<run>_r<n>`.

**Groups.** The run list starts with `all train` and `all test`: every run of that split but those left out (test-07;
test-04 too for nominal + Δ), one after
another, each its own trial, chained: the first from the preset, each next from where the one before ended, and back
to the preset once, at the end. Check checks the chain as it will run, each run with a way back to the preset from its
end (a group can end after any run), and the timeline plays all of it. Every run of a group may load a motor as
much as a run from the preset may, 4 % over the preset's (86.4 %), not only 4 % over the pose the run before left it
in (the user's call, Dec 8: chained, train-7 started from a light pose and needed 80.0 % against an 80 % floor). Run
asks once; the arm must stand at the preset (within 2°), and its encoders are checked against OptiTrack there. Before
each next run the arm holds at its last target while the run is checked again from there (10–30 s); a refusal ends the
group and brings the arm back to the preset, checked from where it stands. That re-check cannot go: the policy reacts
to where the arm is, so a run started a degree from where the sim's chain left it takes another path (Dec 8, on the
simulated boards: base_yaw 10.2° off the chain's preview 8 s into its second run), and only a preview from the real
start is a check of the poses it will pass through. The sim's own chain, never re-started from the arm, is
deterministic, so analysis can replay it from the preset to compare with the whole real chain. The encoders are not
checked against OptiTrack between runs (the user's call, Dec 8): that check stopped the first `all train` after
train-1, when Motive misread the forearm by 17° with the wrist folded against it (the tip, past the forearm, did not
move). The live guard still watches every run, unless its box is unticked: the next run of that `all train` stopped
on the live guard 3 s into train-2, when Motive misread the gripper (OptiTrack's wrist_pitch 20° off its encoder;
the gripper body turned 7° in 0.5 s while it stayed put, and Motive's fit error rose from 3 to 5 mm), so the user
had the recording window get a "live guard" box (Dec 8). Each policy trial's `meta.json` says whether it was on. STOP stops the run and the group, the arm where it is; "stop after this run"
ends the group between runs and brings the arm back. A group skips the runs the session already holds (finished,
every joint moving, the same checkpoint), so Run again goes on where it stopped, from the preset, and a finished group
starts its next round (r2, r3: Lab 2's three repeats). Lab 1 is then rest and sync, `all train` with DR, `all test`
with DR, `all test` with nominal, `all train` with DR again (its second round), and sync.
Checked as chains in sim (Dec 8), every run of all three passes, and the arm moves about 18 minutes for `all train`
(DR, 15 runs), 2.3 for `all test` with DR and 2.3 with nominal, the way back included, plus the holds while each next
run is checked (10–30 s each): about 24 minutes a round of `all train`.

The same from a terminal:
`uv run python -m simgap.record.policy run --checkpoint ... --targets configs/pose_targets.toml --run test-04 ...`
(add `--dry-run` for the simulated boards).

Metrics:
- **final tip position error**, mm, and **final tip orientation error**, degrees, from OptiTrack: the `tip` rigid
  body near `tool0`, since the full arm is mounted (`PLAN.md` D1, `docs/mocap.md`)
- **per-joint tracking error** against the policy's simulated rollout, from OptiTrack
- **minutes of real-robot data** each method consumed
- for completeness, the same errors from the encoders, which shows how the arm's own sensors would have judged each
  method

**Single-joint tracking.** Not run since Dec 8 (D11). It would use the same metrics as [3]: mean ± std of |Δθ| and
|Δθ̇| against the reference model's output `F·r` (`docs/methods.md`), on E1's test sinusoid (10°, 6 s: [3]'s 20°,
2.5 s is past the dashboard's ramps).

**H2 holds** if M3 beats M1 on test-set error (M2 and M4 dropped). H3 is not tested directly (M2 dropped, above).

**Results** (Lab 1, Dec 8; Lab 2, Dec 9; `uv run python -m simgap.analysis.e2_scores`, which recomputes every number
here from the raw sessions `2026-12-08_e2`, `2026-12-09_e2` and `2026-12-09_e2c`). The settled tip distance from the
target, median over the test targets, one row per round:

| method | rounds (session) | by the encoders | by OptiTrack | tip spread |
|---|---|---|---|---|
| M0 nominal | 3 (Lab 1, e2, e2c) | 26, 39, 41 mm | 59, 67, 64 mm | 5, 13, 7 mm |
| M1 DR | 2 (Lab 1, e2c) and 3 runs (e2) | 25, 27 mm | 66, 65 mm | 11, 10 mm |
| M3 DR + Δ | 2 (e2, e2c) | 74, 73 mm | 59, 48 mm | 18, 14 mm |
| nominal + Δ | 2 (e2c), test-04 left out | 71, 66 mm | 40, 36 mm | 6, 3 mm |

The spread is how much the tip still moves over the hold's last 2 s (RMS about its mean). Per target, each target's
rounds averaged, Wilcoxon signed-rank (two-sided, exact; 7–9 targets scored, test-06's tip mostly unseen):

| comparison | targets | closer on | mean | p |
|---|---|---|---|---|
| nominal + Δ vs M0 | 7 | 6 | 42 vs 60 mm | 0.047 |
| nominal + Δ vs M1 | 7 | 7 | 42 vs 63 mm | 0.016 |
| M3 vs M1 | 8 | 6 | 51 vs 68 mm | 0.20 |
| M3 vs M0 | 9 | 5 | 51 vs 62 mm | 0.43 |
| M1 vs M0 | 8 | 3 | 68 vs 63 mm | 0.64 |

What they show:
- **The encoders cannot see the gap.** M0 and M1 believe they settle 2.5–4 cm from the target; OptiTrack puts them
  6–7 cm away. The difference is in the arm (the shoulder and elbow sit a few degrees from where their encoders say,
  E1), which a policy observing its encoders cannot correct.
- **DR does not close it.** M1 lands no closer than M0 (p = 0.64): DR trains against random variation, and the gap
  is a steady offset.
- **Δ predicts the real arm.** The nominal sim with Δ (`PLAN.md` P7, 128 worlds) predicted M0 58 mm, M1 69 mm and
  nominal + Δ 37 mm; OptiTrack measured 59–67, 65–66 and 36–40. It was optimistic only for M3 (43 predicted, 48–59
  measured).
- **Fine-tuning with Δ moves the real tip closer.** Nominal + Δ settles about a third closer than M0 and M1, and it is
  the calmest. Its encoders say it stops 7 cm off: it aims where the arm, not its encoders, will put the tip.
- **M3 is closer than M1 on most targets but not significantly** (p = 0.20), and it moves most while holding: on
  test-02, 03, 05 and 10 its tip still moves 18–38 mm in both rounds. **H2 is not supported at p < 0.05 by M3**; the
  same Δ without DR beats both baselines.
- M0 repeats within a few mm per target across rounds and days, and nominal + Δ within 1–6 mm on 5 of the 6 targets
  OptiTrack scored in both its rounds.

Limits: 7–9 targets scored per method; test-07 left out of every group and test-04 of nominal + Δ's (their ways back
reach the table); the gripper's roll unscored (wrist_roll's drive slipped); three sessions, re-homed after two power
cuts; orientation (the gripper's pointing direction) not yet scored (P9).

## Safety, every session

- The base is bolted or clamped to the table.
- Software keeps every target inside the dashboard's limits and every move at its speed and ramp, and checks the whole
  run in sim before anything moves (E0 step 5).
- robotic-arm's dashboard is closed (one program on the CAN adapter). The recording windows' STOP (or Esc) and Ctrl+C
  send 0xF7 to every mapped motor. It cannot stop a board whose id is not mapped, so map them all first.
- One person has the motor power switch within reach while anything moves.
- New code moves one joint, slowly, before it moves three.
