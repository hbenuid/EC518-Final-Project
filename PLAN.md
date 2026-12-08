# PLAN

The live plan: status, re-dated milestones, tasks, open decisions, risks. Tick boxes as tasks finish. When a date
moves, change it here and say why in the commit.

## Status (Nov 17)

- **Milestone 1 is done** (Nov 17, five days early). Everything so far is in sim or in the driver: nothing has run on
  the real arm or on OptiTrack yet. The proposal's milestones 1–3 (Oct 31, Nov 4, Nov 11) were missed, and everything
  below is re-dated from Nov 17 to the **Dec 10** final report and presentation.
- **Sim** (`docs/sim.md`):
  - The arm's scene is built in code from the submodule URDF, with an actuator model on every joint that ramps each
    target as the MKS driver does (S1, S2, S2b).
  - `ArmJointTrack-<joint>` trained on the desktop CPU for base_yaw, shoulder and elbow, nominal and DR, in about
    5 min each (S3). `ArmReach3` trained on SCC GPUs, three seeds each nominal and DR, in 7–16 min each (S4).
  - Both are on the `full` variant, which welds the wrist, so they are retrained once the envs move to `all` (S5, S6).
    `simgap.sim.evaluate` measured the reach's settled tip error on Nov 18: 6 mm in sim (S7).
  - `ArmReachPose` (S7, Nov 18): position **and** orientation on the `all` arm, wrist driven, sim only. It settles
    12 mm and 7° from its targets.
- **Arm:**
  - **base_yaw** is assembled and drivable over CAN.
  - **shoulder_pitch and elbow_pitch** are expected by **~Dec 1**.
  - The wrist joints and gripper **stay mounted** (D1). Every joint is drivable in sim (the `all` variant). On the
    real arm they come after the three DRIVEN joints (R5, R6).
  - The full arm holds itself in about two thirds of its shoulder × elbow range, with the 48 mm motors at 0.59 N·m
    (MKS current 2000 mA). Its worst pose needs 6.48 N·m of the shoulder's 6.81. robotic-arm's
    `cycloidal_drive.md` §7 assumed a 0.45 N·m motor and estimates 5.2–6.1 N·m, so E0 checks the motors and the
    current (`docs/hardware.md`).
  - The gripper's motor is an **MG996R hobby servo on PWM, not a SERVO42D on CAN**, so the real gripper needs a
    driver of its own (R6, D8).
- **Driver:** robotic-arm's `robotic_arm` package (R0, D9), pinned at `8092565` and installed by the `robot` extra.
  The CAN ids, the signs and the boards' firmware stay placeholders until E0.
- **OptiTrack:** access is arranged, but no session is booked (D5) and nothing has been streamed.
- **Stack:** MuJoCo Playground 1.0.1 (PyTorch + MuJoCo Warp + RSL-RL), chosen Nov 17 over the frozen JAX 0.2.0
  (`docs/sim.md`). Single-joint envs train on the desktop CPU, the reach on BU SCC GPUs with CUDA 13 (`docs/scc.md`).
- **Next:** R1 (`simgap.robot`, unblocked by R0), then E0 on base_yaw (R2). O1–O3 in parallel, for Milestone 2 on
  Nov 24. Decisions due: D4 (Nov 18), D5 (Nov 19), D3 (Nov 20), D7 (before R1).

## What changed from the proposal

| proposal | now | why |
|---|---|---|
| Reaching with "all assembled joints" | A **3-DOF position reach** (base_yaw + shoulder + elbow), and **single-joint tracking** for every method | Only base_yaw is assembled, and the shoulder and elbow arrive ~Dec 1. The wrist stays mounted (D1), but driving it on the real arm is a Could. Single-joint results are the floor that survives a late shoulder or elbow. |
| Milestones Oct 31 – Dec 10 | Nov 22 – Dec 10, below | Nothing built before Nov 17 |
| Methods compared on reaching | Compared on single-joint tracking **and** reaching | ASAP's delta model and reality shaping are both per-joint at heart, so each joint gives a full comparison |

**Priority order** (cut from the bottom if time runs short):
1. **Must.** E1 gap decomposition on base_yaw (H1 on a belt joint). M0–M3 on base_yaw single-joint tracking (H3, H2
   without reality shaping). The reach policy trained in sim.
2. **Should.** E1 on shoulder and elbow (H1, cycloidal vs belt). Reality shaping on base_yaw (H2 complete).
3. **Could.** The 3-DOF reach on hardware with M0–M4. The wrist and gripper on the arm (D1 revised Nov 17):
   bring-up (R5, R6), E1 and single-joint tracking on the wrist joints, and the reach with the wrist driven. In sim
   they cost little and come with S6. Orientation reaching **in sim** (S7; moved up from Won't on Nov 17, the user's
   call): it gives the wrist a job, since a position target alone leaves the wrist redundant.
4. **Won't.** Orientation reaching on hardware: it needs the wrist brought up (R5) and wrist markers (O6), which come
   last. Grasping: the sim has no contacts, so the gripper is a joint with mass, not a grasp.

## Milestones (re-dated)

| # | milestone | proposal | new date | depends on |
|---|---|---|---|---|
| 1 | Reach policy (3-DOF) and single-joint tracking policy trained in MuJoCo Playground | Oct 31 | **Nov 22**: done Nov 17 (S3, S4) | the arm scene (S1), actuator model |
| 2 | OptiTrack and encoder logging on one clock (base_yaw) | Nov 4 | **Nov 24** | CAN layer, marker mounts, a lab session |
| 3 | Baseline gap measured in single-joint tests: base_yaw, then shoulder and elbow as they arrive | Nov 11 | **Nov 25** (base_yaw), **Dec 2** (shoulder, elbow) | 1, 2 |
| 4 | Domain-randomized policy tested on the arm | Nov 18 | **Nov 25** (single-joint), **Dec 3** (reach) | 1, 2 |
| 5 | Delta action models (encoder, OptiTrack) tested | Nov 25 | **Nov 30** (single-joint), **Dec 4** (reach) | 3 |
| 6 | Reality-shaping joint controllers tested | Dec 2 | **Nov 30** (base_yaw), **Dec 4** (shoulder, elbow) | 2, E0 polling rate |
| 7 | Full comparison and analysis | Dec 6 | **Dec 6** | 3–6 |
| 8 | Final report and presentation | Dec 10 | **Dec 10** | 7 |

Thanksgiving is Thu Nov 26. Plan week 2's lab sessions around it (D5).

## Tasks

Owners are TBD (D4). **S** = sim, **R** = robot, **O** = OptiTrack, **M** = methods, **A** = analysis/report. A task
lists what it blocks.

### Week 1: Nov 17–22

- [x] Repo set up: docs, PLAN, robotic-arm submodule, uv project (Playground 1.0.1, CPU/CUDA PyTorch), URDF load
      test, report skeleton, SCC job template
- [x] Playground 1.0.1 spike and SCC CUDA 13 driver check (`docs/sim.md`)
- [ ] **D1–D7 decided** (below). D1 and D9 decided Nov 17.
- [x] S1 `src/simgap/sim/scene.py`: the arm's `MjSpec` from the submodule URDF (`docs/sim.md` "Building the model").
      Both D1 variants, actuators on the three driven joints, explicit torque caps, collisions off, a `tip` site, and
      the `Reach3` target. A test that it compiles and holds a pose. *Blocks S2, S3.*
      Done Nov 17: starting gains, armature and caps in `constants.py`; the truncated arm holds within 0.4°, the full
      arm's shoulder falls to its limit at its worst pose; MuJoCo Warp matches C MuJoCo.
- [x] S2 Actuator model: [3]'s reference model, a critically damped position servo (MuJoCo `position` actuator with
      `kp`, `kv` and `armature`), Kp and D picked per joint within the MKS speed and acceleration limits
      (`docs/methods.md` "The simulated joint"). This is the sim that every method is measured against. *Blocks S3,
      M-all.*
      Done Nov 17, for the full arm (D1): targets go through the driver's trapezoidal ramp at the session caps
      (`configs/limits.toml`, 60 °/s and 200 °/s²) with velocity feedforward; Kp 300/700/300, D critical at the
      largest holdable inertia. Goal jumps now pass the goal by ≤ 0.45° (was up to 205 %). `actuator.holdable` marks
      where the full arm can hold itself: 68 % of the shoulder × elbow range with 0.59 N·m motors.
- [x] S2b The `all` variant (D1 revised Nov 17): every joint driven in sim. That adds forearm_roll, wrist_pitch and
      wrist_roll, plus the gripper as one motor on jaw_a, with jaw_b on the URDF's mimic. Each gets the S2 numbers in
      `constants.py`, the ramp (`[gripper]` caps for the jaw), the viewer's sliders, and `holdable(joints=, free=)`.
      `DEFAULT_VARIANT` stays `full` so S3 keeps working. *Blocks S6.*
      Done Nov 17:
      - Kp 30/30/2 on the wrist and 100 N/m on the jaw, critically damped. The caps are 1.62/1.62/0.29 N·m and 116 N.
      - The wrist moves the shoulder's load by ±0.35 N·m, so the arm holds whatever the wrist does in 64 % of
        shoulder × elbow (67 % with the wrist at 0).
      - Wrist and jaw goal jumps pass the goal by ≤ 0.16° or 0.06 mm.
      - The stiffened mimic keeps jaw_b within 0.03 mm.
      - MuJoCo Warp matches C MuJoCo to 1e-6.
- [x] S3 Playground envs, after the SO-101 pick-cube pattern, registered through `simgap.sim.train`. Train both
      nominal and DR (M1 ranges in `docs/methods.md`). *Blocks S4.*
      - `ArmJointTrack-<joint>` (one joint follows a reference window), trained to convergence on the desktop CPU
      - `ArmReach3` (tip to a target in the safe box, which sits inside `actuator.holdable`), CPU smoke run only

      Done Nov 17: all six `ArmJointTrack` runs converged in ~5 min each on the CPU, with a mean |error| of
      0.14–0.25° nominal and 0.30–0.35° with DR, against 0.56° for a fixed 100 ms lead. `ArmReach3` and `-DR`
      smoke-ran. Found: streamed 0xF5 targets make the modelled driver lag (it stops on every target), so policies
      lead their targets, and E0 step 4b checks the real driver. Switching the envs to the all-joints variant is
      S6.
- [x] S4 SCC environment (`docs/scc.md`), and `ArmReach3` trained there, nominal and DR. **Milestone 1.**
      Done Nov 17:
      - SCC has uv 0.13.6, the code in `/projectnb/rlvn/students/bhsu25/EC518-Final-Project`, and a venv
        (`--extra sim --extra cuda`, torch 2.13.0+cu130) that syncs in 42 s.
      - Three seeds each of `ArmReach3` and `-DR`, 1500 iterations, under robotic-arm pin `e138052`. All converged by
        iteration 750–1000 (`docs/sim.md`).
        reach_fine per step is 0.36–0.37 nominal and 0.32–0.34 DR. The last-step distance is 12.5–13.4 cm, but it
        includes targets still in transit.
      - Cost: 7–16 min per run, at 180–400k env steps/s depending on the GPU and DR.
      - Still to do: a deterministic evaluation of the settled tip error (A1). The policies are on the `full` variant
        and get retrained in S5/S6.
- [x] R0 The arm's driver as a package in robotic-arm (D9), done there under its own rules: a branch, and a PR the
      user merges. *Blocks R1.*
      - The BU Robotics Club's Arctos code (`BURC-ARCTOS-ARM/BU-robotics-club-arctos` at `adbdacf`, 41 tests green on
        a virtual bus) re-imported into `software/control/` as a real package, replacing the flattened April copy:
        the CAN interface, the MKS protocol, the tests, `test_all_commands.py`, the CLI and the CAN-command
        reference. Not the Arctos joint table, DH parameters or kinematics: the Arctos is a different arm.
      - The commands from manual V1.0.9 that E0 needs: 0x40, 0x01, 0x38, 0x4C, 0x98, and homing (0x91, 0x3B, 0x92).
      - What this repo needs from its API: sends that don't block on the reply, receive timestamps, the python-can
        interface as a parameter (socketcan and slcan), a fake bus, an e-stop to every mapped motor, and limits passed
        in by the caller.
      - Then here: bump the pin to the merged commit, `uv add --optional robot --editable
        ./third_party/robotic-arm/software/control`, and update `docs/hardware.md`'s pointers into `software/control/`
        in the same commit.

      Done Nov 17: robotic-arm PR #134, merged as `8092565` with its CI green, and pinned here. The package is
      `robotic_arm` 0.2.0, an editable path dependency in the `robot` extra; SCC's `sim` + `cuda` install set is
      unchanged. Still unconfirmed, for E0: the CAN ids (1–6 in chain order), every sign (+1), and the boards'
      firmware, so the e-stop sends plain 0xF7 unless `priority=True`. The pin also brought three CAD merges. They
      move link masses by grams (upper_arm −3.7 g, forearm +3.0 g), and the full arm's worst shoulder load goes from
      6.472 to 6.476 N·m. The holdable share and the max inertias are unchanged, so runs trained under the old pin
      (S3, S4) need no retraining for it.
- [ ] R1 `simgap.robot`: the experiment layer over R0's package. *Blocks R2, R3.*
      - The joint map (CAN id, `reduction`, sign; kept here until A4 sends the measured ones upstream), the safe box,
        `--dry-run`, an e-stop on exit, and the 0x98 heartbeat.
      - Batched polling (send all, then collect), and 0x01 auto-report if the firmware has it.
      - Tests on the package's fake bus.
      - The adapter per D7.
      - No MKS frame is built here. A protocol fix goes to robotic-arm (D9).
- [x] R1b The homed check (`AGENTS.md`, the user's rule, Dec 6): before any run that drives a joint, refuse unless
      it is homed. Nothing here ever sends 0x90, 0x91 or 0x92. 0x3B could not tell: its homing byte exists only
      since firmware V1.0.7, and shoulder_pitch and elbow_pitch run V1.0.6 (robotic-arm `cad/docs/open_issues.md`).
      The manual does not say whether a later 0x92 clears its "success", and the dashboard sends 0x92 to every board
      it sees come on. Done Dec 6 with robotic-arm PR #219, pinned at `732ce27`: `Arm.check_homing()` refuses unless
      the user homed all six joints in the dashboard and nothing moved since, and `Arm` moves nothing until it
      passes. `simgap.robot.connect` calls it before any motion and saves the homing on the way out.
- [ ] R2 E0 on base_yaw. *Blocks M3's design and R3.*
      - Firmware version (0x40: V1.0.9 for auto-report), CAN id, reduction, sign.
      - Round-trip time and polling rate, for 1 and 3 motors. Also the driver's auto-report mode (0x01) and 1 Mbit/s.
      - 0xF6 speed-mode step responses at acc = 0, to identify the speed loop's α for reality shaping.
      - The MKS settings in use, recorded.
- [ ] R3 `simgap.record`: an encoder + command logger writing `docs/data.md`'s format, on base_yaw, with no
      OptiTrack yet. First encoder-only E1 trials (steps, sinusoids).
      Dec 7: the recorder is built and dry-run end to end, not yet run on the arm.
      - The recording window `simgap.record.app` previews a run in sim (a timeline to scroll, each step listed), then
        runs and records it with a STOP, showing the arm as the encoders and OptiTrack see it and saving a video of
        each trial. `simgap.record.e1` does the same from a terminal.
      - Every move keeps the dashboard's limits, speed and ramp (D10), and every pose of a run is checked in sim first:
        5 cm off the table, 1 cm between parts, 10° of slack (`simgap.record.safety`).
      - E1 was re-cut for the dashboard's ramps (test sinusoid 10° / 6 s), and an all-joints set added for the reach's
        delta models: about 29 + 55 + 28 + 22 min of arm time.
      - Every recording replays in sim from its files alone (`simgap.record.replay`): within 0.3° of the simulated
        boards' encoder on every joint.
- [x] O1 Markers: 14 balls glued straight onto the base (5), upper arm, forearm and gripper (3 each), Dec 6, with no
      printed mounts (D6). Their spots are in robotic-arm `cad/robot/markers.json`, checked for pattern symmetry and
      clearance (`docs/mocap.md`). A 4th ball on each 3-ball body is optional, if the lab check shows long gaps. Dec 7: the upper arm dropped out
      at the preset, so it got two more balls, U4 and U5 (robotic-arm #223, pinned `29451b2`; five-ball body
      registered at 3.8 mm RMS, `docs/mocap.md`). Later Dec 7: U6, F4 and G4 (robotic-arm, pinned `6d5fb21`), a spare
      ball on every body; Motive's bodies to re-make from all their balls and re-register.
- [ ] O2 `simgap.mocap`: a NatNet client that logs to the same clock. Tested against Motive's playback or a
      recorded take before lab time is spent.
- [ ] O3 Book the OptiTrack sessions for weeks 2 and 3 (D5).

### Week 2: Nov 23–29

- [ ] O4 First OptiTrack session (base_yaw):
      - noise floor at rest
      - joint-axis fit
      - the sync move, with the clock offset checked against `docs/data.md`
      - the full E1 command set, 5 repeats

      **Milestone 2** (by Nov 24).
- [ ] A1 `simgap.analysis`: `q_sim`/`q_enc`/`q_mocap`, gap decomposition, E1 tables and plots for base_yaw.
      **Milestone 3 (base_yaw)**.
- [ ] M1 DR tracking policy on base_yaw: M0 vs M1 on the test trajectories, scored by OptiTrack. **Milestone 4
      (single-joint)**.
- [ ] M2 Delta action model (`docs/methods.md`):
      - Build the `DeltaAction` env, trained with PPO on base_yaw training trials twice, once on encoder state and once
        on OptiTrack state.
      - Fine-tune the tracking policy with each frozen Δ, then test M2 vs M3. **Milestone 5 (single-joint)**.
      - Fallback if PPO on Δ is unstable: [3]'s one-step fit, as per-step labels plus regression
        (`docs/methods.md`).
      - Start the env on recorded encoder-only trials from R3 before OptiTrack data exists.
- [ ] M3 Reality shaping on base_yaw, adaptation (a): the host outer loop over 0xF6 speed mode, with α taken from R2's
      identification. Test on the [3] sinusoid against the reference model's output. Fallback (b) is feedforward-only
      over 0xF5. **Milestone 6 (base_yaw)**.
- [ ] S5 Reach3 policy retrained with D1 settled, and every policy retrained under the dashboard's speeds and ramps (D10, Dec 7). Sim-to-sim check: a policy trained on nominal, tested on a perturbed
      sim (sanity for DR ranges).

### Week 3: Nov 30 – Dec 6

- [ ] R4 Shoulder and elbow bring-up as they arrive: E0 for each, and the safe box for the 3-DOF reach checked in sim
      first.
- [ ] O5 Session: E1 on shoulder (unloaded and loaded) and elbow. **Milestone 3 complete** (by Dec 2).
- [ ] M4 Reach on hardware:
      - M0/M1 (**Milestone 4**, Dec 3)
      - reach training rollouts → delta models → M2/M3 (**Milestone 5**, Dec 4)
      - M4 with reality shaping on all three joints (**Milestone 6**, Dec 4)
- [ ] A2 Full comparison: every table and figure regenerated from raw data by one script. **Milestone 7** (Dec 6).

### The wrist and gripper (Could; D1 revised Nov 17)

- [ ] S6 The envs on the all-joints variant, unblocked since S3 merged (Nov 17):
      - `DEFAULT_VARIANT = "all"`, and the envs on it, with the untracked joints at the env's hold pose.
      - Reach targets from `holdable(..., free=WRIST)` if the policy moves the wrist, or at the hold pose if it
        doesn't (`docs/sim.md`).
      - ~~M1's damping and friction ranges scaled for the wrist (`docs/methods.md`).~~ Done in S7.
      - `ArmJointTrack-<joint>` for the wrist joints.
      - The call sites to change (holdable's `joints=`, writing jaw_b with jaw_a, the hold pose) are listed in
        `docs/sim.md` "Environments". Per-joint ramp caps and the DR ranges were done in S7.
- [x] S7 `ArmReachPose` (sim only, Could): the tip to a target position and orientation, on the `all` arm, with the
      six arm joints driven and the gripper held. Targets from holdable six-joint poses, so all reachable
      (`docs/sim.md`). Trained on SCC, nominal and DR. Plus `simgap.sim.evaluate`: the settled tip error, read before
      each target moves, for any reach policy.
      Done Nov 18, after three reward designs (`docs/sim.md`).
      - v1 reached but ignored orientation (31°). v2 oriented but ignored position (10 cm).
      - v3 scores both on one scale (1 rad = 10 cm): 11.6–12.4 mm and 6.4–7.2° settled, nominal, 3 seeds.
      - DR costs about 1 mm in the nominal sim, and holds 14–15 mm in randomized sims where nominal drifts to
        17–20 mm.
      - The settled-error evaluation also gave ArmReach3 its real figure: 6 mm, not the 12.5 cm transit metric.
        DR there: 7–8 mm against 9–10 mm in randomized sims, the first S5-style check that M1 works.
      - `simgap.sim.video` films a policy for slides.
- [ ] R5 Wrist bring-up, after R4. Until it is done, the real wrist is held still by its powered motors, at the pose
      the sim holds.
      - E0 for forearm_roll, wrist_pitch and wrist_roll: CAN id, firmware, reduction, sign, and whether the home
        switch is wired. Their entries go in the joint map, and the safe box is re-checked with the wrist free.
      - Session caps: `acc` 122 for forearm_roll and wrist_pitch. wrist_roll's driver cannot ramp below 235.29 °/s²,
        so it runs at `acc` = 1 under its own 235.3 °/s² cap. The user decided this Nov 17. The cap is in
        `configs/limits.toml` `[joint.wrist_roll]`, and the sim's ramp uses it too. Having the host ramp it instead
        was rejected (`docs/sim.md`).
      - The polling rate re-measured with 6 motors.
      - wrist_roll: the real gripper sits half a turn from the CAD's, so the arm's 0 is URDF 178.9 (robotic-arm #221)
        and its saved ±180 is URDF −1.1..358.9, past the URDF's ±166. Before the sim drives wrist_roll or replays the
        real one, give it the arm's range (`constants.py`), and its hold pose the real preset.
- [ ] R6 Gripper driver (D8). The MG996R is a PWM hobby servo, not a SERVO42D, so robotic-arm's CAN layer does not
      reach it. The microcontroller's firmware goes in robotic-arm's `software/firmware/<board>/` (D9), and the host
      side lives here. The driver keeps `AGENTS.md`'s safety rules:
      - targets clamped to ±10.5 mm, and ramped under the `[gripper]` caps
      - `--dry-run`
      - a PWM cut that every motion script calls on Ctrl+C or any exception, alongside 0xF7 to the CAN motors

      Also:
      - Check that the unit's pulse range covers ±84° at the pinion (±10.5 mm per jaw). 1–2 ms pulses commonly give
        only about 120°.
      - It has no position feedback, so log the command, plus a jaw marker if the jaw's state matters.
- [x] O7 `simgap.mocap.view` (Dec 6): the arm where OptiTrack tracks it, live or replayed, beside the encoder ghost
      (live: the dashboard's UDP angle stream). Registered from the balls: Motive's definitions over NatNet against
      `markers.json`, no motion (`docs/mocap.md`). Run live at the lab Dec 6. It found the real gripper about 171°
      round from where the URDF put it at wrist_roll 0 (the user confirmed OptiTrack's is right); robotic-arm #221
      fixed the mapping (pinned `748e311`), leaving 6°. Against the dashboard, the shoulder reads +5.2° and the elbow
      +7.7° (`docs/mocap.md`): for E1 to split into a constant (homing) offset and sag.
- [ ] O6 Markers for a driven wrist. Probably none new: elbow_pitch and forearm_roll split from upper_arm → forearm,
      and wrist_pitch and wrist_roll from forearm → tip, each pair perpendicular (`docs/mocap.md`). Re-check the forearm
      balls' clearance over forearm_roll first: F2 and F3 come within 1–2.5 mm of `elbow_link` parts.

### Final: Dec 7–10

- [ ] A3 Report (`report/`): sections filled, `\todo{}`s gone, figures from A2. Presentation slides.
      **Milestone 8** (Dec 10).
- [ ] A4 Upstream, as PRs to robotic-arm: the CAN ids, signs and limits measured in E0 (R2, R4, R5) into `config.py`,
      plus any reduction E0 contradicts.

## Open decisions

| # | decision | default / recommendation | decide by |
|---|---|---|---|
| D1 | What is mounted past the elbow during experiments, and what moves | **Decided Nov 17: the full arm. Revised Nov 17 (the user's call): the wrist is no longer locked.** Every joint is drivable, the wrist and gripper included, for training and experiments: the `all` variant in `scene.py`. Consequences: the shoulder (6.81 N·m with the 48 mm motor at 0.59 N·m, which needs the MKS current at 2000 mA) holds the worst pose (6.48 N·m, 6.52 with the wrist anywhere) with no headroom, so the arm may only go where `actuator.holdable` allows 20 % headroom: 68 % of the shoulder × elbow range with the wrist at 0, about 64 % whatever the wrist does (`free=WRIST`), ruling out mostly forward lean with the elbow raised (`docs/sim.md`); the safe box and the reach targets sit inside it. The S3 envs still build on `full`, which welds the wrist, until S6; while a real run uses them, its wrist is held still by its powered motors. The truncated arm (2.6 N·m peak, with its 50 g tip plate) stays buildable for comparison. | ~~Nov 20~~ done |
| D2 | Where the shared raw data lives | SCC `/projectnb/rlvn/students/bhsu25/EC518-Final-Project/data` as the master (fine-tuning reads it there), plus a synced copy for whichever partner lacks SCC access to that folder | first recording (R3) |
| D3 | Final report and presentation requirements: length, format, presentation date and length | Get them from Blackboard or the instructors. The report skeleton assumes IEEEtran like the proposal. | Nov 20 |
| D4 | Who owns which track | e.g. one on **S + M** (sim, policies, delta model), one on **R + O** (robot, logging, OptiTrack). A (analysis/report) is shared. | Nov 18 |
| D5 | OptiTrack session dates | Two in week 2 (base_yaw: Nov 23 or 24, and Nov 28 or 29) and two in week 3 (Dec 1–2 for shoulder and elbow E1, Dec 3–4 for reaching) | Nov 19 |
| D6 | Where the marker-mount CAD lives | **Decided Dec 6: no mount CAD.** The balls are glued straight onto the links, so they are part of the arm: their spots live in robotic-arm, `cad/robot/markers.json` beside the URDF, which its dashboard's Twin draws, and this repo reads it through the submodule. This repo keeps only the Motive side: the body names and topics in `configs/mocap.toml`. Replaces the proposal to keep mount CAD here under `hardware/marker_mounts/`. | ~~O1~~ done |
| D7 | CANable firmware: keep slcan, or flash candleLight | **candleLight**: SocketCAN `can0`, kernel timestamps on the same clock as OptiTrack's, better under load (`docs/hardware.md`). Cost: the reflash only. Since R0 the package takes the interface as a parameter, and its launcher skips the serial-port search under `--interface socketcan`. It's reversible. Try slcan first if flashing is a hassle, and switch if E0's timing or rate falls short. | R1 |
| D8 | How the host drives the gripper's MG996R (PWM, not CAN) | A small USB microcontroller (an RP2040 or Arduino) that takes jaw targets over serial and puts out the 50 Hz PWM, with a watchdog that cuts the PWM if the host goes silent, like 0x98 on the MKS drivers. The servo gets its own 5–6 V supply. A PCA9685 board is the alternative. | R6 |
| D9 | Where the arm's driver and firmware live | **Decided Nov 17 (the user's call): robotic-arm.** The CAN interface, the MKS protocol, the joint and arm layers and the CLI are the arm's software, not this study's, so they live in robotic-arm's `software/control/` as a package (R0), and this repo installs it from the submodule. One pin then fixes both the URDF the sim uses and the driver the arm runs. This repo keeps only the experiment layer (`simgap.robot`: the joint map until A4, the safe box, caps, logging, reality shaping). The gripper's firmware (D8) goes in robotic-arm's `software/firmware/<board>/`. Cost: a driver fix during bring-up is a robotic-arm PR plus a pin bump (Risks). If the club wants to share the MKS layer, it moves out of robotic-arm into a package of its own later; it imports nothing arm-specific, so that stays cheap. | ~~R1~~ done |
| D10 | How fast and where the real arm may move | **Decided Dec 7 (the user's call): the dashboard's saved settings, nothing else.** "No joint should move faster than the speeds saved in dashboard", "ramps should be exactly from the dashboard as well": every move at the saved normal speed (15 °/s, under the 50 °/s Speed limit, down to a whole motor RPM) with the saved board ramp (acc 1: 78 °/s² at base_yaw, 22 at the shoulder, 21 at the elbow), inside the saved Min / Max. The sim uses the same caps (`actuator.session_caps`). Replaces the repo's own 60 °/s / 200 °/s² caps and its safe box: every pose of a run is checked in sim instead, since the saved limits reach the table. Consequences: [3]'s 20° / 2.5 s test sinusoid is out of reach (E1's is 10° / 6 s), and every policy is retrained (S5). Open: base_yaw's dashboard smoothing is an S-curve, which the motor package cannot send; runs here use its saved board ramp, acc 1. | ~~Dec 7~~ done |

## Risks

| risk | effect | mitigation |
|---|---|---|
| Shoulder or elbow later than ~Dec 1 | No hardware reaching | Single-joint results are the floor (priority order). Reaching stays sim-only plus whatever joints exist. |
| Shoulder torque short of the load | Stalls, lost steps, unsafe | D1 kept the full arm, so the arm stays where `actuator.holdable` allows (20 % torque headroom) and the safe box sits inside that. The stepper's closed loop reports a shaft error (0x39), so log it. If E0 shows less torque than estimated, the truncated arm is the fallback. |
| Driver fixes found during bring-up live in robotic-arm (D9) | Each is a robotic-arm PR plus a pin bump, which slows R2, R4 and R5 | R0 lands the V1.0.9 commands before E0. A fix is tested by checking its branch out in the submodule, and the pin is committed only at a merged commit on robotic-arm's `main`. |
| CAN polling too slow for a feedback loop | Reality shaping's feedback runs slow | Measure in R2 first. Fall back to feedforward-only shaping on top of the driver's internal loop, and report it as a limitation. |
| OptiTrack precision vs ±0.38° backlash | H1 unresolvable on small effects | Wide marker baselines. Measure the noise floor at rest each session. Large-amplitude reversals. |
| Lab time scarce | Few OptiTrack sessions | Encoder-only work between sessions. The logger is tested against a fake NatNet stream. Each session runs a fixed script. |
| Playground 1.0.1 is days old (Nov 6), with a new `reaf` task API and our use of its private `_src` registry | A framework bug costs days | Pinned exactly. SO-101's pick-cube is the template. S3 and S4 trained the arm's envs on it, on the desktop CPU and on SCC GPUs. Fallback is 0.2.0 from `rss2025/uv.lock`, which changes only `src/simgap/sim/`. |
| Self-contact between link meshes | Spurious motion in sim | Collisions off (seen in the spike). Joint limits and the safe box keep the arm clear. |
| ASAP's code is humanoid IsaacGym/PyTorch, and its log-to-motion script was never released | Porting cost | Reimplement only the core (the `DeltaAction` env plus a frozen-Δ wrapper) in Playground. `docs/methods.md` has the details. |
| The MKS driver has no current command, which [3] relies on | Reality shaping only partly replicable | Adaptation (a) over speed mode, fallback (b). The losses (no disturbance observer, a lower rate) are reported as limitations. |
| SCC queue waits | Slow iteration | Single-joint envs train on the desktop CPU. Small networks, short runs on SCC. |
| Driving the wrist and gripper on the real arm (D1 revised) | Twice the bus traffic. A new gripper driver. Mocap mounts for the wrist. | Could tier, after the DRIVEN joints. The single-joint protocols carry over unchanged. Until R5 is done, real runs hold the wrist still with its powered motors, and the gripper is left alone until R6. |
