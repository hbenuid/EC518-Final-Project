# PLAN

The live plan: status, re-dated milestones, tasks, open decisions, risks. Tick boxes as tasks finish. When a date
moves, change it here and say why in the commit.

## Status (Nov 17)

- **Nothing is built yet.** This repo was set up today. The proposal's milestones 1–3 (Oct 31, Nov 4, Nov 11) were
  missed, and everything below is re-dated from today to the **Dec 10** final report and presentation.
- **Arm:**
  - **base_yaw** is assembled and drivable over CAN.
  - **shoulder_pitch and elbow_pitch** are expected by **~Dec 1**.
  - The wrist joints and gripper are **out of scope** for control. **D1 (Nov 17): they stay mounted, locked**, so
    the experiments run the full arm. It can hold itself in about two thirds of its shoulder × elbow range, with the
    48 mm motors at 0.59 N·m (MKS current 2000 mA; `docs/sim.md`).
- **OptiTrack**: access is arranged, but nothing has been streamed yet.
- **Sim stack: MuJoCo Playground 1.0.1** (PyTorch + MuJoCo Warp + RSL-RL), chosen Nov 17 over the frozen JAX 0.2.0.
  The reasons and the fallback are in `docs/sim.md`.
- **Compute**: single-joint environments train on the desktop CPU, which 1.0.1 supports. The 3-DOF reach trains on
  BU SCC GPUs, where CUDA 13 was checked: driver 610.57.04 (`docs/scc.md`).
- **Already known** (setup spike, Nov 17; `docs/sim.md`):
  - The arm's URDF loads in MuJoCo 4.0.1 and runs in MuJoCo Warp on CPU: 31k physics steps/s with 64 worlds and
    collisions off.
  - Playground's SO-101 example trains on the desktop CPU at about 2,200 env steps/s.
  - With the full arm on, the shoulder's peak gravity torque (6.5 N·m) is above the cycloidal drive's estimated
    5.2–6.1 N·m. With nothing past the elbow, it is 2.5 N·m (`docs/hardware.md`). In sim, under the URDF's 5 N·m
    effort cap, the full arm's shoulder falls to its limit, while the truncated arm holds its target to 0.007 rad.
    This feeds decision D1.
  - [3]'s soft reference servo (Kp = 30) droops about 10° at the shoulder, so the sim servo gains are set per joint
    instead (`docs/methods.md`).

## What changed from the proposal

| proposal | now | why |
|---|---|---|
| Reaching with "all assembled joints" | A **3-DOF position reach** (base_yaw + shoulder + elbow), and **single-joint tracking** for every method | Only three joints will exist. Single-joint results are the floor that survives a late shoulder or elbow. |
| Milestones Oct 31 – Dec 10 | Nov 22 – Dec 10, below | Nothing built before Nov 17 |
| Methods compared on reaching | Compared on single-joint tracking **and** reaching | ASAP's delta model and reality shaping are both per-joint at heart, so each joint gives a full comparison |

**Priority order** (cut from the bottom if time runs short):
1. **Must.** E1 gap decomposition on base_yaw (H1 on a belt joint). M0–M3 on base_yaw single-joint tracking (H3, H2
   without reality shaping). The reach policy trained in sim.
2. **Should.** E1 on shoulder and elbow (H1, cycloidal vs belt). Reality shaping on base_yaw (H2 complete).
3. **Could.** The 3-DOF reach on hardware with M0–M4.
4. **Won't.** Wrist joints, gripper, orientation reaching.

## Milestones (re-dated)

| # | milestone | proposal | new date | depends on |
|---|---|---|---|---|
| 1 | Reach policy (3-DOF) and single-joint tracking policy trained in MuJoCo Playground | Oct 31 | **Nov 22** | the arm scene (S1), actuator model |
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
- [ ] **D1–D7 decided** (below). D1 decided Nov 17.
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
- [ ] S3 Playground envs, after the SO-101 pick-cube pattern, registered through `simgap.sim.train`. Train both
      nominal and DR (M1 ranges in `docs/methods.md`). *Blocks S4.*
      - `ArmJointTrack-<joint>` (one joint follows a reference window), trained to convergence on the desktop CPU
      - `ArmReach3` (tip to a target in the safe box, which sits inside `actuator.holdable`), CPU smoke run only
- [ ] S4 SCC environment (`docs/scc.md`), and `ArmReach3` trained there, nominal and DR. **Milestone 1.**
- [ ] R1 `simgap.robot`: a CAN bus layer ported from robotic-arm's `motor_driver.py`. *Blocks R2, R3.*
      - The joint map, `reduction`, the safe box, `--dry-run`, an e-stop on exit, and the 0x98 heartbeat.
      - Batched requests (send all, then collect), and 0x01 auto-report if the firmware has it.
      - A fake bus for tests.
      - The adapter per D7.
- [ ] R2 E0 on base_yaw. *Blocks M3's design and R3.*
      - Firmware version (0x40: V1.0.9 for auto-report), CAN id, reduction, sign.
      - Round-trip time and polling rate, for 1 and 3 motors. Also the driver's auto-report mode (0x01) and 1 Mbit/s.
      - 0xF6 speed-mode step responses at acc = 0, to identify the speed loop's α for reality shaping.
      - The MKS settings in use, recorded.
- [ ] R3 `simgap.record`: an encoder + command logger writing `docs/data.md`'s format, on base_yaw, with no
      OptiTrack yet. First encoder-only E1 trials (steps, sinusoids).
- [ ] O1 Marker mounts: designed (D6) and printed for `base_link`, `shoulder_link`, `upper_arm_link`, and the elbow
      link or tip plate. Asymmetric, ≥4 markers each, with a wide baseline (`docs/mocap.md`).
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
- [ ] S5 Reach3 policy retrained with D1 settled. Sim-to-sim check: a policy trained on nominal, tested on a perturbed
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

### Final: Dec 7–10

- [ ] A3 Report (`report/`): sections filled, `\todo{}`s gone, figures from A2. Presentation slides.
      **Milestone 8** (Dec 10).
- [ ] A4 Upstream: robotic-arm `config.py` CAN ids and ratios, plus any measured sign or limit, as PRs there.

## Open decisions

| # | decision | default / recommendation | decide by |
|---|---|---|---|
| D1 | What is mounted past the elbow during experiments | **Decided Nov 17: the full arm, with the wrist and gripper locked.** Consequences: the shoulder (6.81 N·m with the 48 mm motor at 0.59 N·m, which needs the MKS current at 2000 mA) holds the worst pose (6.47 N·m) with no headroom, so the arm may only go where `actuator.holdable` allows 20 % headroom: 68 % of the shoulder × elbow range, ruling out mostly forward lean with the elbow raised (`docs/sim.md`); the safe box and the reach targets sit inside it. The sim welds the wrist, so the real wrist must not move: lock it mechanically, or hold it with its motors powered. The truncated arm (2.5 N·m peak) stays buildable in `scene.py` for comparison. | ~~Nov 20~~ done |
| D2 | Where the shared raw data lives | SCC `/projectnb/rlvn/students/bhsu25/EC518-Final-Project/data` as the master (fine-tuning reads it there), plus a synced copy for whichever partner lacks SCC access to that folder | first recording (R3) |
| D3 | Final report and presentation requirements: length, format, presentation date and length | Get them from Blackboard or the instructors. The report skeleton assumes IEEEtran like the proposal. | Nov 20 |
| D4 | Who owns which track | e.g. one on **S + M** (sim, policies, delta model), one on **R + O** (robot, logging, OptiTrack). A (analysis/report) is shared. | Nov 18 |
| D5 | OptiTrack session dates | Two in week 2 (base_yaw: Nov 23 or 24, and Nov 28 or 29) and two in week 3 (Dec 1–2 for shoulder and elbow E1, Dec 3–4 for reaching) | Nov 19 |
| D6 | Where the marker-mount CAD lives | Here, under `hardware/marker_mounts/`. These are project fixtures, built against the submodule's link STEPs and meshes, so robotic-arm stays the arm. | O1 |
| D7 | CANable firmware: keep slcan, or flash candleLight | **candleLight**: SocketCAN `can0`, kernel timestamps on the same clock as OptiTrack's, better under load (`docs/hardware.md`). Cost: robotic-arm's launcher looks for a serial port, so either reflash to use its CLI, or pass `--interface socketcan`. It's reversible. Try slcan first if flashing is a hassle, and switch if E0's timing or rate falls short. | R1 |

## Risks

| risk | effect | mitigation |
|---|---|---|
| Shoulder or elbow later than ~Dec 1 | No hardware reaching | Single-joint results are the floor (priority order). Reaching stays sim-only plus whatever joints exist. |
| Shoulder torque short of the load | Stalls, lost steps, unsafe | D1 kept the full arm, so the arm stays where `actuator.holdable` allows (20 % torque headroom) and the safe box sits inside that. The stepper's closed loop reports a shaft error (0x39), so log it. If E0 shows less torque than estimated, the truncated arm is the fallback. |
| CAN polling too slow for a feedback loop | Reality shaping's feedback runs slow | Measure in R2 first. Fall back to feedforward-only shaping on top of the driver's internal loop, and report it as a limitation. |
| OptiTrack precision vs ±0.38° backlash | H1 unresolvable on small effects | Wide marker baselines. Measure the noise floor at rest each session. Large-amplitude reversals. |
| Lab time scarce | Few OptiTrack sessions | Encoder-only work between sessions. The logger is tested against a fake NatNet stream. Each session runs a fixed script. |
| Playground 1.0.1 is days old (Nov 6), with a new `reaf` task API and our use of its private `_src` registry | A framework bug costs days | Pinned exactly. SO-101's pick-cube is the template. The spike already ran training and the arm on CPU. Fallback is 0.2.0 from `rss2025/uv.lock`, which changes only `src/simgap/sim/`. |
| Self-contact between link meshes | Spurious motion in sim | Collisions off (seen in the spike). Joint limits and the safe box keep the arm clear. |
| ASAP's code is humanoid IsaacGym/PyTorch, and its log-to-motion script was never released | Porting cost | Reimplement only the core (the `DeltaAction` env plus a frozen-Δ wrapper) in Playground. `docs/methods.md` has the details. |
| The MKS driver has no current command, which [3] relies on | Reality shaping only partly replicable | Adaptation (a) over speed mode, fallback (b). The losses (no disturbance observer, a lower rate) are reported as limitations. |
| SCC queue waits | Slow iteration | Single-joint envs train on the desktop CPU. Small networks, short runs on SCC. |
