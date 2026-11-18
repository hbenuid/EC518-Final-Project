# Experiments

What runs on the arm, what gets measured, and how each result maps to the proposal's questions (Q1–Q4) and hypotheses
(H1–H3). The hypotheses:

- **H1.** Most of the sim-to-real gap comes from the drives, after the encoders.
- **H2.** The delta action model and actuator reality shaping both reduce the gap more than domain randomization
  alone.
- **H3.** A delta action model trained on OptiTrack data closes much more of the gap than one trained on encoder data.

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
5. Define the **safe box**, the joint ranges allowed in experiments: inside the URDF limits by a margin, clear of the
   table and of the arm itself, and inside the region where the full arm can hold itself (`simgap.sim.actuator.holdable`:
   about two thirds of the shoulder × elbow range, excluding mostly forward lean with the elbow raised; `docs/sim.md`). Use
   `third_party/robotic-arm/cad/docs/open_issues.md`'s collision notes and a sim sweep. Write it into
   `configs/limits.toml` before any policy runs.
6. Write the MKS driver settings in use (work mode, current, the driver's own position-loop settings if exposed) into
   `docs/hardware.md`. They are part of the "real" being matched. The sim's torque caps assume the 48 mm motors
   (base_yaw, shoulder) at **2000 mA** working current, their 17HS19-2004S1 rating: check the motor labels, set it,
   and update `src/simgap/sim/constants.py` if either differs.

## E1: single-joint gap (Q1, Q2, H1)

One joint moves while the others are held, for each assembled joint.

Command set (the train/test split is fixed in config **before** recording):

| trajectory | params | split |
|---|---|---|
| Steps | ±2°, ±5°, ±20° from 3 start angles, both directions (reversals expose backlash) | train, except one start angle held out for test |
| Sinusoid from [3] | 20° amplitude, 2.5 s period, 20 s (8 cycles), 5 runs, exactly as in [3] | **test** |
| Sinusoids | 5–30° amplitude, 1–5 s period, a grid that excludes the test pair | train |
| Chirp | 0.1–2 Hz, small amplitude | train |

[3] has no step experiment. The steps are this project's, added because reversals separate backlash from lag.

Five repeats each. The shoulder runs at two loads, unloaded (the arm folded) and loaded (stretched within the safe
box), because the gap there is expected to depend on gravity.

Outputs: the `e_total` / `e_motor` / `e_drive` table per joint and trajectory, and plots of `q_sim`, `q_enc` and
`q_mocap` overlaid.

## E2: closing the gap (Q3, Q4, H2, H3)

The same comparison runs twice: **single-joint tracking** (the E1 test trajectories) and **3-DOF reaching**.

| # | method | needs real data? |
|---|---|---|
| M0 | nominal policy / nominal joint controller (driver's own position mode) | no |
| M1 | domain randomization | no |
| M2 | M1 + delta action model fitted on **encoder** data | yes (E1 + reach training rollouts) |
| M3 | M1 + delta action model fitted on **OptiTrack** data | yes (the same rollouts) |
| M4 | M1 policy with **actuator reality shaping** on each joint | yes (per-joint identification) |

M2 and M3 are fitted on the **same** recorded rollouts, differing only in which angle they treat as the real state.
That isolates the sensor, which is what H3 is about.

**Reaching.** Targets are drawn in the safe box. The training targets (used to record the rollouts the delta models
fit) and the 10 held-out **test targets** are disjoint, fixed in config before recording. Each method runs each test
target 3 times.

Metrics:
- **final tip position error**, mm, from OptiTrack: the tip is the marker plate on the last moving link, or `tool0`
  if the forearm is mounted (the `PLAN.md` decision)
- **per-joint tracking error** against the policy's simulated rollout, from OptiTrack
- **minutes of real-robot data** each method consumed
- for completeness, the same errors from the encoders, which shows how the arm's own sensors would have judged each
  method

**Single-joint tracking.** The same metrics as [3]: mean ± std of |Δθ| and |Δθ̇| against the reference model's output
`F·r` (`docs/methods.md`), on the test sinusoid. That puts the numbers next to [3]'s table.

**H2 holds** if M2 or M3, and M4, beat M1 on test-set error. **H3 holds** if M3 beats M2 by a clear margin.

## Safety, every session

- The base is bolted or clamped to the table.
- Software clamps every target to the safe box, and every speed and acceleration to the session's caps.
- Ctrl+C sends 0xF7 to every mapped motor. It cannot stop a board whose id is not mapped, so map them all first.
- One person has the motor power switch within reach while anything moves.
- New code moves one joint, slowly, before it moves three.
