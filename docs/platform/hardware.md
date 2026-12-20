# The arm

The experiments use the six-joint desktop arm from [robotic-arm](https://github.com/hbenuid/robotic-arm), pinned as
the submodule `third_party/robotic-arm`. Everything on this page is read from that repo at the pinned commit. Where the
two disagree, the submodule wins: fix this page, or bump the submodule on purpose (`AGENTS.md`).

Sources in the submodule:
- `cad/robot/arm.urdf`: the robot description and the **source of truth**. The ledger comment at its top lists every
  estimate and assumption.
- `cad/robot/AGENTS.md`: joints, links, reductions, home sensors.
- `cad/lib/params.py`: every ratio, limit and home angle, tagged `[DESIGN]`, `[ESTIMATE]` or `[DATASHEET]`.
- `cad/docs/open_issues.md`: the one list of what is not settled on the arm.
- `cad/docs/cycloidal_drive.md`: the shoulder drive (§1.3 backlash, §7 performance).
- `software/control/`: the `robotic_arm` package, which this repo installs from the submodule (the `robot` extra,
  docs/project-log.md D9). It holds the CAN interface, the MKS SERVO42D protocol (`src/robotic_arm/motor_driver.py`, checked
  against manual V1.0.9), the joint table (`src/robotic_arm/config.py`), a fake bus (`robotic_arm.fake`) and the CLI.
  `docs/mks_can_protocol.md` is its command reference. Its "Errata in manual V1.0.9" section lists the example frames,
  DLCs and captions the manual gets wrong.

## Joints

All joints are 0 at the CAD's capture pose. Frames follow REP-103: `base_link` sits on the base's bottom face at the
base_yaw axis, with Z up and X forward. The URDF is in metres, kilograms and radians, and its meshes are STL in mm
(`scale 0.001`).

| joint | drive | reduction (motor : joint) | joint per motor turn | limits (deg) | home (deg) | motor | in this project |
|---|---|---|---|---|---|---|---|
| `base_yaw` | GT2 belt, 120T on 20T | 6 : 1 | 60° | ±175 `[ESTIMATE]` | −169.5 | NEMA 17 × 48 mm + SERVO42D | **assembled now**; driven in every sim variant |
| `shoulder_pitch` | 21-pin cycloidal drive, shell turns with the motor | 21 : 1 | 17.1° | −120 `[ESTIMATE]` .. 67 | −118 | NEMA 17 × 48 mm (the drive's own) + SERVO42D | expected by ~Dec 1; driven in every sim variant |
| `elbow_pitch` | EG17-G5 5:1 planetary, then GT2 90T on 20T | 22.5 : 1 | 16° | −47 .. 144 | −41 | NEMA 17 × 40 mm + SERVO42D | expected by ~Dec 1; driven in every sim variant |
| `forearm_roll` | GT2 belt, 90T ring on 20T | 4.5 : 1 | 80° | ±166 | −160 | NEMA 17 × 40 mm + SERVO42D | driven in sim (`all`); on the arm, PLAN R5 |
| `wrist_pitch` | GT2 belt, 90T on 20T | 4.5 : 1 | 80° | −150 .. 38 | −144 | NEMA 17 × 40 mm + SERVO42D | driven in sim (`all`); on the arm, PLAN R5 |
| `wrist_roll` | GT2 belt, 40T on 20T | 2 : 1 | 180° | ±166 | −165 | NEMA 17 pancake + SERVO42D | driven in sim (`all`); on the arm, PLAN R5 |
| `jaw_a` / `jaw_b` | MG996R pinion on two racks (b mimics a, ×−1) | 140 rad/m (pinion pitch radius 7.14 mm) | 45 mm | ±10.5 mm each | — | MG996R hobby servo, on PWM, not CAN | driven in sim (`all`, one motor on jaw_a); on the arm, PLAN R6 |

The URDF puts every effort at 5 N·m (wrist_roll 1) and every velocity at 1 rad/s (wrist_roll 2). These are
`[ESTIMATE]` placeholders, not measurements. The positive-motion sign of every axis is also `[ESTIMATE]`
(`cad/robot/frames.py`). Confirming the signs on the hardware is a task in `docs/project-log.md`: sim and real must agree on them
before any policy runs.

Since Nov 17 every joint is drivable in sim, for training and experiments (docs/project-log.md D1). The three DRIVEN joints
come first on the real arm. The wrist follows on the same bus and drivers. The gripper needs a driver of its own (see
below).

robotic-arm's CAD counts reductions as **motor turns per joint turn**. `software/control/src/robotic_arm/config.py`'s
`gear_ratio` counts the reciprocal, **joint turns per motor turn** (1/6 at base_yaw). This repo uses the CAD's
direction (motor : joint) everywhere and names the variable `reduction`.

## Motors, drivers and the bus

- **MKS SERVO42D** closed-loop stepper drivers, one per joint. Each motor's magnetic encoder has 16 384 counts per motor
  turn (`ENCODER_COUNTS_PER_REV = 0x4000`). The joint-side resolution is 16 384 × reduction counts per joint turn:
  0.0037° at base_yaw, 0.0010° at shoulder_pitch and elbow_pitch.
- **The encoders measure the motor shaft, before the reduction.** Backlash, belt stretch, printed-part compliance and
  the cycloidal drive's play are invisible to them. This is the premise of H1 and H3.
- **CAN bus** at 500 kbit/s (the MKS factory default), through a CANable / slcan-compatible USB adapter driven by
  `python-can` (`/dev/ttyACM*` on Linux).
- The protocol is in `software/control/src/robotic_arm/motor_driver.py`. Each frame is the command byte, then the
  payload, then a CRC byte, where `crc = (can_id + sum(data)) & 0xFF`. Among its commands:
  - 0x31: cumulative encoder, int48
  - 0x32: speed, RPM
  - 0xF1: status
  - 0xF3: enable
  - 0xF5: absolute move by axis, with speed (RPM), acceleration (0–255) and int24 position in encoder counts
  - 0xF6: speed mode
  - 0xF7: emergency stop. Plain by default; V1.0.9's priority form (`F7 01`) is `priority=True`, because the boards'
    firmware is not known yet
  - the V1.0.9 additions below: 0x40, 0x01, 0x38, 0x4C, 0x98, and homing (0x90, 0x91, 0x3B, 0x92)
- The package can send to every motor first and collect the replies after (`Arm.send_all`, then `Arm.collect`, or
  `Arm.request_all` for both), so a poll of 3 motors need not be 3 round trips. Every reply carries python-can's
  receive timestamp. The polling rate this allows is unmeasured. It decides the logging and control rate
  (`docs/data.md`).

### What the MKS manual (V1.0.9) adds

The manual is in `docs/papers/` and on
[github.com/makerbase-motor/MKS-SERVO42D-57D](https://github.com/makerbase-motor/MKS-SERVO42D-57D), under
`User Manual/V1.0.9`. Check command details against it, not against memory.

| command | use here |
|---|---|
| 0x31 accumulated encoder, int48, 0x4000 per motor turn | **The** joint reading. Same units as 0xF4/0xF5 targets. |
| 0x32 speed, int16 RPM | Unreliable: open issue #42 says it updates about once a second. Difference 0x31 instead. |
| 0x39 angle error, int32, 51200 = 360° | The driver's own tracking error. Log it, since it flags lost steps or stalls. The manual's DLC is inconsistent, so check on the wire. |
| 0x38 voltage / current (V1.0.9) | Log it. It is the closest thing to a torque reading. |
| 0x40 firmware version | Check first. 0x01, 0x38, 0x4C and 0x98 need **V1.0.9**. |
| 0xF5 absolute move by axis | Position commands. Target and speed can be updated mid-move (≥ V1.0.5). |
| 0xF6 speed mode | Reality-shaping adaptation (a). acc = 0 means no ramp. Open issue #33: "position debt" under load. |
| 0x8C response mode | Turn off the replies to motion commands, to save bus time. Query state with 0xF1 instead. |
| 0x01 auto-report (V1.0.9) | The driver sends a read-only value (such as 0x31) every N ms by itself, instead of being polled. Minimum period undocumented. |
| 0x98 heartbeat timeout | The motor stops if the host goes silent. Set it for every experiment. |
| 0x4A / 0x4B synchronized start | Start several joints' moves together, for reaching. |
| 0x8A bitrate | **1 Mbit/s** is supported, and so is the CANable's slcan (`-s8`). |

- **The driver's position-loop gains may not be settable.** Open issue #41 says Kp writes don't stick on V1.0.9.
  Treat the driver's loop as part of "the real" and identify it rather than tune it.
- **Bus budget.** These are estimates from frame sizes, so measure in E0. At 500 kbit/s, polling 0x31 plus an 0xF5
  command per motor fits about 190–230 Hz for **6** motors at 100 % bus load, so plan on about 100–150 Hz at a sane
  load. That is about double for the 3 DRIVEN motors, roughly the 6-motor figure with the wrist driven too, and
  double again at 1 Mbit/s. With slcan,
  request-then-wait round trips over USB likely dominate. Send all requests, then collect the replies, or use 0x01
  auto-report.
- **Adapter firmware.** slcan (now) makes python-can timestamp frames with `time.time()` after the USB/serial path.
  candleLight firmware (`gs_usb`) turns the CANable into a SocketCAN device `can0`, with **kernel receive timestamps**
  and better behaviour under load. The package takes the python-can interface as a parameter
  (`CANInterface("can0", "socketcan", bitrate=None)`; the bitrate is then set by `ip link`), and its launcher skips the
  serial-port search under `--interface socketcan`, so the software works with either firmware. This is decision D7 in
  `docs/project-log.md`.
- **Which CAN id drives which joint is not confirmed** (`cad/docs/open_issues.md` "Not confirmed"). `config.py`'s
  `JOINTS` lists all six joints with the CAD's reductions, hard limits and home angles. Its CAN ids (1–6 in chain
  order) are placeholders, and the boards' MKS firmware is not known. Its signs, at the pinned `6d5fb21` (unchanged since `748e311`): base_yaw −1,
  measured; forearm_roll and wrist_pitch −1, our call on the arm (their + jog turned the other way); the rest +1,
  placeholders. This repo keeps its own
  joint map (`src/simgap/robot/`) until E0 confirms it on the bench, and the measured values go back upstream to
  `config.py` (docs/project-log.md A4).

### The gripper's MG996R

The gripper is not on the bus. Its MG996R hobby servo takes a 50 Hz PWM position and runs its own loop.
- **No speed or acceleration setting.** It moves at its own speed, about 0.17 s/60° at 4.8 V, which is about
  44 mm/s at the jaw. The host ramps the PWM target instead.
- **No position feedback.** Without a marker on a jaw, the jaw's state is only what was commanded.
- **Its range may not cover the jaws' travel.** ±10.5 mm per jaw is ±84° at the 7.14 mm pinion. MG996Rs commonly
  turn about 120° over 1–2 ms pulses and more with wider ones, so check the unit in hand.
- **0xF7 does not reach it.** Its stop is to cut the PWM or the servo's power.
- **Stall torque** is 9.4 kgf·cm at 4.8 V and 11 at 6 V (TowerPro datasheet, unverified). That is up to about 130 N
  across both racks at the pinion.

Driving it needs its own driver (docs/project-log.md R6, D8).

## Home sensors

Each joint has a KY-003 hall switch with a magnet on the driven side. Homing turns the joint toward − until the switch
turns on. That edge is home, and the motor encoder takes it from there. The CAD places all six sensors. Their wiring to
the MKS boards' limit inputs is listed as not modelled yet (`open_issues.md` "Not modelled yet"), so check on the
bench whether each assembled joint's switch is actually wired. Without homing, each session's zero comes from OptiTrack
or from a fixed jig pose (`docs/mocap.md`).

## Known mechanical limits that shape the experiments

- **Shoulder torque.** The sim uses **6.81 N·m** (Nov 17): 0.59 N·m, the 17HS19-2004S1's rating at 2.0 A, × 21 at
  55 % efficiency. That covers the full arm's 6.5 N·m peak, barely, and only with the MKS working current at
  2000 mA (`docs/sim.md`, E0). `cycloidal_drive.md` §7 estimates the drive at **5.2–6.1 N·m practical**: 0.45 N·m × 21 at
  55–65 % efficiency. It is not backdrivable. Measured on the URDF in MuJoCo 4.0.1, the peak static gravity torque
  over the shoulder × elbow range is:
  - full arm, wrist joints at 0: **6.5 N·m** at the shoulder (at shoulder 48°, elbow 33°), 2.1 N·m at the elbow
  - nothing past `elbow_link` (the roll drive's stator still on it): **2.5 N·m** at the shoulder, 0.14 N·m at the elbow
  - a 50 g marker plate in place of the forearm: 2.6 N·m at the shoulder

  The full arm can exceed what the shoulder holds. This drives the "what is mounted past the elbow" decision in
  `docs/project-log.md`. Masses come from the CAD (PETG at 1.27 g/cm³, motors at datasheet or estimated values), so they are
  themselves estimates.
- **Elbow belt load.** The 5:1 gearbox puts about 1.9 N·m on the elbow's 20T, unchecked against the belt's rating
  (`open_issues.md`). The test commands keep elbow accelerations moderate.
- **Designed backlash.** The cycloidal drive's output pins give **≈ ±0.38°** at the shoulder
  (`cycloidal_drive.md` §1.3). This is the size of effect H1 expects the encoders to miss. The belt joints' play is not
  estimated anywhere.
- **The base tips** in stretched poses unless it is screwed down (`open_issues.md`, "The base stands free over part
  of the arm's range only"). Bolt or clamp it to the table for every session.
- **Self- and table-collision.** The joint limits keep the arm off itself only with the elbow folded up to shoulder
  level, and they do not keep it off the table: the dashboard's saved limits reach 7 cm below it. Every run is
  checked pose by pose against the meshes before it moves (`simgap.record.safety`, `docs/experiments.md` E0 step 5).

## Mass breakdown (URDF, kg)

| base_link | shoulder_link | upper_arm_link | elbow_link | forearm_link | wrist_pitch_link | wrist_roll_link | jaws |
|---|---|---|---|---|---|---|---|
| 1.498 | 1.580 | 1.651 | 0.773 | 0.622 | 0.443 | 0.152 | 2 × 0.011 |

The total is 6.74 kg, of which 5.25 kg turns with base_yaw. The URDF loads directly in MuJoCo 4.0.1: 8 joints, 9
meshes (17k–52k vertices on each of the seven links, 2.5k on each jaw), no actuators. MuJoCo turns each
`<limit effort>` into a joint torque cap, so the URDF's 5 N·m placeholder caps the simulated shoulder below what the
full arm needs (`docs/sim.md`, "What the Nov 17 spike measured").
