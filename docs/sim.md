# Simulation

## Stack

The simulation runs on **MuJoCo Playground 1.0.1**, pinned exactly: `playground[rl]==1.0.1`. That brings:
- MuJoCo 4.0.1
- MuJoCo Warp 4.0.1 (warp-lang 1.18.0)
- RSL-RL 5.4.2 for PPO
- PyTorch 2.13.0

It needs Python 3.13.

- **Why 1.0.1.** Playground 1.0 (Nov 6, 2026) rewrote the library on PyTorch + MuJoCo Warp + RSL-RL. The proposal cites
  the RSS 2025 JAX/MJX + brax version, which survives frozen as 0.2.0 in the repo's `rss2025/` folder. 1.0.1 was chosen
  for three things:
  - official CPU training, so small envs train on the desktop, which has no CUDA
  - an SO-101 low-cost-arm example, with sim, real and sysid packages
  - PyTorch, like ASAP's code

  The report cites the Playground paper and states the version used.
- **Fallback.** If 1.0.1 blocks progress, use 0.2.0 from `rss2025/uv.lock` (mujoco 3.16, jax 0.12, brax). Only
  `src/simgap/sim/` and the `sim` extra change.
- **Private API.** The env registry is `mujoco_playground._src.rl.env_registry`. Anything under `_src` can change in a
  patch release, so bump the pin only on purpose, with the tests green.

| where | PyTorch | sync |
|---|---|---|
| Fedora desktop (AMD GPU, no CUDA) | 2.13.0+cpu | `uv sync --extra sim --extra cpu --extra robot` |
| BU SCC (NVIDIA) | 2.13.0+cu130 | `uv sync --extra sim --extra cuda` |

SCC's GPU nodes run NVIDIA driver 610.57.04, supporting CUDA up to 13.3. This was checked on an A40 node
(`scc-214`, gpu_c 8.6) on Nov 17, so CUDA 13 PyTorch works there.

## What the Nov 17 spike measured

These came from a scratch install of 1.0.1 with CPU PyTorch on the desktop (24 cores).

- **CPU training works.** Playground's own `SO101PickCube` trained with 64 worlds at about **2,200 env steps/s**
  (0.86 s per PPO iteration of 64 × 24 steps). Kernel compile adds about 25 s once, cached in `~/.cache/warp`. A
  single-joint env with no contacts should be faster. The 3-DOF reach at thousands of worlds belongs on SCC.
- **The arm runs in MuJoCo Warp.** This was the submodule URDF via `mujoco.MjSpec.from_file`, with the wrist joints
  deleted (welded) and three position actuators. On CPU with 64 worlds it ran at **31k physics steps/s with collisions
  off** and 16k with them on.
- **Collisions on caused spurious motion.** base_yaw drifted 0.044 rad in 1 s with zero command, from self-contact
  between neighbouring link meshes. → **Collisions stay off** (`contype = conaffinity = 0`). Every pose a run on the real
  arm passes through is checked against the meshes instead, off the table and off the arm itself
  (`simgap.sim.clearance`, `docs/experiments.md` E0 step 5).
- **The URDF's `effort` caps the joints.** MuJoCo turns `<limit effort="5">` into `jnt_actfrcrange = ±5 N·m`, which
  caps each joint's total actuator torque. That 5 N·m is robotic-arm's `[ESTIMATE]`. The shoulder needs about
  5.5–6.1 N·m to hold the full arm in these poses, so **with the full arm the simulated shoulder falls to its limit**,
  whatever the servo gain. With nothing past the elbow it holds a 0.3 rad target to 0.007 rad using 2.1 N·m. This is
  the same shortfall `docs/platform/hardware.md` predicts from the torque numbers, and it is evidence for D1 in `docs/project-log.md`. The
  cap is set **explicitly** per joint in our scene code from the best capacity estimate, never inherited silently.
- **[3]'s servo is too soft for this arm.** Static droop is `τ_gravity / Kp`. [3]'s Kp = 30 N·m/rad droops about
  0.18 rad (10°) under the shoulder's ~5.5 N·m, while a closed-loop stepper holds position. Kp = 300 droops 0.007 rad
  on the truncated arm. Pick Kp per joint from a droop budget (≤ 0.5°) and the bandwidth the real joint reaches in E0,
  then set D for critical damping.
- **URDF import defaults.** MuJoCo's URDF defaults include `fusestatic = true`: bodies with no joint, such as the
  base or the welded wrist links, are merged into their parent and lose their names. Add sites before compiling, or
  turn it off.

## Building the model

In Playground 1.0 a scene is a Python function that returns a `mujoco.MjSpec`, as in
`mujoco_playground/robots/so101/sim/scene.py`. So there is **no generated MJCF file**: `src/simgap/sim/scene.py`
builds the arm from the submodule URDF on every run.

- `scene.arm(variant)` is the arm alone, for envs to attach to their own scene. Its names are unprefixed.
- `scene.world(variant, target=False)` puts the arm on a floor at the origin, with lights, and names everything
  inside the arm `arm/…` (`ATTACHMENT_PREFIX`). `target=True` adds the reach target: a mocap body with a sphere that
  touches nothing.
- `uv run python -m simgap.sim.view` (or `simgap.sim.scene --view`) drives the arm by hand in MuJoCo's viewer,
  through the command ramp below: drag the `goal/<joint>` sliders under Control. `--variant truncated`,
  `--variant all` (every joint, the jaw in metres) and `--target` also work. `simgap.sim.scene --save-xml <path>`
  writes the compiled XML, for inspection only.

`scene.arm(variant)`:
1. `MjSpec.from_file(third_party/robotic-arm/cad/robot/arm.urdf)`, with the mesh paths made absolute so the spec
   still compiles after it is attached elsewhere. The URDF's one equality is the jaw mimic, jaw_b = −jaw_a. `all`
   keeps it, named `jaw_mimic`, and the other variants delete it.
2. **Variant.** The default is still `full` (`constants.DEFAULT_VARIANT`), because the S3 envs are built on it. D1
   was decided Nov 17 for the full arm with the wrist locked. The same day we unlocked the wrist for training
   and experiments (docs/project-log.md), so the default and the envs move to `all` in S6.
   - `all`: every link and every joint. The `tip` site is at `tool0`. 5.25 kg turns with base_yaw, the same as
     `full`.
   - `full`: delete the wrist and jaw joints, which welds those links to the elbow. The `tip` site is at `tool0`.
     5.25 kg turns with base_yaw.
   - `truncated`: delete `forearm_link` and everything past it. Add a 50 g tip plate body at the forearm interface
     (forearm_link's frame on `elbow_link`), with the `tip` site at its origin. 4.06 kg turns with base_yaw. It stays
     buildable, for comparison.
3. **Motors** on the joints `constants.MOTORS[variant]` names: `base_yaw`, `shoulder_pitch` and `elbow_pitch`
   (`DRIVEN`) on every variant, plus `forearm_roll`, `wrist_pitch`, `wrist_roll` (`WRIST`) and `jaw_a` (`GRIPPER`) on
   `all`. Each is a `position` actuator (gain Kp, bias −Kp and −D), with the target limited to the joint's range.
   Per joint: `armature`, `damping`, `frictionloss`, and the torque cap as the joint's `actfrcrange`, which
   overwrites the URDF's effort placeholder. All come from `src/simgap/sim/constants.py`. These are the simulated
   joint of `docs/methods.md`.
   - **The gripper** is one MG996R turning a pinion between two racks, so it gets one motor, on `jaw_a`, in metres
     and newtons. `jaw_b` has no motor and no numbers of its own: the mimic carries it. MuJoCo's default equality
     (time constant 0.02 s) let jaw_b sag 0.57 mm off −jaw_a under its own 11 g. The mimic is stiffened to 0.004 s
     (two timesteps) and `solimp` (0.95, 0.99), which keeps it within 0.03 mm, moving or still.
4. Collisions off on every geom. `timestep = 0.002`, `implicitfast` integrator. Policy at 50 Hz (10 substeps).
   With no contacts the gripper closes on nothing: it is a joint with mass, not a grasp.

Target sampling belongs to the reach env, not the scene; the clearance check (`simgap.sim.clearance`) builds its
own copy of the `all` arm with the meshes kept, since the URDF importer drops geoms that collide with nothing.

## The command path and the gains (S2)

**Why it is needed.** S1's servo took each new target as a jump. A jump asks for far more torque than the cap, so the
joint accelerates at full torque, cannot brake in time, and overshoots: 96 % of a 0.5 rad shoulder move on the
truncated arm and 205 % on the full arm, where base_yaw also rang 26 times. The real MKS driver never sees a jump. In
position mode (0xF5) it ramps the motor to the target at the commanded speed and acceleration (manual V1.0.9 §9.1).

**What the sim does now** (`src/simgap/sim/actuator.py`). Every target, from a policy or a viewer slider, goes
through the same path as on the real arm:
1. `Ramp`: a trapezoidal profile per joint toward the goal, capped at that joint's speed and ramp as robotic-arm's
   dashboard saved them (`actuator.session_caps`; the jaw has caps of its own, below). It turns around within the
   cap when the goal moves behind it, and stops on the goal.
2. `servo_ctrl`: the ramp's position plus (D/Kp)·its velocity, so the servo's force is Kp·(r − q) + D·(ṙ − q̇).
   Without this feedforward a joint at 60 °/s trails its ramp by 1.4–2.1°. *[ours]*: [3]'s Eq. 1 has no feedforward.
3. The position servo of `scene.py`.

**The caps are the dashboard's** (our call, Dec 7: "no joint should move faster than the speeds saved in
dashboard", "ramps should be exactly from the dashboard as well"). `session_caps` reads robotic-arm's
`arm_settings.json` at the pinned commit as a file, so SCC needs no motor package, and the real arm sends the same
numbers with every 0xF5 (`simgap.robot.arm`): the saved normal speed, down to a whole motor RPM, and the saved board
ramp `acc`, which raises the speed 1 RPM every (256 − acc) × 50 µs at the motor (manual V1.0.9 §9.1). At the Dec 7
settings, acc 1 and 15 °/s (30 °/s on the wrist) everywhere:

| joint | speed | acc 1 at the joint |
|---|---|---|
| base_yaw | 15 °/s (15 RPM) | 78.4 °/s² |
| shoulder_pitch | 14.86 °/s (52 RPM) | 22.4 °/s² |
| elbow_pitch | 14.93 °/s (56 RPM) | 20.9 °/s² |
| forearm_roll, wrist_pitch | 30 °/s | 104.6 °/s² |
| wrist_roll | 30 °/s | 235.3 °/s² |

Until Dec 7 every joint shared 60 °/s and 200 °/s² from `configs/limits.toml` (wrist_roll 235.3, its slowest ramp).
The policies trained before then (S3, S4, S7) learned that faster arm, so they are retrained under these caps before
they run on the arm.

- **The gripper has no driver ramp.** The MG996R takes a PWM position and moves at its own speed, about 44 mm/s at the
  jaw (0.17 s/60° at 4.8 V through the 7.14 mm pinion). The host ramps its target under the `[gripper]` caps,
  20 mm/s and 200 mm/s² (`configs/limits.toml`, all that file holds now), and the sim's `Ramp` does the same.
- `session_caps(joints=...)` gives each joint its own caps, in that order; without joints, the three DRIVEN joints'.

**Where the full arm can hold itself** (`actuator.holdable`). Each joint's gravity load must stay within 80 % of its
cap, which leaves the rest for accelerating, and the tip at least 5 cm above the table. That holds in **68 % of the
shoulder × elbow range** (on a 120 × 120 grid; 67.4 % on the 48 × 48 grid below). No pose needs more than the
shoulder's 6.81 N·m outright: the worst (shoulder 48°, elbow 33°) needs 6.47 N·m, 95 % of it, so it holds but cannot
move from there. The 20 % headroom rules out forward lean with the elbow raised (past shoulder 25° only an elbow below
9° is left), and 14 % of the range puts the tip below 5 cm. From shoulder −88° to −7°, the whole elbow range is
usable. The reach env samples targets inside this region, and every pose a real run passes through is checked against it
(E0 step 5).

**With the wrist free** (`all`), where the arm can hold itself depends on the wrist too. Measured over a 48 × 48
shoulder × elbow grid and the wrist's whole range:
- **The wrist matters little to the shoulder.** It moves the shoulder's gravity load by at most ±0.36 N·m, 5 % of the
  cap. The worst pose over every wrist angle needs 6.52 N·m (96 %), against 6.48 with the wrist at 0. The elbow
  peaks at 2.11 N·m (2.06).
- **The wrist's own loads are small.** forearm_roll and wrist_pitch carry up to 0.18 N·m, 11 % of their 1.62 N·m.
  wrist_roll carries 0.007 N·m of its 0.29. Through the mimic the two jaws' weights cancel.
- `holdable(model, q, prefix, data, joints=DRIVEN, free=())` now checks **every motor** the model has, so on `all`
  the wrist joints too. `q` gives the angles of `joints`. Every other joint keeps its angle in `data` (0 in a fresh
  `MjData`), so an env's hold pose for the wrist comes in that way, or as part of `q` with `joints=MOTORS["all"]`.
  With the wrist at 0, `all` holds exactly where `full` does: 67.4 % of the range.
- **`free=WRIST`** is for a policy that moves the wrist. The pose must hold at every combination of 7 angles across
  each wrist joint's range (`FREE_GRID`; against a 13-point grid, it finds the worst shoulder load to within
  0.01 N·m and the lowest tip to within 6 mm). That leaves **64.1 %** of shoulder × elbow. The gravity part alone
  leaves 75.2 %, against 77.2 % with the wrist at 0. The rest is the tip: in 22 % of the range, some wrist pose puts
  `tool0` below 5 cm. One call costs 1.9 ms, against 0.015 ms with nothing free.

**Gains** (`constants.py`), tuned for the full arm over that region. Sysid fits damping and friction, which start at
zero; E0 revisits Kp and D.

| joint | Kp (N·m/rad) | D (N·m·s/rad) | armature (kg·m²) | torque cap (N·m) | ω_n at the largest inertia |
|---|---|---|---|---|---|
| base_yaw | 300 | 12.95 | 2.45e-4 | 3.19 | 7.4 Hz |
| shoulder_pitch | 700 | 22.70 | 3.00e-3 | 6.81 | 9.8 Hz |
| elbow_pitch | 300 | 6.99 | 2.73e-3 | 6.48 | 13.7 Hz |
| forearm_roll | 30 | 0.523 | 1.09e-4 | 1.62 | 18.3 Hz |
| wrist_pitch | 30 | 0.477 | 1.09e-4 | 1.62 | 20.0 Hz |
| wrist_roll | 2 | 0.0233 | 8.0e-6 | 0.29 | 27.4 Hz |
| jaw_a (N/m, N·s/m, kg, N) | 100 | 2.96 | 0 | 116 | 10.8 Hz |

- **Kp** keeps gravity droop within 0.5° in the holdable region: the shoulder carries up to 5.45 N·m there
  (5.45 / 700 = 0.45°), the elbow up to 2.06 (0.39°). base_yaw has no gravity load: 300 until E0. The wrist uses the
  same budget over its whole range: 0.18 N·m on forearm_roll and wrist_pitch (0.35° at 30), 0.007 on wrist_roll
  (0.2° at 2). The jaw carries no net load, so its Kp only sets a bandwidth like the others'.
- **D** is critical damping at the largest link inertia each joint sees in that region (0.139, 0.181 and 0.038 kg·m²),
  plus the armature. Everywhere else, and on the lighter truncated arm, the joint is overdamped, so it never rings. A
  test checks these inertias against the compiled model, so a submodule bump can't leave D stale.
  - The wrist joints' inertia depends only on the joints past them: 2.17e-3, 1.79e-3 and 5.96e-5 kg·m² at most over
    the wrist's range. The jaw's is both jaws, 21.9 g.
  - **With the wrist free**, the driven joints see 1.3 %, 2.2 % and 6.7 % more than they were tuned for, where the
    arm holds whatever the wrist does. D was left as it is: that leaves damping ratio 0.97 or more there, which
    overshoots a step by about 4e-6 of its size.
- **Armature.** Rotor inertia × reduction², with typical NEMA 17 rotors (68 g·cm² for 48 mm, 54 for 40 mm, about
  20 for the wrist_roll pancake). The MG996R's motor and gear train are undocumented, so the jaw gets no armature, and
  its sim is the jaws' 22 g alone. That is surely too light, but the ramp keeps the jaw slow and nothing touches it.
- **Torque cap.** Holding torque × reduction × drive efficiency. The 48 mm motors (base_yaw, shoulder) use
  **0.59 N·m**, the 17HS19-2004S1's rating at 2.0 A, the motor robotic-arm's CAD names for the shoulder (set Nov 17;
  `cycloidal_drive.md` §7 assumed 0.45). **It holds only with the MKS working current at 2000 mA**, an E0 check. The
  40 mm motors (elbow, forearm_roll, wrist_pitch) use a typical 0.40 N·m and the pancake a typical 0.16 N·m. Belt
  90 %, planetary 80 %, cycloidal 55 % (the low end of §7's 55–65 %). The jaw's 116 N is the MG996R's stall torque at
  4.8 V (9.4 kgf·cm, datasheet) through the pinion at 90 %. With the jaw's Kp it is never reached.
- The rotor inertias are typical NEMA 17 values, and the 40 mm and pancake motors' torques are too. Datasheets
  replace them.

**What the tests show** (`tests/test_scene.py`, `tests/test_actuator.py`):
- Goal jumps on every joint of the full arm, inside the holdable region: the joint passes its goal by at most 0.38°
  (gravity droop included), trails its ramp by at most 0.45°, ends within 0.34°, and moves the other joints by at most
  0.35°. Peak torque is 71 % of the shoulder's cap.
- The heaviest holdable pose holds within 0.5°. The worst pose of the whole range holds with 0.53° of droop.
- **The cap acts on `qfrc_actuator`, not `actuator_force`.** On a raw 0.5 rad jump (no ramp), `actuator_force` is
  the servo's uncapped demand, over 10× the cap. Anything that logs simulated motor torque reads `qfrc_actuator`.
- With gravity off and every motor told to hold, nothing moves (< 1e-6 rad in 1 s).
- MuJoCo Warp on CPU matches C MuJoCo to 1e-3 rad over 0.5 s, for a step command and for the capped shoulder. On
  `all`, with a step on every joint and the jaw mimic in play, it matches to 1e-6.
- At shoulder 67°, elbow 33°, the full arm's `tool0` is at the table surface (z = 0). The joint limits don't keep the
  full arm off the table; `holdable` and, on the real arm, the clearance check do.
- On `all`, goal jumps across most of each wrist joint's range, and on the jaw, pass the goal by at most 0.16° or
  0.06 mm. They trail the ramp by at most 0.32° or 0.07 mm, and end within 0.15° or 0.01 mm. Every other joint stays
  within its 0.5° droop budget of its target, though a wrist_pitch sweep swings forearm_roll's droop from one side to
  the other: the load on it turns around. A shoulder move with the wrist stretched out ahead passes its goal by 0.25°.
  No joint reaches its cap. jaw_b stays within 0.02 mm of −jaw_a.

## Environments

Built in S3 (`src/simgap/sim/tasks.py`, `components.py`, `train.py`):

| env id | task | where it trains |
|---|---|---|
| `ArmJointTrack-<joint>`, `…-DR` | One joint follows a reference; the others hold `HOLD_POSE`. Used for every single-joint method comparison. | desktop CPU |
| `ArmReach3`, `ArmReach3-DR` | The tip goes to a target that a holdable pose reaches. | SCC (desktop: smoke runs) |
| `ArmReachPose`, `ArmReachPose-DR` | The tip goes to a target position **and orientation**, on the `all` arm: six joints driven, the gripper held. Sim only (docs/project-log.md S7). | SCC (desktop: smoke runs) |
| `ArmReachPoseDash`, `…-DR` | `ArmReachPose` under the real arm's rules: the dashboard's limits, its preset as a start, safe targets, and less wiggle (docs/project-log.md P2). | SCC (desktop: smoke runs) |
| `ArmReachPoseDash10`, `…-DR` | The same, with the policy deciding 10 times a second. The policy that runs on the arm (`posedash_v4b_dr_s0`). | SCC (desktop: smoke runs) |
| `ArmDeltaAction-<…>` | ASAP's delta action model (`docs/methods.md`): reset to recorded real states, replay recorded actions. Not built yet. | desktop or SCC |

`<joint>` is each controlled joint of the default variant: `base_yaw`, `shoulder_pitch`, `elbow_pitch`. The tracking
and 3-DOF reach tasks take the controlled joints from the scene's actuators, never a fixed three, so a variant with
more driven joints switches over with `--env_overrides='{"variant": "<name>"}'`. `ArmReachPose` always builds on
`all` and drives `tasks.POSE_JOINTS`.

**Shared by all of them.**
- The scene: a floor at z = 0 (the table top), with `scene.arm(variant)` attached under `arm/`. 2 ms physics,
  `implicitfast`, 50 Hz policy, 10 s episodes.
- Actions are **absolute joint targets** (`ArmReachPoseDash`'s are joint speeds instead, below): a policy output in
  [−1, 1] maps onto each joint's allowed range. Task-level processors can't see features, so a residual on the
  reference isn't clean in reaf, and absolute targets carry straight over to the real arm's 0xF5.
- Every target goes through `components.RampCommands`, a device-layer processor that runs every physics substep. It
  is the batched torch twin of `actuator.Ramp` plus `servo_ctrl`, and a test checks it against them. Each world's ramp
  restarts from its measured angles after a reset. Each joint ramps under its own caps, `session_caps(joints=…)`:
  the same for the DRIVEN joints, while wrist_roll's acceleration cap is 235.3 °/s².
- Observations go to one group, `policy`, which both actor and critic read. PPO: ELU MLPs with observation
  normalisation, initial action std 0.3.

**Streaming targets makes the driver lag, so the policy has to lead.** The ramp, like the MKS driver as modelled,
re-plans on every new target and decelerates to stop on it. Targets 20 ms apart are too close for it to reach speed:
commanding the reference's next value trails by 1.3° on average (p99 5.5°) at up to 60 °/s. A fixed 100 ms lead gets
0.56°, and a learned policy can adapt its lead to the motion. E0 checks how the real driver behaves under streamed
0xF5 (`docs/experiments.md`, step 4b), because this assumption shapes every tracking result.

**`ArmJointTrack-<joint>`.**
- Reference (`components.ReferenceDevice`): r(t) = c + Σ A_i sin(ω_i t + φ_i), two sines (one, a quarter of the
  time, which covers [3]'s 20°, 2.5 s test). Amplitudes 3–30°, periods 1.5–8 s, scaled to stay under 90 % of the
  speed and acceleration caps and inside the joint's tracking range. It is read off the sim clock. At reset the
  tracked joint starts on it, moving with it.
- Tracking range (`tasks.track_range`): around `HOLD_POSE`, where the full arm can hold itself with the other joints
  held, 0.05 rad inside every edge: base_yaw ±92°, shoulder −101° to 8°, elbow −41° to 138°.
- Hold pose for the untracked joints: base_yaw 0, shoulder −0.3 rad, elbow 0.8 rad.
- Observation (14): the reference 20–200 ms ahead minus θ (10), the error now, θ, θ̇, the last action.
- Reward: exp(−e²/σ²) with σ = 2° and with σ = 0.5°, minus 0.05 × (Δaction)². Metric: mean |error| in degrees.
- Runner: 256 worlds, (128, 128) MLPs, 200 iterations of 24 steps: about 5 minutes on the desktop CPU, at
  ~4,500 env steps/s.
- **First training (Nov 17, seed 0, `runs/track_<joint>[_dr]_s0`).** All six converge within ~100 iterations. These
  are the trainer's own numbers: the median over the last 40 iterations of the episode-mean |error|, with the
  stochastic policy, in the task's own sim (DR runs in randomized worlds). A deterministic evaluation script is still
  to be written (A1). For scale, commanding the reference 100 ms ahead gets 0.56°.

  | joint | nominal: mean \|error\| | DR: mean \|error\| (p90 over iterations) |
  |---|---|---|
  | base_yaw | 0.25° | 0.30° (7.9°: occasional bad episodes) |
  | shoulder_pitch | 0.14° | 0.30° (0.38°) |
  | elbow_pitch | 0.16° | 0.35° (0.44°) |

  base_yaw nominal ran 400 iterations. Its reward peaked around iteration 100–160 and slipped slightly after, hence
  the 200 default.

**`ArmReach3`.**
- Targets and start poses come from `tasks.reach_bank`: 4096 random poses that `actuator.holdable` accepts (base_yaw
  within ±1.6 rad), with their tip positions. Every target is reachable without leaving the holdable region. The
  target moves every 2–4 s.
- Observation (15): θ, θ̇, tip-to-target, target, the last action.
- Reward: closeness with 10 cm and 2 cm kernels. Penalties for each joint's gravity load past 80 % of its cap
  (measured from `qfrc_bias`, weight 5), for the tip below 5 cm (weight 50), and for the action rate. Metrics: final
  distance, and the hold-margin penalty.
- Runner: 4096 worlds, (256, 256, 128) MLPs, 1500 iterations (147M env steps). On the desktop, smoke-run it with
  `--overrides='{"nworld": 64, "max_iterations": 5}'`. On SCC a run takes 7–16 min, depending on the GPU
  (`docs/scc.md`).
- **First training (Nov 17, SCC, seeds 0–2, `runs/reach3[_dr]_s<seed>`, the `full` variant, robotic-arm pin
  `e138052`).** The later pin `8092565` moved link masses by ≤ 4 g. All six converge. The
  fine-reach term levels off by iteration 750–1000, and mean return flattens with it. The hold-margin and below-table
  penalties stay near zero. As in the tracking table, these are the trainer's own numbers: the median over the last
  40 iterations, with the stochastic policy, in the task's own sim.

  | | reach_fine per step (2 cm kernel), seeds 0 / 1 / 2 | reach_fine at iteration 100 | distance at the episode's last step |
  |---|---|---|---|
  | nominal | 0.361 / 0.372 / 0.368 | 0.10–0.14 | 12.5–12.9 cm |
  | DR | 0.343 / 0.319 / 0.321 | 0.06–0.12 | 12.6–13.4 cm |

  - `Metrics/distance` is a weak score. It is read at the episode's last step (`reduce="last"`), and the target moves
    every 2–4 s, so it includes tips still on their way to a new target. It plateaued by iteration ~100, while
    reach_fine kept rising.
  - reach_fine is a time average over the whole episode, transits included.

  **Settled error** (`simgap.sim.evaluate`, Nov 17, under pin `8092565`): the median tip distance after a 5 s hold,
  over 512 readings per policy, at the seed-0–2 checkpoints `model_1499.pt`.

  | policy | in the nominal sim: median (p90) | in randomized sims (`ArmReach3-DR`): median (p90) |
  |---|---|---|
  | nominal | 5.9–6.3 mm (12.8–14.1) | 9.2–9.5 mm (18.3–22.0) |
  | DR | 5.8–6.4 mm (12.4–17.0) | 6.9–7.9 mm (15.2–19.0) |

  - Every policy settles within about 6 mm in the nominal sim. The 12.5 cm above was transit.
  - DR costs nothing in the nominal sim. In randomized sims it holds up better: 7–8 mm against 9–10 mm.
  - That is the first sim-to-sim check (S5) that M1 does what it is for.

**`ArmReachPose`** (S7 in docs/project-log.md, Nov 17). The 3-DOF reach plus an orientation, so that the wrist has a job.
- The arm: the `all` variant. The policy drives `POSE_JOINTS`, the three DRIVEN joints and the wrist's three. The
  gripper's motor holds the jaws at 0, half open: there is nothing to grasp, and the sim has no contacts.
- Why full orientation, not only a pointing direction: the tip site sits on wrist_roll's axis, 12.4 cm out, and its
  z axis is that axis, pointing out of the gripper. wrist_roll therefore moves neither the tip nor its pointing
  direction, only the roll about it. With a pointing target alone, wrist_roll would be redundant. With full
  orientation, six joints meet a six-number target.
- Targets and start poses come from `tasks.pose_bank`: 4096 random poses of the six joints that `actuator.holdable`
  accepts (base_yaw within ±1.6 rad, the wrist anywhere in its range), with the tip's position and orientation in
  each. Every target is reachable. Two random targets differ by a median of 125° in orientation.
- The target moves every 4–7 s (`POSE_RESAMPLE`), position and orientation together. That is longer than ArmReach3's
  2–4 s because the wrist's rolls span 332°. At the session caps, a move between two bank poses takes a median
  2.9 s, 47 % take over 3 s and 19 % over 4 s. For ArmReach3 it is 1.8 s, and 3 % take over 3 s.
- In the viewer the target carries a long orange bar back along −z, where the gripper should lie, and a short blue
  one along +x for the roll.
- Observation (36): θ and θ̇ for all six joints, tip-to-target, the target, the target's orientation, the rotation
  still to go (R_target R_tipᵀ), the last action. Orientations are given as two frame axes (6 numbers each), which
  is continuous, unlike Euler angles or a rotation vector near 180°.
- Reward: ArmReach3's penalties, plus position and orientation terms. They come in one of three designs
  (`tasks.POSE_REWARDS`, chosen with `--env_overrides='{"reward": "<name>"}'`). θ is the angle of the rotation between
  tip and target, and d the distance. Both are scored on one scale, 1 rad = 10 cm (`POSE_SCALE`), about what turning
  the wrist does to the tip 12 cm out.
  - `v2`, as v2 trained:
    - closeness exp(−θ²/σ²) at σ = 57°, 17° and 5.7°, and exp(−d²/σ²) at 10 cm and 2 cm
    - minus 0.5 per rad of θ
  - `symmetric`:
    - three kernels each: 57°, 17° and 5.7° (`ORIENT_SIGMA`), and 10, 3 and 1 cm (`REACH_SIGMA`)
    - minus 0.5 per rad of θ and 5 per m of d
  - `joint`:
    - one coarse kernel each (57°, 10 cm) and both linear terms
    - two terms that score position and orientation together, as a product: (3 cm, 17°) and (1 cm, 5.7°), weight 2
      each, so that neither half pays alone
  - The default is `symmetric`, the v3 sweep's winner (below).
  - Metrics: final distance, final angle, and the hold-margin penalty.
- Runner: ArmReach3's, run for 3000 iterations (295M env steps) and saved every 250. On SCC that takes 20 min on an
  L40S or H200, and about 40 min on an A40.
- DR: as ArmReach3's, with the wrist's damping and friction scaled to its caps ("Domain randomization" below).
- **v1 (Nov 17, `runs/pose_s<seed>` on SCC) failed on orientation.** It had 2–4 s holds, σ = 57° and 8.6° only, and
  no linear term.
  - Seed 0 settled a median 11.6 mm from its targets, but 31° off in orientation (p90 70°). Holding targets 10 s
    instead of 5 changed nothing (33°).
  - Over training, the fine orientation reward fell from 0.07 to 0.01 while the fine position reward rose from 0.01
    to 0.26. The policy gave orientation up and spent the wrist on position.
  - Two causes. Targets often moved before the wrist could get there. And between 15° and 40° neither kernel had any
    gradient, so the policy gained nothing by turning the gripper the last 30°. v2 is the design above.
- **v2 (Nov 17–18, `runs/pose2[_dr]_s<seed>`, the design above) failed the other way.** Orientation trains: the fine
  term rose from 0.35 to 0.48. Position never does: reach_fine stays at 0.01, against v1's 0.26. Settled error,
  seeds 0 and 1, nominal: 98–120 mm from the target (p90 33–39 cm), and 1.9–2.2° off in orientation (p90 4–5°).
  - Near a target pose, turning the gripper 10° costs about 1.2 in orientation reward, while moving the tip 1 cm
    closer gains about 0.06.
  - So once the gripper points right, every move that would fix the position is punished. Orientation has three
    kernels and a linear term, and position has two kernels and no linear term.
  - v1 and v2 are the two ends of one trade-off. Neither is a usable pose reach.
- **v3 (Nov 18): one scale for both halves.** The sweep, nominal seed 0, settled error (median, p90):

  | design | position | orientation |
  |---|---|---|
  | `symmetric`, from scratch (`runs/pose3_sym_s0`) | 12.4 mm (32.5) | 6.4° (20.1) |
  | `joint`, from scratch (`runs/pose3_joint_s0`) | 13.1 mm (41.5) | 8.5° (24.2) |
  | `symmetric`, fine-tuning v1's policy 1500 iterations (`runs/pose3_ft_s0`) | 14.7 mm (38.8) | 8.0° (23.4) |

  `symmetric` became the default, and trained three seeds each, nominal and DR (`runs/pose3_sym[_dr]_s<seed>`).
  Settled error at `model_2999.pt`, median over seeds 0–2:

  | policy | in the nominal sim | in randomized sims (`ArmReachPose-DR`) |
  |---|---|---|
  | nominal | 11.6–12.4 mm, 6.4–7.2° | 17.0–19.9 mm, 9.2–9.9° |
  | DR | 12.5–13.8 mm, 7.1–8.5° | 14.4–15.2 mm, 7.7–9.2° |

  - The pose reach settles about 2× farther from its targets than ArmReach3 (12 mm against 6), with the
    orientation within 6–9°. The p90 is 3–4 cm and 20–30°: some targets are still reached poorly.
  - DR shows ArmReach3's pattern. It costs about 1 mm and 1° in the nominal sim, and in randomized sims it holds 14–15 mm
    where nominal drifts to 17–20 mm.

**`ArmReachPoseDash`** (docs/project-log.md P2, Dec 8). `ArmReachPose` as the real arm may run it. The observation is
`ArmReachPose`'s, but the action is each joint's speed (below). Its Nov 18 policies could not have resumed here anyway: the arm's URDF has changed since (the
Dec 5–6 pins flipped three joints' axes, the shoulder's and wrist_roll's among them, and moved link origins). On
today's model those policies miss by a median 60 cm and 150°, with or without the old caps. So `ArmReachPoseDash`
trains from scratch. What changes (`tasks.DASH_*`):
- **Where each joint may go** (`tasks.dash_bounds`). Every joint is inside the dashboard's saved Min / Max as well as
  the URDF's range. base_yaw stays within ±92° as before, and wrist_roll within ±70° of its preset (the every-joint set's
  span: at +100 the gripper came within 9 mm of the forearm).
- **The real arm's preset is in reach.** It lies past the URDF's placeholder range on two joints: the shoulder at URDF
  −134.4° against −120, and wrist_roll at 178.9° against ±166. Those two take the dashboard's range instead, in the
  sim's model too (`scene.arm(ranges=...)`, `tasks.DASH_WIDEN`). The other tasks keep the URDF's ranges.
- **Safe targets** (`tasks.pose_dash_bank`). Every target is holdable and clear: 5 cm off the table, 1 cm between
  parts (`simgap.sim.clearance`). On Dec 8, 82 % of draws passed, at 25 ms each, so the bank holds 2048 targets.
- **Time to get there.** At the dashboard's speeds, a move between bank poses takes a median 6.6 s, 9.4 s at p90 and
  12 s at most. So a target stays 10–14 s, and an episode runs 30 s.
- **Starts where the arm parks.** Half the episodes start at the dashboard's preset, the rest at bank poses.
- **Less wiggle.** `ArmReachPose-DR`'s policy (`pose3_sym_dr_s0`), on the arm model and the caps it was trained on,
  settles its tip a median 15 mm and 9.6° from the target, yet its joints still move at a median 14 °/s (p90 22) over
  the 2 s before each reading: it chatters in place (Dec 8).
  - **First try, not enough.** Absolute targets through a 0.1 s low-pass, an action-rate penalty of −0.5 (from
    −0.01), and a `still` term of −2 per (rad/s)² of joint speed near the target. Its first policy
    (`posedash_dr_s0`, Dec 8) settled 33 mm and 6.4° from its targets, and still moved its joints at 9–11 °/s,
    reversing about 3 times a second, 3 cm from the target. The penalties were too weak for that chatter: −0.0022
    and −0.0003 per step, against up to 0.12 from the pose terms.
  - **Now:**
    1. The action is each joint's speed, as a share of its dashboard speed (`components.VelocityTargets`). The
       target moves by action × speed × 20 ms per step, inside `dash_bounds`, and the driver's ramp follows it. An
       action of 0 holds the target still, so to wiggle a policy has to keep flipping its action. A reset world's
       target starts at its joint angles. The real arm's loop moves its target the same way (docs/project-log.md P4).
    2. The action-rate penalty stays −0.5. Like every reward term it is scaled by the 20 ms step.
    3. The `still` term is −2 per (rad/s)², weighted by how close the tip is to its target (3 cm and 17° kernels
       together). At −20 (`posedash_v2_*`, Dec 8) the wiggle fell to a median 4.7 °/s with the angle at 3.2°, but
       the tip hovered 71 mm from its targets: exploration noise moves the arm under speed actions, so the target's
       neighbourhood always cost, and all four runs plateaued by iteration 500 of 3000.
    4. A speed action under 0.2 counts as 0 (`VelocityTargets(deadzone=)`, `tasks.DASH_DEADZONE`), in sim and on the
       arm alike. At −2 and no dead zone (`posedash_v3_*`, Dec 8) the three DR runs settled 40–43 mm and 4.3–4.8°
       from their targets, and still went back and forth at a median 5.6–6.9 °/s, reversing about 1.7 times a second.
       The driver's gentle ramp makes a small correction land late and overshoot. Under the dead zone a move is at
       least a fifth of the dashboard's speed, and anything smaller holds still. Alone it did little: `v4a`, seed 2,
       settled 39 mm and 5.1° off and wiggled at 6.0 °/s.
    5. The policy decides 10 times a second (`ArmReachPoseDash10`, `tasks.DASH_SLOW_DT` = 0.1 s), so the ramp has
       time to settle between decisions. `v4b`, seed 0 (`posedash_v4b_dr_s0`, 800 iterations: as much wall time as
       3000 at 50 Hz, and more simulated time), settles a median 30 mm and 4.1° off (p90 69 mm, 9.6°) with a median
       3.1 °/s of wiggle. We chose it, after its video, as the DR policy for everything (Dec 8).
       `tasks.decide_every` runs it in the 50 Hz task with each action held five steps, for `evaluate` and `video`:
       the same physics, since the speed, the ramp and DR's delay all act per substep. P4's loop does the same.
- `simgap.sim.evaluate` now reports the wiggle with the settled error. It holds `ArmReachPoseDash`'s targets 14 s.

**Switching the other tasks to the all-joints variant** (S6 in docs/project-log.md). `ArmReachPose` did two of the changes:
`RampCommands` takes per-joint caps, and `_randomization` scales damping and friction to each wrist joint's cap. Still
to do before `variant="all"` is trusted for the tracking and 3-DOF reach tasks:
- `tasks.track_range` and `tasks.reach_bank` pass `joints=controlled_joints(variant)` to `holdable`, and the bank
  probably `free=C.WRIST` too.
- `ReferenceDevice` and `ReachResetter` write `jaw_b = −jaw_a` (`C.MIMIC`) wherever they set qpos, if they drive the
  jaw. `ArmReachPose` leaves both jaws at 0.
- `HOLD_POSE` gains wrist entries. Today they default to 0.
- The jaw's ramp caps are in m/s, which `session_caps(joints=…)` already returns, once a task drives the jaw.

**Training.** `python -m simgap.sim.train --env=<id> --device=cpu|cuda --logdir=runs/<run>/` registers our tasks,
then hands off to Playground's `mujoco_playground.rl.rsl_rl.train.main`, so its flags work unchanged: `--seed`,
`--overrides` (runner config), `--env_overrides` (task arguments), `--resume_path`, `--wp_kernel_cache_dir`.
Registration uses Playground's private `_src.rl.env_registry` (see "Private API" above).

**Watching a policy.** `python -m simgap.sim.play --env=<id> --device=cpu --resume_path=runs/<run>/model_<n>.pt`
opens Playground's viewer in the browser, at localhost:8080. It has no authentication and listens on every
interface. Its native window (`--gfx=`) crashes inside MuJoCo Studio's renderer on the desktop (Nov 17). The Policy
panel switches checkpoints live. In `ArmJointTrack`, a translucent green sphere (the ghost) shows where the tip would
be with the joint on its reference, set every step by `ReferenceDevice`. It touches nothing.

**Evaluating a reach policy.** `python -m simgap.sim.evaluate --env=<id> runs/<run>/model_<n>.pt [...]` gives the
settled error, which the trainer's metrics don't:
- Each target is held 5 s (`--hold`), longer than any move takes at the session caps.
- The error is read 3 control steps before each target moves, with the policy's mean action, in 256 worlds over one
  10 s episode: 512 readings.
- It reports the median, mean and p90 of the tip's distance to the target, and for `ArmReachPose` of the angle
  between their orientations.
- A `-DR` id runs in randomized worlds. It takes about 20 s per checkpoint on the desktop CPU.
- `ArmReachPose` holds each target 10 s by default (one per episode): its slowest moves take over 4 s.
  `ArmReachPoseDash` holds 14 s, over its 30 s episode: two readings per world.
- It also reports the wiggle: the arm's joints' mean speed over the 2 s before each reading, when a settled arm
  should be still.

**Filming a policy.** `MUJOCO_GL=egl python -m simgap.sim.video --env=<id> runs/<run>/model_<n>.pt --out <file>.mp4
[--gif] [--still T]`:
- It runs the task in one world with the policy's mean action, each target held `--hold` s (4 by default), for
  `--seconds` (16).
- It renders every control step offscreen in a scene dressed for slides: two-tone links, a gradient sky, a quiet floor,
  and the target's orientation bars.
- The output is H.264 MP4 at 50 fps, which Google Slides, PowerPoint and browsers play, plus an optional looping GIF.
  1920 × 1080 with `--width`/`--height`.
- It needs EGL (any GPU with Mesa or NVIDIA drivers) and no display. The native viewer (`--gfx=`) crashes on the
  desktop, but this works there.

**Figures for slides** (`simgap.analysis`, Nov 18). Both write to `runs/presentation/` by default and read the
training runs under `--runs`. A chart or shot whose runs are missing is skipped with a note.
- `python -m simgap.analysis.figures [--only …]` makes the charts, 1600 × 900 PNGs in the dataviz reference palette:
  - the reach's settled error and its learning curve
  - single-joint tracking
  - the pose-reach reward designs and their training curves
  - where the arm can hold itself, and the reach targets in 3D
  - SCC training speed, and four headline numbers
- Every number in them is computed from the runs, the job logs copied next to them (`<run>.log`) and the model.
  - Settled errors come from `simgap.sim.evaluate`, cached in `runs/presentation/settled.json` by checkpoint and its
    modification time.
  - The first full run evaluates 19 checkpoints, about 7 min on the desktop CPU.
- `MUJOCO_GL=egl python -m simgap.analysis.renders [--only …]` makes the videos and stills, in `simgap.sim.video`'s look:
  - the pose reach and the 3-DOF reach
  - the three reward designs side by side
  - 25 arms in parallel
  - a ghosted multi-reach still
  - gripper close-ups

  It takes about 10 min.

## Domain randomization

The `-DR` tasks apply M1 (`docs/methods.md`), redrawn per world every episode:
- **Model terms**, through reaf's `DomainRandomizationResetter` with `trigger="reset"`. Link masses ×[0.8, 1.2] and
  CoM ±5 mm, actuator Kp and Kd ×[0.7, 1.3], and armature ×[0.5, 2], over bodies, actuators and DoFs named `arm/…`.
  Joint damping [0, 0.5] N·m·s/rad and friction loss [0, 0.3] N·m on the controlled DRIVEN joints. On a controlled
  wrist joint, both ranges are scaled by its cap over base_yaw's: ×0.51 for forearm_roll and wrist_pitch, ×0.09 for
  wrist_roll (`docs/methods.md`). The jaws get none until E0 on the gripper.
- **Command delay** of 0–40 ms: reaf's `StochasticSubstepCommands`, ahead of the ramp in the device layer.
- **Backlash play** of 0–0.5°: `RampCommands`' `deadband`. The target the ramp follows moves only once the command has
  pushed through the play.
- **Angle observation noise** with σ = 0.05° (uniform ±0.087°), on every observation built from θ.

The S5 sim-to-sim check tunes these ranges.

## System identification

1.0 ships `mujoco.sysid` and a worked example, `mujoco_playground/tasks/sysid/so101/`. It fits each joint's
armature, frictionloss and stiffness to recorded trajectories (`sysid.ParameterDict`, `sysid.ModelSequences`). This
project uses it on E1 training trials to centre the M1 randomization ranges, and to check whether the nominal
Kp/D/armature are plausible. Converting our `.npz` logs to `ModelSequences` is a small loader, after
`tasks/sysid/so101/data_loader.py`.
