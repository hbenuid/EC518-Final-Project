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
  between neighbouring link meshes. → **Collisions stay off** (`contype = conaffinity = 0`). The joint limits and the
  safe box keep the arm clear (`docs/experiments.md`).
- **The URDF's `effort` caps the joints.** MuJoCo turns `<limit effort="5">` into `jnt_actfrcrange = ±5 N·m`, which
  caps each joint's total actuator torque. That 5 N·m is robotic-arm's `[ESTIMATE]`. The shoulder needs about
  5.5–6.1 N·m to hold the full arm in these poses, so **with the full arm the simulated shoulder falls to its limit**,
  whatever the servo gain. With nothing past the elbow it holds a 0.3 rad target to 0.007 rad using 2.1 N·m. This is
  the same shortfall `docs/hardware.md` predicts from the torque numbers, and it is evidence for D1 in `PLAN.md`. The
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
  through the command ramp below: drag the `goal/<joint>` sliders under Control. `--variant truncated` and `--target`
  also work. `simgap.sim.scene --save-xml <path>` writes the compiled XML, for inspection only.

`scene.arm(variant)`:
1. `MjSpec.from_file(third_party/robotic-arm/cad/robot/arm.urdf)`, with the mesh paths made absolute so the spec
   still compiles after it is attached elsewhere. Delete the jaw mimic equality.
2. **D1 variant.** The default is `full` (`constants.DEFAULT_VARIANT`): D1 was decided Nov 17 for the full arm with
   the wrist locked (PLAN.md).
   - `full`: delete the wrist and jaw joints, which welds those links to the elbow. The `tip` site is at `tool0`.
     5.25 kg turns with base_yaw.
   - `truncated`: delete `forearm_link` and everything past it. Add a 50 g tip plate body at the forearm interface
     (forearm_link's frame on `elbow_link`), with the `tip` site at its origin. 4.06 kg turns with base_yaw. It stays
     buildable, for comparison.
3. **Motors** on `base_yaw`, `shoulder_pitch`, `elbow_pitch`: `position` type (gain Kp, bias −Kp and −D), with the
   target limited to the joint's range. Per joint: `armature`, `damping`, `frictionloss`, and the torque cap as the
   joint's `actfrcrange`, which overwrites the URDF's 5 N·m placeholder. All come from `src/simgap/sim/constants.py`.
   These are the simulated joint of `docs/methods.md`.
4. Collisions off on every geom. `timestep = 0.002`, `implicitfast` integrator. Policy at 50 Hz (10 substeps).

The safe box and target sampling belong to the reach env, not the scene.

## The command path and the gains (S2)

**Why it is needed.** S1's servo took each new target as a jump. A jump asks for far more torque than the cap, so the
joint accelerates at full torque, cannot brake in time, and overshoots: 96 % of a 0.5 rad shoulder move on the
truncated arm and 205 % on the full arm, where base_yaw also rang 26 times. The real MKS driver never sees a jump. In
position mode (0xF5) it ramps the motor to the target at the commanded speed and acceleration (manual V1.0.9 §9.1).

**What the sim does now** (`src/simgap/sim/actuator.py`). Every target, from a policy or a viewer slider, goes
through the same path as on the real arm:
1. `Ramp`: a trapezoidal profile per joint toward the goal, capped at the session's **60 °/s and 200 °/s²**
   (`configs/limits.toml`). It turns around within the cap when the goal moves behind it, and stops on the goal.
2. `servo_ctrl`: the ramp's position plus (D/Kp)·its velocity, so the servo's force is Kp·(r − q) + D·(ṙ − q̇).
   Without this feedforward a joint at 60 °/s trails its ramp by 1.4–2.1°. *[ours]*: [3]'s Eq. 1 has no feedforward.
3. The position servo of `scene.py`.

The real arm gets the same caps as each 0xF5 move's speed and `acc`, converted through the reduction. `acc` raises the
speed 1 RPM every (256 − acc) × 50 µs:

| joint | 60 °/s at the motor | 200 °/s² at the motor | MKS `acc` |
|---|---|---|---|
| base_yaw | 60 RPM | 200 RPM/s | 156 |
| shoulder_pitch | 210 RPM | 700 RPM/s | 227 |
| elbow_pitch | 225 RPM | 750 RPM/s | 229 |

**Where the full arm can hold itself** (`actuator.holdable`). Each joint's gravity load must stay within 80 % of its
cap, which leaves the rest for accelerating, and the tip at least 5 cm above the table. That holds in **68 % of the
shoulder × elbow range**. No pose needs more than the shoulder's 6.81 N·m outright: the worst (shoulder 48°, elbow
33°) needs 6.47 N·m, 95 % of it, so it holds but cannot move from there. The 20 % headroom rules out forward lean with
the elbow raised (past shoulder 25° only an elbow below 9° is left), and 14 % of the range puts the tip below 5 cm.
From shoulder −88° to −7°, the whole elbow range is usable. The reach env samples targets inside this region, and the E0 safe box must sit inside it too.

**Gains** (`constants.py`), tuned for the full arm over that region. Sysid fits damping and friction, which start at
zero; E0 revisits Kp and D.

| joint | Kp (N·m/rad) | D (N·m·s/rad) | armature (kg·m²) | torque cap (N·m) |
|---|---|---|---|---|
| base_yaw | 300 | 12.95 | 2.45e-4 | 3.19 |
| shoulder_pitch | 700 | 22.70 | 3.00e-3 | 6.81 |
| elbow_pitch | 300 | 6.99 | 2.73e-3 | 6.48 |

- **Kp** keeps gravity droop within 0.5° in the holdable region: the shoulder carries up to 5.45 N·m there
  (5.45 / 700 = 0.45°), the elbow up to 2.06 (0.39°). base_yaw has no gravity load: 300 until E0.
- **D** is critical damping at the largest link inertia each joint sees in that region (0.139, 0.181 and 0.038 kg·m²),
  plus the armature. Everywhere else, and on the lighter truncated arm, the joint is overdamped, so it never rings. A
  test checks these inertias against the compiled model, so a submodule bump can't leave D stale.
- **Armature.** Rotor inertia × reduction², with typical NEMA 17 rotors (68 g·cm² for 48 mm, 54 for 40 mm).
- **Torque cap.** Holding torque × reduction × drive efficiency. The 48 mm motors (base_yaw, shoulder) use
  **0.59 N·m**, the 17HS19-2004S1's rating at 2.0 A, the motor robotic-arm's CAD names for the shoulder (set Nov 17;
  `cycloidal_drive.md` §7 assumed 0.45). **It holds only with the MKS working current at 2000 mA**, an E0 check. The
  40 mm elbow motor uses a typical 0.40 N·m. Belt 90 %, planetary 80 %, cycloidal 55 % (the low end of §7's 55–65 %).
- The rotor inertias are typical NEMA 17 values, and the 40 mm motor's torque is too. Datasheets replace them.

**What the tests show** (`tests/test_scene.py`, `tests/test_actuator.py`):
- Goal jumps on every joint of the full arm, inside the holdable region: the joint passes its goal by at most 0.38°
  (gravity droop included), trails its ramp by at most 0.45°, ends within 0.34°, and moves the other joints by at most
  0.35°. Peak torque is 71 % of the shoulder's cap.
- The heaviest holdable pose holds within 0.5°. The worst pose of the whole range holds with 0.53° of droop.
- **The cap acts on `qfrc_actuator`, not `actuator_force`.** On a raw 0.5 rad jump (no ramp), `actuator_force` is
  the servo's uncapped demand, over 10× the cap. Anything that logs simulated motor torque reads `qfrc_actuator`.
- With gravity off and every motor told to hold, nothing moves (< 1e-6 rad in 1 s).
- MuJoCo Warp on CPU matches C MuJoCo to 1e-3 rad over 0.5 s, for a step command and for the capped shoulder.
- At shoulder 67°, elbow 33°, the full arm's `tool0` is at the table surface (z = 0). The joint limits don't keep the
  full arm off the table; `holdable` and the safe box do.

## Environments

| env id | task | where it trains |
|---|---|---|
| `ArmJointTrack-<joint>` | One joint follows a reference trajectory window. Obs: the reference ahead, θ, θ̇, the last action. Action: a position target. Reward: tracking error and action rate. Used for every single-joint method comparison. | desktop CPU |
| `ArmReach3` | Move the tip to a target in the safe box, with 3 joints | SCC |
| `ArmDeltaAction-<…>` | ASAP's delta action model (`docs/methods.md`): reset to recorded real states, replay recorded actions | desktop or SCC |

Pattern, from `mujoco_playground/tasks/manipulation/pick_cube/so101/task.py`:
1. The scene function.
2. An env-config function returning a `reaf` `flat_scene` environment config (devices, observations, rewards,
   resetters, randomization terms).
3. `env_registry.register(env_id, runner_cfg, env_cfg_fn)`, with runner configs modelled on
   `_src/rl/rsl_rl/env_rl_config.py`.

`python -m simgap.sim.train --env ArmReach3 --device cpu|cuda …` imports our registrations and then hands off to
Playground's own `mujoco_playground.rl.rsl_rl.train.main`, so its flags work unchanged: `--overrides`, `--logdir`,
`--wp_kernel_cache_dir`. Point `--logdir` at `runs/<run>/`.

## Domain randomization

1.0 does randomization declaratively, as environment config terms: `randomize_field` over model fields by regex,
with uniform noise, and `StochasticSubstepCommands` for control delay. The M1 ranges are in `docs/methods.md`. Check
the exact API against the installed `reaf` source when writing it. These details come from reading the source, not
from docs.

## System identification

1.0 ships `mujoco.sysid` and a worked example, `mujoco_playground/tasks/sysid/so101/`. It fits each joint's
armature, frictionloss and stiffness to recorded trajectories (`sysid.ParameterDict`, `sysid.ModelSequences`). This
project uses it on E1 training trials to centre the M1 randomization ranges, and to check whether the nominal
Kp/D/armature are plausible. Converting our `.npz` logs to `ModelSequences` is a small loader, after
`tasks/sysid/so101/data_loader.py`.
