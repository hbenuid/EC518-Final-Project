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
builds the arm from the submodule URDF on every run. `--save-xml` writes the compiled model out for inspection only.

`scene.arm(variant)`:
1. `MjSpec.from_file(third_party/robotic-arm/cad/robot/arm.urdf)`.
2. **D1 variant.**
   - `truncated`: delete `forearm_link`'s subtree, then add the tip plate's mass and a `tip` site on `elbow_link`.
   - `full`: delete the wrist and jaw joints, which welds them, and put the `tip` site at `tool0`.

   Delete the jaw mimic equality in both cases.
3. **Actuators** on `base_yaw`, `shoulder_pitch`, `elbow_pitch`: `position` type (gain Kp, bias −Kp and −D), per-joint
   `armature`, `frictionloss`, and `actfrcrange`, from `src/simgap/sim/constants.py`. These are the simulated joint of
   `docs/methods.md`.
4. Collisions off. `timestep = 0.002`, `implicitfast` integrator. Policy at 50 Hz (10 substeps).
5. For `Reach3`, a mocap `target` body and the safe-box bounds.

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
