# Closing the Sim-to-Real Gap with a Learned Delta Action Model

[![CI](https://github.com/hbenuid/sim2real-delta-action/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hbenuid/sim2real-delta-action/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/media/four_policies.gif" width="800"
       alt="Four reaching policies on the same held-out target, replayed from motion capture">
  <br>
  <sub>Four policies reaching for the same held-out target on the real arm, replayed from motion capture.
  The one fine-tuned with the learned correction (Δ) settles closest.</sub>
</p>

A policy trained in simulation misses its targets on a real, low-cost robot arm. We replicate
[ASAP](https://doi.org/10.15607/RSS.2025.XXI.066)'s **delta action model**: learn from real runs a correction that
makes the simulator behave like the robot, then fine-tune the policy in the corrected simulator. On the real arm it
settles **42 mm** from held-out targets, against **60 mm** for the original policy and **63 mm** with domain
randomization.

**[Report (PDF)](docs/report.pdf)** · [Slides](docs/presentation.pdf) · [Proposal](docs/proposal.pdf)

<sub>BU EC518 Robot Learning final project, Fall 2026. Benjamin Hsu and Thanumaliyen Jayakumar.</sub>

## How it works

**1. Train in simulation.** PPO in [MuJoCo Playground](https://doi.org/10.15607/RSS.2025.XXI.020) teaches a six-joint
arm to reach a target position and orientation, with and without domain randomization (DR), under the real arm's
speed and acceleration limits.

**2. Run it on the real arm, under motion capture.** The arm's encoders sit before its belts and gearboxes, so they
can't see where the arm really is. OptiTrack can: the shoulder and elbow end up 5–6° from what the encoders report,
while the encoders agree with the simulator to within about 2°.

<p align="center"><img src="docs/media/lab_collection.gif" width="560" alt="The arm reaching under OptiTrack in the lab"></p>

**3. Learn the gap.** A small network Δ, trained with PPO on 35 minutes of real runs, adds a correction to each action
so that the simulator reproduces the real arm. Replayed runs go from 3.5° to 1.5° RMS off the real joints, and the
corrected simulator predicts each policy's real error to within a few millimeters before it runs.

<p align="center">
  <img src="docs/media/sim_vs_delta.gif" width="640"
       alt="The original policy in the original simulator (blue ghost) and the corrected one (solid)">
  <br>
  <sub>The original policy on the nine test targets, in the original simulator (blue ghost) and the corrected one
  (solid). The original simulator put it 33 mm from its targets, the corrected one 61 mm. The real arm settled 64 mm
  away.</sub>
</p>

**4. Fine-tune, then run again.** Fine-tuned in the corrected simulator, the policy learns to aim where the real tip
lands. It still runs on its encoders alone: motion capture is needed once, to fit Δ.

| Original policy | Fine-tuned with Δ |
|:---:|:---:|
| <img src="docs/media/real_nominal.gif" width="400" alt="The original policy on the real arm"> | <img src="docs/media/real_delta.gif" width="400" alt="The fine-tuned policy on the real arm"> |

<sub>The same target on the real arm. Left of each: a phone video. Right: the arm as OptiTrack sees it (orange) over
the simulator's preview (green).</sub>

## Results

Held-out targets, scored by OptiTrack. Each range spans the policy's rounds on the arm (medians per round, in mm).

| Policy | Tip to target | What its encoders reported | Jitter while holding |
|---|:---:|:---:|:---:|
| Original (nominal) | 59–67 | 26–41 | 5–13 |
| Domain randomization | 63–66 | 25–27 | 8–11 |
| DR + Δ, as in ASAP | 48–59 | 73 | 14–18 |
| **Nominal + Δ** | **36–40** | 66–71 | **3–6** |

By their encoders the original policies are close; the Δ policies aim off by what the encoders can't see. Target by
target, nominal + Δ beats the original on 6 of 7 targets (p = 0.047) and DR on 7 of 7 (p = 0.016). Domain
randomization alone did not help.

## Platform

<img src="report/figures/arm_pose_a.jpg" width="220" align="right" alt="The arm with its OptiTrack markers">

A six-joint, 3D-printed desktop arm: closed-loop NEMA 17 steppers on a CAN bus, driving the joints through belts, a
planetary gearbox and a cycloidal drive, with 19 OptiTrack markers on four rigid bodies. The simulator builds the arm
from its URDF, and every move on the real arm keeps the simulator's speed and acceleration limits. The arm's own
design, CAD and driver live in [robotic-arm](https://github.com/hbenuid/robotic-arm), pinned here as a submodule.

<br clear="right">

## Run it

```sh
git clone --recurse-submodules https://github.com/hbenuid/sim2real-delta-action.git
cd sim2real-delta-action
uv sync --extra sim --extra cpu      # Python 3.13, MuJoCo Playground 1.0.1, PyTorch (CPU)
uv run pytest                        # no hardware, network or GPU needed
uv run python -m simgap.sim.view     # drive the simulated arm by hand
```

<details>
<summary><b>Train and evaluate in simulation</b></summary>

```sh
uv run python -m simgap.sim.train --env=ArmReachPoseDash10-DR --device=cpu --logdir=runs/dr_s0 \
  --overrides='{"max_iterations": 800}'
uv run python -m simgap.sim.evaluate --env=ArmReachPoseDash10-DR runs/dr_s0/model_799.pt
```

`simgap.sim.train` takes every Playground trainer flag. The delta model is the `ArmDeltaAction` task, and fine-tuning
with it frozen is `ArmReachPoseDash10-Delta` / `-DR-Delta` ([docs/methods.md](docs/methods.md)). Training on a GPU
cluster: [docs/scc.md](docs/scc.md).
</details>

<details>
<summary><b>The real arm</b></summary>

`uv sync --extra sim --extra cpu --extra robot` adds the CAN driver and the OptiTrack client.
`uv run python -m simgap.record.window` previews each run in simulation and checks it against the table, the arm itself
and the motors' torque, then runs and records it. It stops the arm if a motor goes silent or, with OptiTrack, if the
arm comes close to the table or to itself. The safety rules are in [AGENTS.md](AGENTS.md), and the arm's setup in
[docs/platform/](docs/platform/).
</details>

<details>
<summary><b>Repository layout and checks</b></summary>

```
src/simgap/
  sim/         the arm's MuJoCo scene, built from the URDF; Playground tasks; training and evaluation
  methods/     the delta action model, and fine-tuning with it
  record/      the recording window, the policy loop on the real arm, safety checks
  mocap/       OptiTrack (NatNet) client, joint angles from rigid-body poses
  robot/       the experiment layer over the arm's driver
  analysis/    every figure and table in the report, from the recorded runs
docs/          methods, simulation, experiments, motion capture, data format, platform, project log
report/        the report's LaTeX source (`make` in report/)
configs/       experiment configs: targets and the train/test split
tests/         pytest, against a simulated bus
```

`uv run ruff check`, `uv run ty check` and `uv run pytest` run in CI on every pull request and push to `main`.
The working rules, for people and for Claude Code, are in [AGENTS.md](AGENTS.md), and how the project ran, decision
by decision, is in [docs/project-log.md](docs/project-log.md).
</details>

## Citation

```bibtex
@techreport{hsu2026sim2real,
  title       = {Closing the Sim-to-Real Gap on a Low-Cost 3D-Printed Robot Arm},
  author      = {Hsu, Benjamin and Jayakumar, Thanumaliyen},
  institution = {Boston University, EC518 Robot Learning},
  year        = {2026}
}
```

Builds on [ASAP](https://doi.org/10.15607/RSS.2025.XXI.066) (He et al., RSS 2025) and
[MuJoCo Playground](https://doi.org/10.15607/RSS.2025.XXI.020) (Zakka et al., RSS 2025). MIT licensed
([LICENSE](LICENSE)).
