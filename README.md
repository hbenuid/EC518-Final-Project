# Closing the Sim-to-Real Gap on a Low-Cost 3D-Printed Robot Arm

BU EC518 Robot Learning final project, by Benjamin Hsu and Thanumaliyen Jayakumar. **Finished Dec 17, 2026**, when
the report ([`docs/report.pdf`](docs/report.pdf)) was submitted.

Policies trained in simulation miss their targets on real robots, and the gap is largest on low-cost arms. This
project replicates ASAP's delta action model, which corrects the simulator, on a 3D-printed six-joint arm, and
compares it with domain randomization on a 6-joint pose reach. Actuator reality shaping, which makes each real joint
behave like its simulated model, was the proposal's second method; it was dropped on Dec 8 for time (`PLAN.md` D11).

The arm's encoders sit before its belt and cycloidal reductions, so the project also asks whether the learned
correction needs ground truth. It does: the encoders stay within about 2° RMS of the simulator on every joint, while
OptiTrack motion capture puts the shoulder and elbow 5–6° away, past the encoders. So the delta model is fitted on
OptiTrack data. A model fitted on the encoders, planned at first, would have had almost nothing to correct.

On held-out pose targets, scored by OptiTrack, the nominal policy fine-tuned with the delta model settles 42 mm from
its targets, against 60 mm for the nominal policy and 63 mm for domain randomization. Motion capture is needed once,
to fit the correction. The deployed policy runs on its encoders alone.

- **Report** (Dec 17): [`docs/report.pdf`](docs/report.pdf), built from `report/`
- **Proposal**: [`docs/proposal.pdf`](docs/proposal.pdf)
- **Presentation** (Dec 9): [`docs/presentation.pdf`](docs/presentation.pdf). The deck builds with
  `runs/presentation/render.sh`, from the Google deck's download and the media beside it (both git-ignored).
- **Plan**: [`PLAN.md`](PLAN.md), as the project ended: what was done when, and what was dropped
- **Working rules** (git, uv, the submodule, hardware safety, SCC): [`AGENTS.md`](AGENTS.md)
- **The arm**: [robotic-arm](https://github.com/hbenuid/robotic-arm), pinned at `third_party/robotic-arm`. Its
  driver package, `robotic_arm`, comes in with the `robot` extra.

## Getting started

```sh
git clone --recurse-submodules https://github.com/hbenuid/EC518-Final-Project.git
cd EC518-Final-Project
uv sync --extra sim --extra cpu --extra robot   # desktop; SCC: --extra sim --extra cuda (docs/scc.md)
git config core.hooksPath .githooks             # the pre-commit hook: ruff and ty before each commit
uv run pytest                                   # includes: the arm's URDF loads in MuJoCo
uv run ruff check
uv run ty check                                 # types (pyproject.toml [tool.ty])
```

Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh` (Linux) or `brew install uv` (macOS).

The report builds with `make` in `report/`. It uses Tectonic if installed (`brew install tectonic`, as for the
proposal), otherwise latexmk, which needs the IEEE class: `sudo dnf install texlive-ieeetran` on Fedora.

## Layout

```
PLAN.md                  the plan as the project ended: milestones, tasks, decisions, risks
AGENTS.md                working rules (Claude Code reads it; they hold for people too)
docs/
  report.pdf             the final report (Dec 17), as built from report/
  proposal.pdf           the revised proposal
  presentation.pdf       the Dec 9 final presentation
  hardware.md            the arm: joints, reductions, encoders, CAN, the limits that shape the experiments
  sim.md                 Playground 1.0.1 stack, the arm's scene, environments, randomization, sysid
  methods.md             DR and the delta action model (reality shaping, dropped): what is implemented and how
  mocap.md               OptiTrack: markers, rigid bodies, NatNet, joint angles from poses
  data.md                trial log format, the one clock, train/test splits
  experiments.md         E0-E2: protocols, metrics, which question each answers
  scc.md                 training on BU SCC
  papers/                git-ignored local copies: ASAP, reality shaping, the MKS CAN manual V1.0.9
src/simgap/
  sim/                   the arm's MjSpec scene, Playground 1.0.1 environments, training entry point
  robot/                 the experiment layer over robotic_arm: the dashboard's limits, speed and ramp, e-stop
  mocap/                 NatNet client, joint angles from rigid-body poses
  record/                the recording window (policy runs, rest, sync), E1's outdated one, the logger, the sim checks
  methods/               the delta action model
  analysis/              gap decomposition, metrics, report figures
configs/                 experiment configs, TOML: E1's trials, E2's targets (splits are fixed here before recording)
scc/                     SCC job templates
tests/                   pytest; no hardware, network or GPU
report/                  final report (IEEEtran; `make` in report/)
third_party/robotic-arm/ submodule: the arm's CAD, URDF and driver (the robotic_arm package and its CLI)
data/, runs/             git-ignored: recorded trials, training outputs (runs/presentation/'s deck build script is tracked)
media/                   git-ignored: the deck, its videos, the Lab footage (media/README.md)
```
