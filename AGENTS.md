# sim2real-delta-action: closing the sim-to-real gap with a learned delta action model

BU EC518 Robot Learning final project, by Benjamin Hsu and Thanumaliyen Jayakumar. It replicates two sim-to-real
methods on the low-cost 3D-printed arm from robotic-arm and compares them with domain randomization:
- ASAP's delta action model, fitted on OptiTrack data (the encoder-fitted one dropped Dec 8: `docs/project-log.md` D11)
- actuator reality shaping, dropped Dec 8 for time (`docs/project-log.md` D11)

The proposal is `docs/proposal.pdf` and the final report `docs/report.pdf`. The course ended Dec 17, when the report
was submitted. **`docs/project-log.md`** records how the project ran and where it ended: milestones, tasks,
decisions, risks. Read it before starting work, and tick its boxes as tasks finish.

This file holds the working rules. Claude Code reads it, and the rules hold for people too. It is named `AGENTS.md`
and there is no `CLAUDE.md`, as in robotic-arm. Never add a `CLAUDE.md` or `CLAUDE.local.md`, or this file stops
loading.

## Map

- `docs/project-log.md`: how the project ran, decision by decision, and where it ended
- `docs/media/`: the README's GIFs, cut with ffmpeg from the presentation's videos (git-ignored
  `media/presentation/videos/`)
- `docs/platform/hardware.md`: the arm (joints, reductions, encoders, CAN, the limits that shape the experiments)
- `docs/platform/robotic_arm.md`: using robotic-arm from here: its package, the arm's files, arm vs URDF angles, the bus
- `docs/sim.md`: the Playground 1.0.1 stack, the arm's scene, the environments, randomization, sysid, and what the
  setup spike measured
- `docs/methods.md`: what is implemented of DR, ASAP and reality shaping, and how it departs from the papers
- `docs/mocap.md`: OptiTrack markers, rigid bodies, joint angles from poses, streaming, and the arm viewer
- `docs/data.md`: the trial log format, the one clock, the splits
- `docs/experiments.md`: protocols E0–E2, metrics, which question each answers
- `docs/scc.md`: training on BU SCC
- `src/simgap/`: the code (`sim/`, `robot/`, `mocap/`, `record/`, `methods/`, `analysis/`)
- `configs/` (TOML), `scc/`, `tests/`, `report/`, and `third_party/robotic-arm/` (submodule)
- `docs/papers/` (git-ignored): local PDFs of [2], [3] and the MKS SERVO42D CAN manual V1.0.9. Source:
  github.com/makerbase-motor/MKS-SERVO42D-57D, `User Manual/V1.0.9`. Command semantics are checked against the
  manual, not against memory.

## Git workflow

- Two people push here. **Work on a branch** named `<area>/<topic>`, for example `sim/reach-env` or
  `robot/can-bus`. Open a PR to `main` with `gh pr create --base main`, and merge it with a merge commit
  (`gh pr merge <n> --merge`) once the checks below pass. Never commit to `main` directly.
- Claude commits, pushes, opens PRs or merges only when asked. An instruction to "commit" means the current branch.
- Commit subject: `<area>: what changed`. Areas: `sim`, `robot`, `mocap`, `record`, `methods`, `analysis`,
  `report`, `docs`, `tooling`, `deps`. The body says why, plus any measured number the change produced or changed
  (polling rate, gap RMS, fitted offsets).
- Before a PR: `uv run ruff check` and `uv run ty check` clean, `uv run pytest` green.

## The robotic-arm submodule

robotic-arm is the arm itself, and this repo is the course project that uses it. This repo depends on robotic-arm,
never the reverse: robotic-arm knows nothing about EC518. Decided Dec 6.
- **robotic-arm owns** the CAD (every part, the assembly), the robot description (`cad/robot/arm.urdf`, its meshes,
  and `cad/robot/markers.json`, the tracker balls glued on the arm), the motor software (the `robotic_arm` package,
  and the dashboard with its Twin) and the firmware.
- **This repo owns** the MuJoCo sim built from that URDF, the actuator model, the trained policies, the experiments,
  all the OptiTrack work (Motive bodies, streaming, logging, calibration, checking the balls against Motive) and the
  report.
- **Changes flow one way.** A change to the arm (a part, a setting, a ball's spot) is made in robotic-arm, as a branch
  and a PR into its `main`, and comes in here with a pin bump. That holds when this repo finds the error, too: if
  Motive puts a ball 3 mm off, the fix to `markers.json` is a robotic-arm PR, made from a robotic-arm session.

- `third_party/robotic-arm` is [robotic-arm](https://github.com/hbenuid/robotic-arm), pinned at a commit. Clone with
  `git clone --recurse-submodules`, or run `git submodule update --init` after a plain clone.
- **Never edit files inside the submodule from here.** A fix to the arm's URDF, CAD, driver or `config.py` is made
  in robotic-arm under its own rules (its `AGENTS.md`: a worktree, a branch, a PR), then pulled in by bumping the pin.
- Bumping the pin is a deliberate commit:
  `git -C third_party/robotic-arm fetch && git -C third_party/robotic-arm checkout <sha>`, then commit with
  `deps: robotic-arm <short-sha> - <why>`. Re-run the tests (the URDF load test checks the model still builds) and
  check the scene still builds (`docs/sim.md`). Results recorded under one pin are compared with results under another only with care: a changed
  mass or limit changes the sim.
- The simulator's model is **built in code** from the submodule's `cad/robot/arm.urdf` by `src/simgap/sim/scene.py`,
  which returns a `mujoco.MjSpec` (`docs/sim.md`). No model file is committed or hand-edited. Every sim number
  (gains, armature, force caps) lives in `src/simgap/sim/constants.py`, never inherited silently from the URDF.

## Toolchain

- **uv only, never `pip install`.** Use `uv add <pkg>` (or `uv add --optional sim <pkg>`), and commit
  `pyproject.toml` and `uv.lock`. Python is 3.13 (`.python-version`). The extras are:
  - `sim`: MuJoCo Playground **1.0.1**, pinned exactly (PyTorch + MuJoCo Warp + RSL-RL; `docs/sim.md`)
  - `cpu` / `cuda`: PyTorch 2.13.0 CPU wheels (desktop) or CUDA 13.0 wheels (SCC). These two conflict, so pick one.
  - `robot`: python-can, pyserial, natnet, and robotic-arm's driver package `robotic_arm`, installed editable from the
    submodule (`docs/project-log.md` D9)

  The desktop syncs `uv sync --extra sim --extra cpu --extra robot`. SCC syncs `uv sync --extra sim --extra cuda`.
- Bump Playground only on purpose. Our env registration uses its private `_src` registry, and a patch release can
  break it.
- Lint with `uv run ruff check`. Config is in `pyproject.toml`: lint only, no formatter. Every `zip()` takes `strict=`.
- Type-check with `uv run ty check` (Astral's checker, a locked dev dependency beside ruff, as in robotic-arm). Config
  is in `pyproject.toml` `[tool.ty]`: every rule at its default level, a warning failing the check like an error, the
  submodule left to its own repo, and MuJoCo typed as Any (it ships no type information). It is clean; keep it clean.
  Type hints stay optional: ty infers the rest. A finding is fixed in the code. A wrong one (a library typed looser
  than it runs) gets `# ty: ignore[<rule>]` with its reason on the line; ty reports one that is no longer needed.
- The git pre-commit hook (`.githooks/pre-commit`) runs both: `ruff check` on the staged `.py` files, then `ty check`
  on the whole project (a staged `pyproject.toml`, `uv.lock` or robotic-arm pin runs ty alone). A finding blocks the
  commit. Each clone turns it on once with `git config core.hooksPath .githooks`. `git commit --no-verify` skips it
  for one commit; the pre-PR checks still apply.
- Test with `uv run pytest`. Tests never touch hardware, the network or a GPU. Hardware code is tested against a fake
  bus. The suite runs in parallel, a worker per core (pytest-xdist, `pyproject.toml`); `-n0` runs it in one process,
  for `--pdb` or `-s`. A test that waits on the simulated boards in real time shares the CPU with the others, so its
  timing tolerances leave room for a busy machine.

## The real arm: safety rules

- **Claude never runs anything that moves the arm unless the user says to, for that run, in this session.** Reading
  encoders and status is fine once the user has the bus connected.
- Every script that can move a motor:
  - keeps every target inside the dashboard's saved Min / Max, and moves at the dashboard's saved normal speed and
    board ramp, never faster or steeper (our call, Dec 7: `simgap.robot.arm`)
  - checks every pose its run will pass through in sim before anything moves, and moves nothing if one fails: the
    table, the arm itself, the torque (`simgap.record.safety`)
  - with OptiTrack streaming, checks the encoders against it before anything moves, and moves nothing if a driven
    joint is more than 15° off or not seen: a motor power cut restarts the boards' counts and the homing check can
    still pass (`docs/platform/robotic_arm.md`). wrist_roll is left out while its drive slips (our call, Dec 9:
    `simgap.mocap.view.SLIPPING`)
  - while it moves, stops the run (0xF7 to every board) when a polled board answers nothing for 0.25 s, and, with
    OptiTrack, when the arm OptiTrack sees comes within 3 cm of the table or 5 mm of itself, or a joint drifts 20° from
    its encoder (`simgap.record.guard`). Stopping halts commanded motion; it cannot hold a joint that lost power.
    The recording window's "live guard" box turns that OptiTrack watch off for a run (our call, Dec 8: with
    the wrist folded, Motive misread the forearm and the gripper and stopped two runs with the arm fine). It is unticked
    by default (our call), the run's question says when it is off, and each policy trial's `meta.json` keeps `live_guard`.
  - has a `--dry-run` that prints the frames instead of sending them
  - on Ctrl+C, the recording window's STOP, or any exception, sends 0xF7 emergency stop to every mapped CAN motor and
    cuts the gripper's PWM
- **One program on the CAN adapter.** robotic-arm's dashboard is closed while a run here drives the arm: slcan does not
  lock the port, so two programs would garble each other's frames. `simgap.robot.connect` refuses while another
  program has it open.
- New motion code moves one joint, slowly, first.
- **Homing and zeroing are the user's alone**, from robotic-arm's dashboard (our rule, Dec 6). No program here
  sends 0x90 (home parameters), 0x91 (go home) or 0x92 (set zero); `robotic_arm`'s `Arm` refuses them. Nothing moves
  until the user homed all six joints in the dashboard and that homing holds: `simgap.robot.connect` calls
  `Arm.check_homing()` before any motion and writes the encoders' last readings back on the way out
  (`docs/platform/robotic_arm.md`). A dry run homes its simulated boards in a record of its own, never the user's.

## Data

- Raw recordings live in `data/` and are never committed. `docs/data.md` covers the layout, and `docs/project-log.md` says where
  the shared copy lives. Never modify a raw file. Every derived quantity is recomputed from raw.
- The train/test split is fixed in `configs/` before the data it governs is recorded. Test trials are never used to
  fit anything.
- Training outputs go in `runs/<run>/`, which is git-ignored. Results that the report cites are regenerated by a
  script in `src/simgap/analysis/` from raw data and named runs, never edited by hand.

## SCC

- Follow `docs/scc.md`. Claude never tries to log in. It checks with `ssh -O check scc`, and if no shared connection
  is up, it asks the user to run `ssh -fN scc`.
- Never use `rsync --delete` toward SCC. Keep environments, caches and data under `/projectnb/rlvn/students/$USER/`,
  never in the 10 GB home.

## Docs

- Docs describe the current state and the reasons for it. `docs/project-log.md` is the one place for dates, status and open
  decisions.
- When a measurement replaces an assumption (a CAN id, a sign, a polling rate, a backlash), update the doc that stated
  the assumption in the same commit.
- The report (`report/`, IEEEtran) builds with `make` in `report/`. `\todo{}` marks placeholders in red, and none
  remain at submission.
