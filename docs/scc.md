# Training on BU SCC

PPO training for the 3-DOF reach (MuJoCo Playground 1.0.1: PyTorch, MuJoCo Warp, RSL-RL; `docs/sim.md`) runs on
SCC's NVIDIA GPUs. The desktop's AMD RX 9070 XT has no CUDA, but Playground 1.0.1 trains on CPU, so the single-joint
environments and every smoke test run locally.

**CUDA 13 is supported.** The `cuda` extra installs PyTorch 2.13.0+cu130. A one-minute job on Nov 17 found an A40
node (`scc-214`, gpu_c 8.6) running NVIDIA driver 610.57.04, with CUDA up to 13.3. SCC also has a `cuda/13.2`
module, but uv's wheels bring their own CUDA runtime, so no `module load` is needed.

The SSH setup (shared connection, `ssh -fN scc`, Duo) is the same as in the course homework repo,
`EC518-Robot-Learning/CLAUDE.md` "SCC basics" and "Using SCC from Claude". In short:

- Log in as `bhsu25` on `scc1.bu.edu`, project **`rlvn`**. Login nodes have no GPU.
- The home folder has a 10 GB quota that cannot be raised. Environments, caches, data and checkpoints go under
  `/projectnb/rlvn/students/$USER/`.
- GPU jobs request `-pe omp 8 -l gpus=1 -l gpu_c=8.0`, by compute capability rather than by model. Jobs are capped at
  48 h. Never change `CUDA_VISIBLE_DEVICES`.
- Claude checks the connection with `ssh -O check scc` and runs commands as `ssh -o BatchMode=yes scc '<cmd>'`. It
  never tries to log in. If no master connection is up, it asks you to run `ssh -fN scc`.

## Environment

The project is a uv project, and SCC uses the same lock file:

```sh
# once, on SCC: uv itself, with its cache and Python builds kept out of the 10 GB home
curl -LsSf https://astral.sh/uv/0.13.6/install.sh | sh
echo 'export UV_CACHE_DIR=/projectnb/rlvn/students/$USER/.uv-cache' >> ~/.bashrc
echo 'export UV_PYTHON_INSTALL_DIR=/projectnb/rlvn/students/$USER/.uv-python' >> ~/.bashrc

# per sync of the code (uv fetches Python 3.13 itself, into UV_PYTHON_INSTALL_DIR)
cd /projectnb/rlvn/students/$USER/EC518-Final-Project
uv sync --frozen --extra sim --extra cuda
```

- uv is pinned to the desktop's version, 0.13.6, which wrote `uv.lock`. SCC's own `uv/0.7.3` module is too old for it.
- The installer puts `uv` in `~/.local/bin` and adds `. "$HOME/.local/bin/env"` to `~/.bashrc`, `~/.bash_profile` and
  `~/.profile`, so both ssh commands and `bash -l` job scripts find it.
- Done for `bhsu25` on Nov 17. The user ran the install: Claude Code's auto mode blocks piping an installer to `sh`
  and editing `~/.bashrc`.

## Getting code and data there

Copy with rsync from the repo root. Never use `--delete`: checkpoints and data that exist only on SCC would go.

```sh
rsync -av --exclude .git --exclude .venv --exclude data --exclude runs --exclude logs \
  --exclude 'third_party/robotic-arm/cad/.venv' --exclude docs/papers \
  --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache \
  ./ scc:/projectnb/rlvn/students/bhsu25/EC518-Final-Project/
```

That is about 53 MB, mostly the submodule's CAD. `docs/papers` (git-ignored PDFs) and `logs/` (job output on SCC)
stay where they are.

Data for fine-tuning goes up separately into the same folder's `data/`. Results (`runs/<run>/`: checkpoints,
metrics, videos) come back with `rsync scc:... ./runs/`.

## Jobs

`scc/train.qsub` is the job template: one PPO run per job. Every argument goes to `simgap.sim.train`, which accepts
Playground's trainer flags. Warp's kernel cache goes to `/projectnb`. Submit from the repo root on SCC:

```sh
mkdir -p logs
qsub scc/train.qsub --env=ArmReach3 --logdir=runs/reach3_dr_s0 --seed=0
qstat -u bhsu25
```

Add `-t 1-N` for an array over a sweep file, as in the homework repo's `hw2/scc/train_il.qsub`.

`qsub` options given on the command line override the template's. A smoke job before a batch of runs:

```sh
qsub -N simgap_smoke -l h_rt=00:30:00 scc/train.qsub --env=ArmReach3-DR --logdir=runs/smoke_reach3_dr \
  --overrides='{"max_iterations": 30}'
```

That job took 84 s of wall time on an L40S, including the venv check and Warp's kernels. The first iteration took
2.5 s, and each one after it 0.35 s.

**Measured cost** (Nov 17). `ArmReach3` at 4096 worlds runs 1500 iterations (147M env steps) per run, with a 1 h
walltime requested (`-l h_rt=01:00:00` on the `qsub` line, over the template's 4 h). `gpu_c=8.0` lands on any of
these:

| GPU | nominal: env steps/s, wall | DR: env steps/s, wall |
|---|---|---|
| L40S | 390–400k, 7 min | 254k, 10 min |
| A40 | 220k, 12 min | 180k, 16 min |
| A100 80GB | | 183k, 15 min |

- `ArmReachPose` (6 joints, 3000 iterations, 2 h walltime requested) per iteration: L40S 0.33 s nominal and 0.42 s
  DR, A40 0.52–0.56 s and 0.69 s, A100 0.58 s nominal. That is 17–36 min per run (Nov 17–18).
- The env steps/s figures are the trainer's `Perf/total_fps`.
- DR costs about a third more. The A100 is no faster than the A40 here.
- Each run writes 42 MB: 16 checkpoints of 2.5 MB, plus its events.
- Copy a job's `logs/train.<jobid>.out` back as `runs/<run>.log`, next to the run.
