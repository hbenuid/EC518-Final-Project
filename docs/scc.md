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
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'export UV_CACHE_DIR=/projectnb/rlvn/students/$USER/.uv-cache' >> ~/.bashrc
echo 'export UV_PYTHON_INSTALL_DIR=/projectnb/rlvn/students/$USER/.uv-python' >> ~/.bashrc

# per sync of the code (uv fetches Python 3.13 itself, into UV_PYTHON_INSTALL_DIR)
cd /projectnb/rlvn/students/$USER/EC518-Final-Project
uv sync --frozen --extra sim --extra cuda
```

## Getting code and data there

Copy with rsync from the repo root. Never use `--delete`: checkpoints and data that exist only on SCC would go.

```sh
rsync -av --exclude .git --exclude .venv --exclude data --exclude runs \
  --exclude 'third_party/robotic-arm/cad/.venv' \
  ./ scc:/projectnb/rlvn/students/bhsu25/EC518-Final-Project/
```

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
