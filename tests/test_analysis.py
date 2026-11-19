"""The presentation figures' building blocks (`simgap.analysis.figures`, `renders`): log parsing, the settled-error
cache, and the multi-arm scene. Nothing here renders, evaluates a policy, or needs training runs."""

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytest.importorskip("mujoco_playground")
pytest.importorskip("matplotlib")

from reaf.simulation.torch import flat_scene  # noqa: E402

from simgap.analysis import figures, renders  # noqa: E402
from simgap.sim import tasks  # noqa: E402

LOG = """Job 8731869 on scc-505 at Tue Nov 17 21:29:18 EST 2026: simgap.sim.train --env=ArmReach3 --logdir=runs/r
CUDA_VISIBLE_DEVICES=1   (set by the queue; never change it)
NVIDIA A100 80GB PCIe, 610.57.04
...
Finished at Tue Nov 17 21:36:20 EST 2026
"""


def test_job_logs_give_gpu_and_wall_time():
    assert figures.job_gpu(LOG) == "A100"
    assert figures.job_minutes(LOG) == pytest.approx(7 + 2 / 60)
    with pytest.raises(ValueError):
        figures.job_minutes("Job 1 on x at Tue Nov 17 21:29:18 EST 2026: still running\n")


def test_settled_cache_is_keyed_by_checkpoint_and_its_mtime(tmp_path):
    ckpt = tmp_path / "model_1.pt"
    ckpt.write_bytes(b"weights")
    cache = figures.Settled(tmp_path / "settled.json")
    cache.data[cache.key("ArmReach3", ckpt)] = {"distance_mm_median": 6.0}
    assert cache("ArmReach3", ckpt) == {"distance_mm_median": 6.0}  # a hit: nothing evaluated
    ckpt.write_bytes(b"retrained")
    assert cache.key("ArmReach3", ckpt) not in cache.data  # a new checkpoint is a miss
    assert cache.key("ArmReach3-DR", ckpt) != cache.key("ArmReach3", ckpt)


def test_multi_scene_puts_each_env_world_on_its_own_spot():
    """Two env worlds into a two-arm scene: joints copied by name, and each target moved with its arm's offset."""
    cfg = tasks.pose_env()
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = 2, "cpu", "warp"
    env = flat_scene.build_env(cfg)
    env.reset()
    sim = env.device_layer.sim
    offsets = [(0.0, 0.0), (1.0, -0.5)]
    model = renders.multi_scene(offsets, 64, 48, alpha=[0.3, 1.0])
    d = mujoco.MjData(model)
    for i, offset in enumerate(offsets):
        renders.put(model, d, i, sim.data.qpos[i], sim.data.mocap_pos[i], sim.data.mocap_quat[i], sim.mj_model,
                    offset)
    src_target = int(sim.mj_model.body("target").mocapid[0])
    for i, (x, y) in enumerate(offsets):
        expected = sim.data.mocap_pos[i, src_target].numpy() + np.array([x, y, 0.0])
        assert d.mocap_pos[int(model.body(f"w{i}/target").mocapid[0])] == pytest.approx(expected)
        for name in ("shoulder_pitch", "wrist_roll"):
            src = float(sim.data.qpos[i, sim.mj_model.joint(f"arm/{name}").qposadr[0]])
            assert d.qpos[model.joint(f"w{i}/{name}").qposadr[0]] == pytest.approx(src)
    ghost = [model.geom_rgba[g, 3] for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == "w0/upper_arm_link"]
    assert ghost and all(a == pytest.approx(0.3) for a in ghost)
