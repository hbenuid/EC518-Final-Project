"""The arm's Playground tasks (`simgap.sim.tasks`, `components`, `train`): they build, reset where they should, and the
command path inside them matches `actuator.py`.

Environments run in MuJoCo Warp on the CPU with a few worlds. Warp compiles its kernels once (about a minute) and
caches them in ~/.cache/warp.
"""

import math

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytest.importorskip("mujoco_playground")

from reaf.simulation.torch import flat_scene  # noqa: E402

from simgap.sim import actuator, scene, tasks  # noqa: E402
from simgap.sim import constants as C  # noqa: E402
from simgap.sim.components import ReferenceDevice, ramp_step  # noqa: E402

NWORLD = 4


def build(cfg, nworld: int = NWORLD):
    cfg.sim.nworld = nworld
    cfg.sim.xpu_device = "cpu"
    cfg.sim.impl = "warp"
    return flat_scene.build_env(cfg)


# ---- the command path matches actuator.py ------------------------------------------------------------------------


def test_torch_ramp_matches_actuator_ramp():
    caps = actuator.session_caps()
    rng = np.random.default_rng(0)
    goals = np.repeat(rng.uniform(-1.0, 1.0, size=(40, 3)), 25, axis=0)  # a new goal every 50 ms, like a policy
    ref = actuator.Ramp(np.zeros(3), caps)
    pos = vel = torch.zeros(3, dtype=torch.float64)
    for goal in goals:
        expected, _ = ref.step(goal, C.TIMESTEP)
        pos, vel = ramp_step(pos, vel, torch.as_tensor(goal), caps.speed, caps.accel, C.TIMESTEP)
        assert pos.numpy() == pytest.approx(expected, abs=1e-9)


# ---- the reference ------------------------------------------------------------------------------------------------


def test_reference_stays_inside_its_range_and_the_caps():
    """Peak speed and acceleration are checked on the sampled sines (sum of A*w and A*w^2), not by differencing r:
    in float32, differencing twice over 2 ms steps out to 20 s amplifies rounding past the cap."""
    torch.manual_seed(0)
    caps = actuator.session_caps()
    low, high = -0.8, 0.3
    ref = ReferenceDevice(
        joint="j", hold={}, low=low, high=high, speed=caps.speed, accel=caps.accel, horizon=10, control_dt=0.02,
        amplitude=(math.radians(3), math.radians(30)), period=(1.5, 8.0), nworld=512, xpu_device="cpu",
    )
    ref._sample(torch.ones(512, dtype=torch.bool))
    assert (ref._a * ref._w).sum(1).max() <= 0.9 * caps.speed * (1 + 1e-6)
    assert (ref._a * ref._w**2).sum(1).max() <= 0.9 * caps.accel * (1 + 1e-6)
    dt = 0.002
    t = torch.arange(0.0, 20.0, dt)[None, :].expand(512, -1)
    r = ref.value(t)
    assert r.min() >= low and r.max() <= high
    assert ref.rate(torch.zeros(512)) == pytest.approx((r[:, 1] - r[:, 0]) / dt, abs=0.01)


# ---- task configuration ---------------------------------------------------------------------------------------------


def test_controlled_joints_come_from_the_scene():
    assert tasks.controlled_joints("full") == C.DRIVEN


@pytest.mark.parametrize("joint", C.DRIVEN)
def test_track_range_is_holdable_and_inside_the_limits(joint):
    low, high = tasks.track_range("full", joint)
    m = scene.arm("full").compile()
    lo, hi = m.joint(joint).range
    assert lo < low < tasks.HOLD_POSE[joint] < high < hi
    i = C.DRIVEN.index(joint)
    for angle in np.linspace(low, high, 25):
        q = np.array([tasks.HOLD_POSE[j] for j in C.DRIVEN])
        q[i] = angle
        assert actuator.holdable(m, q)


def test_reach_bank_holds_only_holdable_poses():
    poses, tips = tasks.reach_bank()
    assert poses.shape == (4096, 3) and tips.shape == (4096, 3)
    m = scene.arm("full").compile()
    d = mujoco.MjData(m)
    for q, tip in zip(poses[:50], tips[:50], strict=True):
        assert actuator.holdable(m, q, data=d)
        assert d.site(scene.TIP_SITE).xpos == pytest.approx(tip)
    assert tips[:, 2].min() >= C.TABLE_CLEARANCE
    assert np.abs(poses[:, 0]).max() <= tasks.BASE_YAW_SPAN


# ---- the environments -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dr", [False, True])
def test_joint_track_env_starts_on_the_reference_with_the_rest_held(dr):
    env = build(tasks.joint_track_env("shoulder_pitch", dr=dr))
    obs = env.reset().observation["policy"]
    assert obs.shape == (NWORLD, tasks.HORIZON + 4)
    if not dr:
        assert obs[:, tasks.HORIZON].abs().max() < 1e-5  # error_now: the joint starts on the reference
    sim = env.device_layer.sim
    for j in ("base_yaw", "elbow_pitch"):
        adr = sim.mj_model.joint(f"{C.ATTACHMENT_PREFIX}{j}").qposadr[0]
        assert sim.data.qpos[:, adr] == pytest.approx(tasks.HOLD_POSE[j], abs=1e-6)


def test_joint_track_env_tracks_with_a_fixed_lead():
    """Commanding the reference 100 ms ahead (obs error_ahead[4]) tracks to under a degree: the env is consistent."""
    joint = "elbow_pitch"
    env = build(tasks.joint_track_env(joint), nworld=16)
    low, high = tasks.track_range("full", joint)
    lo, hi = scene.arm().compile().joint(joint).range
    a_lo, a_hi = max(low - 0.1, lo + 0.02), min(high + 0.1, hi - 0.02)
    ts = env.reset()
    errors = []
    for _ in range(150):
        o = ts.observation["policy"]
        target = o[:, tasks.HORIZON + 1] + o[:, 4]  # joint_pos + (r(t + 100 ms) - joint_pos)
        ts = env.step({"actions": ((2 * target - a_hi - a_lo) / (a_hi - a_lo)).clamp(-1, 1)[:, None]})
        errors.append(ts.observation["policy"][:, tasks.HORIZON].abs())
    assert math.degrees(torch.stack(errors[25:]).mean()) < 1.0


def test_ghost_marks_where_the_tip_would_be_on_the_reference():
    """Driven to the end of its range farther from its reference, the joint lags it; the ghost is the tip turned by
    that lag, in every world. The reference keeps moving, so a world's lag can be small by chance: seeded."""
    torch.manual_seed(0)
    env = build(tasks.joint_track_env("shoulder_pitch"))
    o = env.reset().observation["policy"]
    low, high = tasks.track_range("full", "shoulder_pitch")
    reference = o[:, tasks.HORIZON + 1] + o[:, tasks.HORIZON]  # joint_pos + (r - joint_pos)
    away = torch.where(reference > (low + high) / 2, -1.0, 1.0)[:, None]  # the far end: at least half the range off
    for _ in range(20):
        ts = env.step({"actions": away})
    sim = env.device_layer.sim
    m, data = sim.mj_model, sim.data
    jnt = m.joint(f"{C.ATTACHMENT_PREFIX}shoulder_pitch").id
    anchor, axis = data.xanchor[:, jnt], data.xaxis[:, jnt]
    tip = data.site_xpos[:, m.site(f"{C.ATTACHMENT_PREFIX}{scene.TIP_SITE}").id] - anchor
    ghost = data.mocap_pos[:, m.body("ghost").mocapid[0]] - anchor
    lag = ts.observation["policy"][:, tasks.HORIZON].abs()  # error_now = r - q
    assert torch.linalg.norm(ghost, dim=-1) == pytest.approx(torch.linalg.norm(tip, dim=-1), abs=1e-4)

    def perpendicular(v):
        return v - (v * axis).sum(-1, keepdim=True) * axis

    a, b = perpendicular(tip), perpendicular(ghost)
    angle = torch.acos(((a * b).sum(-1) / (torch.linalg.norm(a, dim=-1) * torch.linalg.norm(b, dim=-1))).clamp(-1, 1))
    assert lag.max() > 0.1  # the test means something: a joint well off its reference
    assert angle == pytest.approx(lag, abs=0.01)  # the ghost uses the state one 2 ms substep earlier


@pytest.mark.parametrize("dr", [False, True])
def test_reach_env_starts_holdable_with_a_bank_target(dr):
    env = build(tasks.reach_env(dr=dr))
    ts = env.reset()
    obs = ts.observation["policy"]
    assert obs.shape == (NWORLD, 3 + 3 + 3 + 3 + 3)
    _, tips = tasks.reach_bank()
    target = obs[:, 9:12].numpy()
    assert all(np.abs(tips - t).sum(1).min() < 1e-5 for t in target)
    for _ in range(10):
        ts = env.step({"actions": torch.zeros(NWORLD, 3)})
    assert torch.isfinite(ts.observation["policy"]).all()
    if dr:  # masses are redrawn per world
        masses = env.device_layer.sim.model.body_mass
        assert masses.ndim == 2 and not torch.allclose(masses[0], masses[1])


def test_tasks_register_with_playground():
    from mujoco_playground._src.rl import env_registry

    from simgap.sim import train

    train.register()
    train.register()  # a second call is harmless
    for env_id in train.task_ids():
        env_registry.get(env_id)
    env = env_registry.get("ArmJointTrack-base_yaw").env_builder(nworld=2, device="cpu")
    assert env.reset().observation["policy"].shape == (2, tasks.HORIZON + 4)
