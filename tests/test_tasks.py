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
    caps = actuator.session_caps()   # one cap per DRIVEN joint, as the dashboard saved them
    rng = np.random.default_rng(0)
    goals = np.repeat(rng.uniform(-1.0, 1.0, size=(40, 3)), 25, axis=0)  # a new goal every 50 ms, like a policy
    ref = actuator.Ramp(np.zeros(3), caps)
    pos = vel = torch.zeros(3, dtype=torch.float64)
    for goal in goals:
        expected, _ = ref.step(goal, C.TIMESTEP)
        pos, vel = ramp_step(pos, vel, torch.as_tensor(goal), torch.as_tensor(caps.speed), torch.as_tensor(caps.accel),
                             C.TIMESTEP)
        assert pos.numpy() == pytest.approx(expected, abs=1e-9)


# ---- the reference ------------------------------------------------------------------------------------------------


def test_reference_stays_inside_its_range_and_the_caps():
    """Peak speed and acceleration are checked on the sampled sines (sum of A*w and A*w^2), not by differencing r:
    in float32, differencing twice over 2 ms steps out to 20 s amplifies rounding past the cap."""
    torch.manual_seed(0)
    caps = actuator.session_caps(joints=("shoulder_pitch",))
    speed, accel = float(caps.speed[0]), float(caps.accel[0])
    low, high = -0.8, 0.3
    ref = ReferenceDevice(
        joint="j", hold={}, low=low, high=high, speed=speed, accel=accel, horizon=10, control_dt=0.02,
        amplitude=(math.radians(3), math.radians(30)), period=(1.5, 8.0), nworld=512, xpu_device="cpu",
    )
    ref._sample(torch.ones(512, dtype=torch.bool))
    assert (ref._a * ref._w).sum(1).max() <= 0.9 * speed * (1 + 1e-6)
    assert (ref._a * ref._w**2).sum(1).max() <= 0.9 * accel * (1 + 1e-6)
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


def test_torch_ramp_takes_per_joint_caps():
    """The pose reach's six joints have their own caps (each its dashboard ramp through its reduction): the batched
    ramp follows actuator.Ramp with the same per-joint caps."""
    caps = actuator.session_caps(joints=tasks.POSE_JOINTS)
    assert len(set(caps.accel.tolist())) > 2  # base_yaw, shoulder, elbow, the wrist pair and wrist_roll differ
    rng = np.random.default_rng(1)
    goals = np.repeat(rng.uniform(-1.0, 1.0, size=(30, 6)), 25, axis=0)
    ref = actuator.Ramp(np.zeros(6), caps)
    pos = vel = torch.zeros(6, dtype=torch.float64)
    speed, accel = torch.as_tensor(caps.speed), torch.as_tensor(caps.accel)
    for goal in goals:
        expected, _ = ref.step(goal, C.TIMESTEP)
        pos, vel = ramp_step(pos, vel, torch.as_tensor(goal), speed, accel, C.TIMESTEP)
        assert pos.numpy() == pytest.approx(expected, abs=1e-9)


def _quat(axis, angle):
    q = np.empty(4)
    axis = np.asarray(axis, float)
    mujoco.mju_axisAngle2Quat(q, axis / np.linalg.norm(axis), angle)
    return q


def test_angle_between_frames():
    """Quaternion against xmat, as the env compares the target with the tip: the rotation's angle, also near 0 and pi."""
    angles = [0.0, 1e-4, 0.3, 2.0, math.pi - 1e-3]
    axes = [[0, 0, 1], [1, 0, 0], [1, 1, 0], [0.3, -0.5, 0.8], [0, 1, 0]]
    base = _quat([0.2, 0.9, -0.4], 1.1)
    quats, mats = [], []
    for axis, angle in zip(axes, angles, strict=True):
        q = np.empty(4)
        mujoco.mju_mulQuat(q, base, _quat(axis, angle))
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, base)
        quats.append(q)
        mats.append(mat)
    f = {"q": torch.tensor(np.array(quats)), "m": torch.tensor(np.array(mats))}
    assert tasks._angle_between(f, a="q", b="m").numpy() == pytest.approx(angles, abs=1e-6)
    same = {"q": f["q"], "r": f["q"].clone()}
    assert tasks._rot_error6d(same, a="q", b="r").numpy() == pytest.approx(np.tile([1, 0, 0, 0, 1, 0], (5, 1)), abs=1e-6)


def _pose_reward(design, distance, angle):
    """A design's position and orientation reward per step, for a tip `distance` m and `angle` rad off its target."""
    terms = tasks._pose_rewards(design, target="target", tip="tip", target_rot="target_rot", tip_rot="tip_rot")
    f = {"target": [[0.0, 0.0, 0.0]], "tip": [[distance, 0.0, 0.0]], "target_rot": [[1.0, 0.0, 0.0, 0.0]],
         "tip_rot": [_quat([0, 0, 1], angle).tolist()]}
    f = {k: torch.tensor(v, dtype=torch.float64) for k, v in f.items()}
    return sum(float(t.weight * t.func(f, **t.params)[0]) for t in terms.values())


@pytest.mark.parametrize("design", tasks.POSE_REWARDS)
def test_pose_rewards_best_total(design):
    """On target, every closeness term pays its weight and the linear terms nothing: 6, or 5 for v2 as trained."""
    assert _pose_reward(design, 0.0, 0.0) == pytest.approx(5.0 if design == "v2" else 6.0)


def test_joint_pose_reward_pays_neither_half_alone():
    """The failure each earlier design fell into: orientation right with the tip 10 cm off (v2), or the tip on target
    30 deg off (v1). 'joint' pays both less than v2's reward pays its own failure."""
    for distance, angle in ((0.10, math.radians(2)), (0.01, math.radians(30))):
        assert _pose_reward("joint", distance, angle) < _pose_reward("v2", distance, angle)
        assert _pose_reward("joint", distance, angle) < 0.5 * _pose_reward("joint", 0.0, 0.0)


def test_pose_bank_holds_holdable_poses_with_their_orientations():
    poses, tips, quats = tasks.pose_bank()
    assert poses.shape == (4096, 6) and tips.shape == (4096, 3) and quats.shape == (4096, 4)
    m = scene.arm("all").compile()
    d = mujoco.MjData(m)
    for q, tip, quat in zip(poses[:50], tips[:50], quats[:50], strict=True):
        assert actuator.holdable(m, q, data=d, joints=tasks.POSE_JOINTS)
        site = d.site(scene.TIP_SITE)
        assert site.xpos == pytest.approx(tip)
        expected = np.empty(4)
        mujoco.mju_mat2Quat(expected, site.xmat)
        assert abs(np.dot(expected, quat)) == pytest.approx(1.0, abs=1e-9)  # q and -q are the same orientation
    assert tips[:, 2].min() >= C.TABLE_CLEARANCE
    assert np.abs(poses[:, 0]).max() <= tasks.BASE_YAW_SPAN


@pytest.mark.parametrize("dr", [False, True])
def test_pose_env_starts_holdable_with_a_bank_target_and_holds_the_gripper(dr):
    env = build(tasks.pose_env(dr=dr))
    obs = env.reset().observation["policy"]
    assert obs.shape == (NWORLD, 6 + 6 + 3 + 3 + 6 + 6 + 6)
    sim = env.device_layer.sim
    mocap = sim.mj_model.body("target").mocapid[0]
    _, tips, quats = tasks.pose_bank()
    for pos, quat in zip(sim.data.mocap_pos[:, mocap].numpy(), sim.data.mocap_quat[:, mocap].numpy(), strict=True):
        i = int(np.abs(tips - pos).sum(1).argmin())  # the bank entry the target came from: its orientation too
        assert np.abs(tips[i] - pos).sum() < 1e-5 and abs(np.dot(quats[i], quat)) == pytest.approx(1.0, abs=1e-5)
    for _ in range(25):
        ts = env.step({"actions": torch.zeros(NWORLD, 6)})
    assert torch.isfinite(ts.observation["policy"]).all()
    for jaw in ("jaw_a", "jaw_b"):
        adr = sim.mj_model.joint(f"{C.ATTACHMENT_PREFIX}{jaw}").qposadr[0]
        assert sim.data.qpos[:, adr].abs().max() < 1e-3  # held at 0, half open
    if dr:  # the wrist's damping is scaled to its cap: wrist_roll's 0.29 N*m
        dof = sim.mj_model.joint(f"{C.ATTACHMENT_PREFIX}wrist_roll").dofadr[0]
        k = C.TORQUE_CAP["wrist_roll"] / C.TORQUE_CAP["base_yaw"]
        assert sim.model.dof_damping[:, dof].max() <= tasks.DAMPING_RANGE[1] * k + 1e-6
        assert sim.model.dof_frictionloss[:, dof].max() <= tasks.FRICTION_RANGE[1] * k + 1e-6


def test_evaluate_reads_settled_errors(tmp_path, monkeypatch):
    """An untrained policy, saved and read back: one reading per world and hold, the angle for the pose reach. A 1 s
    episode of two holds: the reads cover a whole episode, and 10 s of it took 15 s."""
    from simgap.sim import evaluate

    monkeypatch.setattr(tasks, "EPISODE_SECONDS", 1.0)
    _, ppo = evaluate.runner("ArmReachPose", nworld=2)
    path = tmp_path / "model_0.pt"
    ppo.save(str(path))
    settled = evaluate.evaluate("ArmReachPose", path, nworld=2, hold=0.5)
    assert settled.angle is not None   # ArmReachPose has an orientation target
    assert settled.distance.shape == (4,) and settled.angle.shape == (4,)
    assert settled.speed.shape == (4,) and (settled.speed >= 0).all()
    assert np.isfinite(settled.distance).all() and (settled.angle >= 0).all() and (settled.angle <= 180).all()


@pytest.mark.parametrize("variant, oriented", [("full", False), ("all", True)])
def test_video_scene_matches_the_task_scene_by_name(variant, oriented):
    """simgap.sim.video copies joints and the target by name into its own scene: every joint it has must exist in the
    task's scene too, and the pose reach's target carries its orientation bars. Built only, never rendered."""
    from simgap.sim import video

    look = video.look_scene(variant, oriented, 320, 180)
    env = build(tasks.pose_env() if oriented else tasks.reach_env(variant=variant), nworld=1)
    task = env.device_layer.sim.mj_model
    for i in range(look.njnt):
        task.joint(look.joint(i).name)  # raises if missing
    assert (mujoco.mj_name2id(look, mujoco.mjtObj.mjOBJ_GEOM, "target_approach") >= 0) == oriented
    assert look.vis.global_.offwidth == 320


def test_tasks_register_with_playground():
    from mujoco_playground._src.rl import env_registry

    from simgap.sim import train

    train.register()
    train.register()  # a second call is harmless
    for env_id in train.task_ids():
        env_registry.get(env_id)
    env = env_registry.get("ArmJointTrack-base_yaw").env_builder(nworld=2, device="cpu")
    assert env.reset().observation["policy"].shape == (2, tasks.HORIZON + 4)


# ---- ArmReachPoseDash: the pose reach under the real arm's rules (docs/project-log.md P2) -------------------------------------


def test_dash_bounds_keep_the_dashboard_and_hold_the_preset():
    low, high = tasks.dash_bounds()
    dash_low, dash_high = actuator.dashboard_range(tasks.POSE_JOINTS)
    m = scene.arm(tasks.POSE_VARIANT).compile()
    assert (low >= dash_low).all() and (high <= dash_high).all()
    for i, j in enumerate(tasks.POSE_JOINTS):
        if j not in tasks.DASH_WIDEN:
            assert m.joint(j).range[0] <= low[i] and high[i] <= m.joint(j).range[1]
    preset = actuator.preset(tasks.POSE_JOINTS)
    assert (low < preset).all() and (preset < high).all()  # the real arm's preset, past the URDF's -120 shoulder
    i = tasks.POSE_JOINTS.index("wrist_roll")
    assert high[i] - low[i] == pytest.approx(2 * (tasks.WRIST_ROLL_SPAN - tasks.JOINT_MARGIN))


def test_pose_dash_bank_holds_holdable_clear_poses_inside_the_bounds():
    from simgap.sim import clearance

    poses, tips, quats = tasks.pose_dash_bank(16)
    low, high = tasks.dash_bounds()
    m = scene.arm("all").compile()
    d = mujoco.MjData(m)
    clear = clearance.Clearance(moving=tasks.POSE_JOINTS, slack_deg=0.0)
    for q, tip in zip(poses, tips, strict=True):
        assert (low <= q).all() and (q <= high).all()
        assert actuator.holdable(m, q, data=d, joints=tasks.POSE_JOINTS)
        assert d.site(scene.TIP_SITE).xpos == pytest.approx(tip)
        assert clear.measure(dict(zip(tasks.POSE_JOINTS, q, strict=True))).problem() is None
    assert quats.shape == (16, 4)


@pytest.mark.parametrize("dr", [False, True])
def test_pose_dash_env_starts_at_the_preset_and_moves_at_the_speed_it_is_given(dr):
    """Past the URDF's shoulder range: the model takes the dashboard's (DASH_WIDEN). The observation is
    ArmReachPose's. The action is joint speed: 0 holds the arm where it is, 1 moves a joint at its dashboard speed."""
    env = build(tasks.pose_dash_env(dr=dr, bank_size=16, start_share=1.0))
    obs = env.reset().observation["policy"]
    assert obs.shape == (NWORLD, 6 + 6 + 3 + 3 + 6 + 6 + 6)
    sim = env.device_layer.sim
    adr = [int(sim.mj_model.joint(C.ATTACHMENT_PREFIX + j).qposadr[0]) for j in tasks.POSE_JOINTS]
    preset = actuator.preset(tasks.POSE_JOINTS)
    assert sim.data.qpos[:, adr].numpy() == pytest.approx(np.tile(preset, (NWORLD, 1)), abs=1e-5)
    for _ in range(50):  # 1 s holding still
        ts = env.step({"actions": torch.zeros(NWORLD, 6)})
    assert np.degrees(np.abs(sim.data.qpos[:, adr].numpy() - preset)).max() < 1.0
    small = torch.full((NWORLD, 6), 0.9 * tasks.DASH_DEADZONE)
    small[:, ::2] *= -1
    for _ in range(50):  # 1 s of small speeds, inside the dead zone: still holding
        ts = env.step({"actions": small})
    assert np.degrees(np.abs(sim.data.qpos[:, adr].numpy() - preset)).max() < 1.0
    action = torch.zeros(NWORLD, 6)
    action[:, 0] = 1.0  # base_yaw at full speed, 2 s
    for _ in range(100):
        ts = env.step({"actions": action})
    moved = np.degrees(sim.data.qpos[:, adr].numpy() - preset)
    speed = np.degrees(actuator.session_caps(joints=("base_yaw",)).speed[0])
    assert 2 * speed - 3.0 < moved[:, 0].min() and moved[:, 0].max() < 2 * speed + 1.0  # minus the ramp's start
    assert np.abs(moved[:, 1:]).max() < 1.0
    assert torch.isfinite(ts.observation["policy"]).all()


def test_still_near_target_costs_only_near_the_target():
    qd = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    eye = torch.eye(3).reshape(1, 9).repeat(2, 1)
    f = {"qd": qd, "tip": torch.zeros(2, 3), "target": torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
         "tip_rot": eye, "target_rot": eye}
    cost = tasks._still_near_target(f, qd="qd", pos_a="target", pos_b="tip", rot_a="target_rot", rot_b="tip_rot",
                                    sigma_pos=0.03, sigma_rot=0.3)
    assert cost[0] == pytest.approx(1.0) and cost[1] < 1e-6


def test_the_slow_pose_dash_task_holds_each_action_five_steps_for_evaluation():
    assert tasks.decide_every("ArmReachPoseDash10-DR") == ("ArmReachPoseDash-DR", 5)
    assert tasks.decide_every("ArmReachPoseDash") == ("ArmReachPoseDash", 1)
    cfg = tasks.pose_dash_env(bank_size=16, policy_dt=tasks.DASH_SLOW_DT)
    assert cfg.sim.control_timestep == pytest.approx(0.1)
