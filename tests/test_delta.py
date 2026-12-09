"""The delta action model (M3): its data (`simgap.methods.delta_data`, `simgap.mocap.angles`) and its env
(`simgap.methods.delta`).

The env is checked on a clip the sim itself recorded: with Δ = 0 it must follow that clip, and a constant Δ must move
the joint by about Δ. Environments run in MuJoCo Warp on the CPU with a few worlds, as in test_tasks.py.
"""

import math

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")

from reaf.simulation.torch import flat_scene  # noqa: E402

from simgap.methods import delta  # noqa: E402
from simgap.methods.delta_data import bridge, savgol  # noqa: E402
from simgap.mocap.angles import pose_times  # noqa: E402
from simgap.sim import actuator, scene, tasks  # noqa: E402
from simgap.sim import constants as C  # noqa: E402

NWORLD = 4
SUB = round(C.POLICY_DT / C.TIMESTEP)


# ---- the data ------------------------------------------------------------------------------------------------------


def test_savgol_is_exact_on_a_quadratic_and_stays_off_gaps():
    dt = 0.01
    t = np.arange(40) * dt
    y = np.column_stack([3.0 + 2.0 * t - 5.0 * t**2])
    s, ds = savgol(y, dt, half=4)
    inner = slice(4, -4)
    assert s[inner, 0] == pytest.approx(y[inner, 0], abs=1e-9)
    assert ds[inner, 0] == pytest.approx(2.0 - 10.0 * t[inner], abs=1e-7)
    assert np.isnan(s[:4]).all() and np.isnan(s[-4:]).all()
    y[20, 0] = np.nan
    s, _ = savgol(y, dt, half=4)
    assert np.isnan(s[16:25, 0]).all() and np.isfinite(s[[15, 25], 0]).all()


def test_bridge_fills_short_gaps_only():
    y = np.arange(12, dtype=float)[:, None].copy()
    y[[3, 4], 0] = np.nan          # 2 long: filled
    y[7:10, 0] = np.nan            # 3 long: left
    out = bridge(y, max_gap=2)
    assert out[[3, 4], 0] == pytest.approx([3.0, 4.0])
    assert np.isnan(out[7:10, 0]).all()


def test_pose_times_put_motive_frames_on_the_least_delayed_arrival():
    motive = 100.0 + np.arange(50) / 120.0
    delay = np.random.default_rng(0).uniform(0.005, 0.15, size=50)
    delay[17] = 0.005
    arrival = np.round((motive + 1000.0 + delay) * 1e9).astype(np.int64)
    t = pose_times(arrival, motive)
    expected = np.round((motive + 1000.005) * 1e9)
    assert np.abs(t - expected).max() < 1e3   # ns


# ---- the env -------------------------------------------------------------------------------------------------------


def _sim_clip(path, seconds: float = 3.0, seed: int = 0):
    """A clip the sim recorded itself, in the clips' format: the arm from the preset toward a new target every 0.5 s
    (wrist_roll held, as the env holds it), through the driver's ramp, every state where `delta_data` puts it."""
    m = scene.arm(tasks.POSE_VARIANT, ranges=tasks.dash_ranges()).compile()
    d = mujoco.MjData(m)
    joints = delta.JOINTS
    qadr = [m.joint(j).qposadr[0] for j in joints]
    dadr = [m.joint(j).dofadr[0] for j in joints]
    act = [m.actuator(j).id for j in joints]
    q0 = actuator.preset(joints)
    d.qpos[qadr] = q0
    d.ctrl[act] = q0
    mujoco.mj_forward(m, d)
    ramp = actuator.Ramp(q0, actuator.session_caps(joints=joints))
    rng = np.random.default_rng(seed)
    low, high = tasks.dash_bounds()
    rows = round(seconds / C.POLICY_DT)
    q, qd, ctrl = np.zeros((rows, 6)), np.zeros((rows, 6)), np.zeros((rows, SUB, 6))
    goal = q0.copy()
    for k in range(rows):
        if k % 25 == 0:
            goal[:5] = q0[:5] + np.clip(rng.uniform(-0.3, 0.3, 5), low[:5] - q0[:5], high[:5] - q0[:5])
        q[k], qd[k] = d.qpos[qadr], d.qvel[dadr]
        for s in range(SUB):
            pos, vel = ramp.step(goal, C.TIMESTEP)
            ctrl[k, s] = d.ctrl[act] = actuator.servo_ctrl(pos, vel, joints)
            mujoco.mj_step(m, d)
    np.savez(path, q_real=q, qd_real=qd, q_enc=q, ctrl=ctrl, starts=np.array([0, rows]), joints=np.array(joints),
             physics_dt=C.TIMESTEP, control_dt=C.POLICY_DT)
    return q


def _build(clips):
    cfg = delta.delta_env(clips=str(clips))
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = NWORLD, "cpu", "warp"
    return flat_scene.build_env(cfg)


def _run(env, action: torch.Tensor, steps: int):
    for _ in range(steps):
        ts = env.step({"actions": action})
    arm = env.device_layer.get_device("arm")
    f = arm.get_measurements(env.device_layer.sim)
    return ts, np.degrees((f["arm/q"] - f["arm/q_real"]).numpy())


def test_with_no_delta_the_env_follows_a_clip_the_sim_recorded(tmp_path):
    _sim_clip(tmp_path / "clips.npz")
    env = _build(tmp_path / "clips.npz")
    ts = env.reset()
    assert ts.observation["policy"].shape == (NWORLD, 4 * len(delta.DELTA_JOINTS))
    steps = round(delta.DELTA_HORIZON_S / C.POLICY_DT) - 1
    ts, err = _run(env, torch.zeros(NWORLD, len(delta.DELTA_JOINTS)), steps)
    assert np.abs(err).max() < 0.2
    assert ts.reward["terms"]["track_1deg"].min() > 0.95


def test_a_constant_delta_moves_its_joint_by_about_delta(tmp_path):
    _sim_clip(tmp_path / "clips.npz")
    env = _build(tmp_path / "clips.npz")
    env.reset()
    action = torch.zeros(NWORLD, len(delta.DELTA_JOINTS))
    i = delta.DELTA_JOINTS.index("shoulder_pitch")
    action[:, i] = 0.5
    steps = round(delta.DELTA_HORIZON_S / C.POLICY_DT) - 1
    _, err = _run(env, action, steps)
    shift = math.degrees(0.5 * delta.DELTA_SCALE)
    assert err[:, i] == pytest.approx(np.full(NWORLD, shift), abs=0.5)


def test_episodes_start_only_where_every_corrected_joint_was_seen(tmp_path):
    _sim_clip(tmp_path / "clips.npz", seconds=3.0)
    with np.load(tmp_path / "clips.npz") as f:
        data = dict(f)
    rows = len(data["q_real"])
    data["q_real"][10:20, 1] = np.nan        # the shoulder unseen: no start there
    data["qd_real"][70, 5] = np.nan          # wrist_roll unseen: it is not corrected, so starts stay
    data["starts"] = np.array([0, 60, rows])  # two clips
    np.savez(tmp_path / "gaps.npz", **data)
    arm = delta.ClipArm(clips=str(tmp_path / "gaps.npz"), joints=[C.ATTACHMENT_PREFIX + j for j in delta.JOINTS],
                        corrected=[C.ATTACHMENT_PREFIX + j for j in delta.DELTA_JOINTS],
                        static=[C.ATTACHMENT_PREFIX + j for j in delta.STATIC], xpu_device="cpu")
    starts = set(arm.start_rows(steps=50).tolist())
    assert starts == set(range(10)) | set(range(60, rows - 50))   # clip 1 ends at 60: no start past row 9


# ---- fine-tuning with the frozen Δ (P7) ------------------------------------------------------------------------------


def _scene_model() -> mujoco.MjModel:
    """The pose task's scene in plain MuJoCo, as `record.policy.PreviewSim` builds it."""
    spec = tasks._base_scene(target=True, target_axes=True)
    spec.attach(scene.arm(tasks.POSE_VARIANT, ranges=tasks.dash_ranges()), prefix=C.ATTACHMENT_PREFIX,
                frame=spec.worldbody.add_frame())
    return spec.compile()


def test_torch_tip_kinematics_match_mujoco():
    from simgap.methods.finetune import TipFK

    m = _scene_model()
    d = mujoco.MjData(m)
    joints = [C.ATTACHMENT_PREFIX + j for j in tasks.POSE_JOINTS]
    fk = TipFK(m, C.ATTACHMENT_PREFIX + scene.TIP_SITE, joints, "cpu")
    rng = np.random.default_rng(0)
    q = rng.uniform(-2.5, 2.5, size=(16, 6))
    pos, mat = fk(torch.as_tensor(q, dtype=torch.float32))
    site = m.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id
    for i in range(len(q)):
        d.qpos[[m.joint(j).qposadr[0] for j in joints]] = q[i]
        mujoco.mj_kinematics(m, d)
        assert pos[i].numpy() == pytest.approx(d.site_xpos[site], abs=1e-5)
        assert mat[i].numpy() == pytest.approx(d.site_xmat[site], abs=1e-5)


def test_frozen_delta_matches_rsl_rls_inference_policy(tmp_path):
    from tensordict import TensorDict

    from simgap.methods.finetune import FrozenDelta
    from simgap.sim import evaluate

    _sim_clip(tmp_path / "clips.npz")
    wrapped, ppo = evaluate.runner("ArmDeltaAction", nworld=2, device="cpu", clips=str(tmp_path / "clips.npz"))
    torch.manual_seed(0)
    with torch.no_grad():   # a policy that is not near zero, with an observation normaliser that is not the identity
        for p in ppo.alg.actor.parameters():
            p.add_(0.3 * torch.randn_like(p))
        norm = ppo.alg.actor.obs_normalizer
        norm._mean.copy_(torch.randn_like(norm._mean))
        norm._std.copy_(0.5 + torch.rand_like(norm._std))
    ppo.save(str(tmp_path / "model.pt"))
    wrapped.close()
    obs = torch.randn(8, 4 * len(delta.DELTA_JOINTS))
    expected = ppo.get_inference_policy(device="cpu")(TensorDict({"policy": obs}, batch_size=[8]))
    assert FrozenDelta(tmp_path / "model.pt")(obs).numpy() == pytest.approx(expected.detach().numpy(), abs=1e-5)


def _constant_delta(path, action: np.ndarray) -> None:
    """A delta model's checkpoint whose mean action is `action` whatever it sees."""
    n_obs, n = 4 * len(delta.DELTA_JOINTS), len(delta.DELTA_JOINTS)
    sd = {"obs_normalizer._mean": torch.zeros(1, n_obs), "obs_normalizer._std": torch.ones(1, n_obs)}
    for i, (a, b) in zip((0, 2, 4, 6), ((n_obs, 32), (32, 16), (16, 8), (8, n)), strict=True):
        sd[f"mlp.{i}.weight"] = torch.zeros(b, a)
        sd[f"mlp.{i}.bias"] = torch.zeros(b)
    sd["mlp.6.bias"] = torch.as_tensor(action, dtype=torch.float32)
    torch.save({"actor_state_dict": sd}, path)


def test_the_policy_sees_the_encoders_while_delta_moves_the_arm(tmp_path):
    """A constant Δ on the shoulder, the policy holding still from the preset for 1 s: the shoulder ends Δ past the
    preset, while the policy's observation still reads the preset, and its tip-to-target vector is worked out from
    the preset, as the live loop does from the encoders."""
    from simgap.methods.finetune import pose_delta_env

    action = np.zeros(len(delta.DELTA_JOINTS))
    i = delta.DELTA_JOINTS.index("shoulder_pitch")
    action[i] = 0.5
    _constant_delta(tmp_path / "delta.pt", action)
    cfg = pose_delta_env(str(tmp_path / "delta.pt"), dr=False, bank_size=16, start_share=1.0)
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = NWORLD, "cpu", "warp"
    env = flat_scene.build_env(cfg)
    env.reset()
    for _ in range(10):   # 1 s at 0.1 s a step
        ts = env.step({"actions": torch.zeros(NWORLD, 6)})
    sim = env.device_layer.sim
    adr = [int(sim.mj_model.joint(C.ATTACHMENT_PREFIX + j).qposadr[0]) for j in tasks.POSE_JOINTS]
    preset = actuator.preset(tasks.POSE_JOINTS)
    moved = np.degrees(sim.data.qpos[:, adr].numpy() - preset)
    shift = math.degrees(0.5 * delta.DELTA_SCALE)
    assert moved[:, 1] == pytest.approx(np.full(NWORLD, shift), abs=0.5)
    obs = ts.observation["policy"].numpy()
    assert np.degrees(np.abs(obs[:, :6] - preset)).max() < 0.5          # joint_pos: the encoders' reading
    m = _scene_model()
    d = mujoco.MjData(m)
    d.qpos[[m.joint(C.ATTACHMENT_PREFIX + j).qposadr[0] for j in tasks.POSE_JOINTS]] = preset
    mujoco.mj_kinematics(m, d)
    tip = d.site_xpos[m.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id]
    target = env.device_layer.sim.data.mocap_pos[:, 0].numpy()
    assert obs[:, 12:15] == pytest.approx(target - tip, abs=0.005)        # tip_to_target, from the encoders' angles
