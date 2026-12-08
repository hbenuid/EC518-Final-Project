"""The live policy loop (`simgap.record.policy`, PLAN.md P4): it sees what the sim's policy sees, acts as the sim
acts on it, previews in sim what the env would do, and on simulated boards drives, stops and records.

The observation test is the main guard against a loop that silently feeds the policy the wrong thing. Environments run
in MuJoCo Warp on the CPU (a minute to compile the kernels the first time); nothing touches hardware.
"""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytest.importorskip("mujoco_playground")
pytest.importorskip("robotic_arm")

from reaf.simulation.torch import flat_scene  # noqa: E402
from robotic_arm.motor_driver import Cmd  # noqa: E402

from simgap.record import policy as P  # noqa: E402
from simgap.record import recorder, safety  # noqa: E402
from simgap.robot import arm as robot  # noqa: E402
from simgap.sim import actuator, tasks  # noqa: E402
from simgap.sim import constants as C  # noqa: E402
from simgap.sim.clearance import Reading  # noqa: E402
from simgap.sim.components import VelocityTargets  # noqa: E402

PRE = C.ATTACHMENT_PREFIX


def build(cfg, nworld: int):
    cfg.sim.nworld = nworld
    cfg.sim.xpu_device = "cpu"
    cfg.sim.impl = "warp"
    return flat_scene.build_env(cfg)


SPEED = actuator.session_caps(joints=tasks.POSE_JOINTS).speed


def toward(goal, q) -> np.ndarray:
    """A speed action that brings joints q to `goal` (URDF rad), a 0.2 s time constant, within the speed caps."""
    return np.clip(5.0 * (np.asarray(goal) - np.asarray(q)) / SPEED, -1.0, 1.0)


# ---- the observation and the action are the sim's -----------------------------------------------------------------


def test_the_observation_equals_the_envs_for_the_same_state():
    """For the env's own state after each step (joints, velocities, target, the action just taken), the loop's
    observation is the env's "policy" observation, to 1e-5: every term, in the env's order.

    One subtlety, pinned here: the env reads the tip from MuJoCo's kinematics, which mj_step computes before it
    integrates, so its tip is one physics substep (2 ms) older than its joint angles: the tip at q - qd * TIMESTEP.
    The loop takes the tip at the angles it read. Moving, that is at most a fraction of a millimetre."""
    nworld = 4
    env = build(tasks.pose_dash_env(dr=False, bank_size=16, start_share=0.5), nworld)
    sim = env.device_layer.sim
    m = sim.mj_model
    qadr = [int(m.joint(PRE + j).qposadr[0]) for j in P.JOINTS]
    dofadr = [int(m.joint(PRE + j).dofadr[0]) for j in P.JOINTS]
    mocap = int(m.body("target").mocapid[0])
    site = int(m.site(PRE + "tip").id)
    kin = P.Kinematics()
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(6):
        action = rng.uniform(-1.2, 1.2, size=(nworld, len(P.JOINTS))).astype(np.float32)
        obs = env.step({"actions": torch.as_tensor(action)}).observation["policy"].numpy()
        for w in range(nworld):
            q = sim.data.qpos[w, qadr].numpy().astype(float)
            qd = sim.data.qvel[w, dofadr].numpy().astype(float)
            target = P.Target("t", tuple(sim.data.mocap_pos[w, mocap].numpy().astype(float)),
                              tuple(sim.data.mocap_quat[w, mocap].numpy().astype(float)))
            env_pos = sim.data.site_xpos[w, site].numpy().astype(float)
            env_mat = sim.data.site_xmat[w, site].numpy().astype(float).reshape(9)
            ours = P.observation(q, qd, env_pos, env_mat, target, action[w])
            assert ours.shape == obs[w].shape == (36,)
            np.testing.assert_allclose(ours, obs[w], atol=1e-5)   # the observation's terms and order
            pos, mat = kin.tip(q - qd * C.TIMESTEP)                 # the loop's arm: the env's tip, a substep back
            np.testing.assert_allclose(pos, env_pos, atol=1e-5)
            np.testing.assert_allclose(mat, env_mat, atol=1e-5)
            pos, mat = kin.tip(q)                                   # what the loop uses: within 1 mm while moving
            assert np.linalg.norm(pos - env_pos) < 1e-3


def test_the_speed_targets_are_the_envs():
    """The loop's action -> target map is VelocityTargets with ArmReachPoseDash's speeds and bounds: from the
    measured angles, every substep, clipped, an action of 0 holding still."""
    from types import SimpleNamespace

    low, high = tasks.dash_bounds()
    sim = P.PreviewSim()
    env_targets = VelocityTargets(key="ctrl", joints=[PRE + j for j in P.JOINTS], speed=SPEED.tolist(),
                                  low=low.tolist(), high=high.tolist(), xpu_device="cpu",
                                  simulation_timestep=C.TIMESTEP, deadzone=tasks.DASH_DEADZONE)
    start = actuator.preset(P.JOINTS)
    qpos = torch.zeros(1, sim.model.nq, dtype=torch.float64)
    qpos[0, sim.qadr] = torch.as_tensor(start)
    fake = SimpleNamespace(mj_model=sim.model, data=SimpleNamespace(qpos=qpos))
    env_targets.initialize(fake)
    ours = P.SpeedTargets(start)
    rng = np.random.default_rng(1)
    dz = tasks.DASH_DEADZONE
    inside, outside = np.full(6, dz - 0.01) * [1, -1, 1, -1, 1, -1], np.full(6, dz + 0.01) * [1, -1, 1, -1, 1, -1]
    actions = ([np.zeros(6), inside] + [rng.uniform(-1.5, 1.5, size=6) for _ in range(30)] + [outside]
               + [np.ones(6)] * 700)
    for a in actions:
        for _ in range(round(C.POLICY_DT / C.TIMESTEP)):
            cmd = {"ctrl": torch.as_tensor(a[None], dtype=torch.float32)}
            env_targets.process_substep_commands(fake, cmd)
        before = ours.target.copy()
        np.testing.assert_allclose(ours(a), cmd["ctrl"][0].numpy(), atol=1e-4)   # the env sums in float32
        if (np.abs(a) < dz).all():
            assert ours.target == pytest.approx(before)   # inside the dead zone: holds still
        elif a is outside:
            moved = ours.target - before   # just outside: moves at the action's own speed, not rescaled
            np.testing.assert_allclose(moved, outside * SPEED * C.POLICY_DT, atol=1e-9)
    assert ours.target == pytest.approx(high)   # clipped at the bounds


def test_the_preview_sim_moves_as_the_env_does():
    """PreviewSim (plain MuJoCo, actuator.Ramp every substep) against the env (MuJoCo Warp, RampCommands), from the
    preset, on the same actions through the same filter: within a fraction of a degree after 2 s."""
    env = build(tasks.pose_dash_env(dr=False, bank_size=16, start_share=1.0), 1)
    sim = env.device_layer.sim
    m = sim.mj_model
    qadr = [int(m.joint(PRE + j).qposadr[0]) for j in P.JOINTS]
    env.reset()
    preset = actuator.preset(P.JOINTS)
    ours = P.PreviewSim()
    assert ours.model.nq == m.nq and ours.model.nu == m.nu
    np.testing.assert_allclose(ours.model.jnt_range, m.jnt_range)
    ours.reset(preset)
    targets = P.SpeedTargets(preset)
    worst = moved = 0.0
    for k in range(100):
        a = np.array([0.8, -0.5, 0.6, 1.0, -0.7, 0.9]) * math.cos(k / 15.0) + 0.05 * math.sin(k / 3.0)
        env.step({"actions": torch.as_tensor(a[None], dtype=torch.float32)})
        ours.step(a, targets)
        worst = max(worst, float(np.degrees(np.abs(ours.q - sim.data.qpos[0, qadr].numpy())).max()))
        moved = max(moved, float(np.degrees(np.abs(ours.q - preset)).max()))
    assert worst < 0.5
    assert moved > 5.0   # it moved


def test_the_velocity_filter_settles_on_a_steady_speed():
    vel = P.VelocityFilter()
    assert vel([0.0, 1.0], 0.0) == pytest.approx([0.0, 0.0])   # no velocity at the first reading, as a reset
    for k in range(1, 40):
        v = vel([0.5 * k * 0.02, 1.0], k * 0.02)
    assert v == pytest.approx([0.5, 0.0], abs=1e-3)
    assert vel([0.5 * 39 * 0.02, 1.0], 39 * 0.02) == pytest.approx(v)   # no time passed: unchanged


def test_targets_load_from_a_pose_or_a_tip_and_keep_their_split(tmp_path):
    poses, tips, quats = tasks.pose_dash_bank(16)
    path = tmp_path / "targets.toml"
    path.write_text(f"""hold_s = 12.0
[[target]]
name = "train-00"
split = "train"
q = {poses[0].tolist()}

[[target]]
name = "test-00"
split = "test"
pos = {tips[1].tolist()}
quat = {quats[1].tolist()}
hold_s = 9.0
""")
    (train,) = P.load_targets(path, "train")
    assert train.pos == pytest.approx(tips[0]) and train.quat == pytest.approx(quats[0]) and train.hold_s == 12.0
    (test,) = P.load_targets(path, "test")
    assert test.hold_s == 9.0 and test.q is None
    with pytest.raises(ValueError, match="no targets"):
        P.load_targets(path, "train", only="test")


# ---- the preview and its check --------------------------------------------------------------------------------------


def straight(q0, q1, seconds: float, targets=None) -> P.Preview:
    """A made-up preview: the joints from q0 to q1 at constant speed."""
    n = round(seconds / C.POLICY_DT)
    s = np.linspace(0.0, 1.0, n + 1)[:, None]
    q = np.asarray(q0) + s * (np.asarray(q1) - np.asarray(q0))
    targets = targets or [P.Target("t", (0.2, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), seconds)]
    zeros = np.zeros_like(q)
    return P.Preview(targets, np.arange(n + 1) * C.POLICY_DT, q, np.zeros(n + 1, int), zeros, q.copy(),
                     np.zeros((n + 1, 3)))


def test_a_late_arm_on_the_path_matches_and_one_off_it_does_not():
    """At 15 deg/s, an arm 1 s late is 15 deg from the preview's same instant, yet on its path."""
    q0 = np.zeros(6)
    q1 = np.radians([60.0, 0, 0, 0, 0, 0])
    prev = straight(q0, q1, 4.0)
    late = np.radians([15.0 * 1.0, 0, 0, 0, 0, 0])            # where the preview was at 1 s, read at 2 s
    _, stray = prev.match(late, 2.0)
    assert stray.max() < 0.5
    off = late + np.radians([0, 12.0, 0, 0, 0, 0])             # on time along base_yaw, 12 deg off on the shoulder
    _, stray = prev.match(off, 2.0)
    assert stray[1] == pytest.approx(12.0, abs=0.1) and stray.max() > P.TRACK_DEG
    too_late = np.radians([0.0, 0, 0, 0, 0, 0])                # 4 s late: past the LAG_S window
    _, stray = prev.match(too_late, 3.5)
    assert stray.max() > P.TRACK_DEG


@pytest.fixture(scope="module")
def checker():
    from simgap.record import e1

    return safety.Checker(e1.sessions_for(), moving=P.JOINTS)


def test_the_check_measures_a_pose_every_step_deg_and_refuses_a_bad_one(checker, monkeypatch):
    """Clearance measured every STEP_DEG of motion and at each target's end; a pose too close fails the whole run."""
    from robotic_arm.settings import load

    start = P.to_urdf(load(), {j: 0.0 for j in P.JOINTS})
    prev = straight(start, start + np.radians([30.0, 0, 0, 0, 0, 0]), 2.0)
    seen = []

    def fake_worst(q):
        seen.append(q["base_yaw"])
        return Reading(0.2, "forearm_link", 0.05, ("a", "b"))

    monkeypatch.setattr(checker.clearance, "worst", fake_worst)
    check = P.check_preview(prev, checker, workers=False)
    assert check.ok, check.problems
    assert 7 <= check.poses_checked <= 8   # 30 deg in 5 deg steps, and the end
    assert np.degrees(np.diff(seen)).max() <= safety.STEP_DEG + 0.5

    monkeypatch.setattr(checker.clearance, "worst", lambda q: Reading(0.01, "jaw_a_link", 0.05, ("a", "b")))
    check = P.check_preview(prev, checker, workers=False)
    assert not check.ok and "above the table" in check.problems[0]


def test_the_check_refuses_a_pose_past_the_dashboards_limits(checker, monkeypatch):
    from robotic_arm.settings import load

    settings = load()
    start = P.to_urdf(settings, {j: 0.0 for j in P.JOINTS})
    lo, _ = checker.sessions["elbow_pitch"].box
    past = P.to_urdf(settings, {j: 0.0 for j in P.JOINTS} | {"elbow_pitch": lo - 5.0})
    monkeypatch.setattr(checker.clearance, "worst", lambda q: Reading(0.2, "forearm_link", 0.05, ("a", "b")))
    check = P.check_preview(straight(start, past, 1.0), checker, workers=False)
    assert not check.ok and any("outside the dashboard's limits" in p for p in check.problems)


def test_a_policy_asks_as_often_as_its_task_did(tmp_path):
    """v4b was trained in ArmReachPoseDash10-DR (its run's log says so): it is asked every 5th step, 0.1 s."""
    run = tmp_path / "posedash_v4b_dr_s0"
    run.mkdir()
    (run / "model_799.pt").write_bytes(b"")
    (tmp_path / "posedash_v4b_dr_s0.log").write_text("Job 1: simgap.sim.train --env=ArmReachPoseDash10-DR --seed=0\n")
    assert P.trained_env(run / "model_799.pt") == "ArmReachPoseDash10-DR"
    assert tasks.decide_every(P.trained_env(run / "model_799.pt"))[1] == 5
    assert P.trained_env(None) == P.POLICY_ENV


class Counting:
    """A stand-in policy that counts its calls and returns a new action each time, asked every `every` steps."""

    def __init__(self, every: int):
        self.every, self.calls, self.seen_last = every, 0, []

    def __call__(self, obs):
        self.seen_last.append(obs[-6:].copy())
        self.calls += 1
        return np.full(6, 0.5 if self.calls % 2 else -0.5)

    def describe(self):
        return {"checkpoint": None, "note": "test"}


def test_the_preview_holds_each_action_until_the_next_decision():
    start = actuator.preset(P.JOINTS)
    policy = Counting(5)
    prev = P.preview(policy, start, [P.Target("t", (0.2, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), 1.0)])
    assert policy.calls == 10   # 50 steps, one decision every 5
    assert (prev.action[1:6] == prev.action[1]).all() and (prev.action[6] != prev.action[5]).any()
    assert policy.seen_last[0] == pytest.approx(np.zeros(6))   # last_action: the action held before
    assert policy.seen_last[1] == pytest.approx(prev.action[1])


# ---- on simulated boards ------------------------------------------------------------------------------------------


class Toward:
    """A stand-in policy: joint speeds toward one pose, from the observed angles."""

    def __init__(self, q):
        self.goal = np.asarray(q)

    def __call__(self, obs):
        assert obs.shape == (36,) and np.isfinite(obs).all()
        return toward(self.goal, obs[:6])

    def describe(self):
        return {"checkpoint": None, "note": "test"}


def preset_deg():
    return {j: 0.0 for j in P.JOINTS}


def test_a_dry_run_drives_the_preview_and_records_every_step(tmp_path, checker, monkeypatch):
    """From the preset, a small move on simulated boards: the trial's files, every joint's zero, the loop's rate, and
    the arm stays on the preview's path."""
    from robotic_arm.settings import load

    settings = load()
    start = P.to_urdf(settings, preset_deg())
    goal = start + np.radians([6.0, 0, 0, 0, 0, 4.0])
    policy = Toward(goal)
    target = P.Kinematics().target("near", goal, hold_s=2.0, split="train")
    monkeypatch.setattr(checker.clearance, "worst", lambda q: Reading(0.2, "forearm_link", 0.05, ("a", "b")))
    prev, check = P.plan(policy, [target], preset_deg(), settings, checker, back=False, workers=False)
    assert check.ok
    session = tmp_path / "2026-12-08_e2_dry"
    with robot.connect(dry_run=True, start_deg=preset_deg()) as arm:
        sessions = {j: robot.session(j, arm) for j in P.JOINTS}
        trial = P.record(arm, sessions, policy, prev, check, session, "test", settings=settings, dry_run=True,
                         say=lambda _t: None)
        moved = arm.read_positions(["base_yaw"])["base_yaw"].deg
    assert moved == pytest.approx(6.0, abs=0.5)
    assert trial.name == "e2_pose_test_train_r1" and recorder.done(trial)
    meta = json.loads((trial / "meta.json").read_text())
    assert meta["experiment"] == "E2" and meta["split"] == "train"
    assert set(meta["joint_map"]) == set(safety.ARM_JOINTS)   # every joint's zero, the held ones' too
    assert all("zero_deg" in v for v in meta["joint_map"].values())
    assert meta["loop"]["steps"] > 50 and meta["loop"]["stray_deg_max"] < P.TRACK_DEG
    steps = np.load(trial / "policy.npz")
    assert steps["obs"].shape == (meta["loop"]["steps"], 36) and steps["goal_urdf"].shape[1] == 6
    cmd = np.load(trial / "cmd.npz")
    for j, s in sessions.items():   # every command inside the dashboard's limits, at its speed and ramp
        sent = cmd["target_counts"][cmd["joint"] == j]
        assert len(sent) == 0 or (cmd["acc"][cmd["joint"] == j] == s.acc).all()
    assert (trial / "preview.npz").exists() and (trial / "enc.npz").exists()


def test_on_the_arm_the_policy_decides_every_tenth_of_a_second(tmp_path, checker, monkeypatch):
    from robotic_arm.settings import load

    settings = load()
    policy = Counting(5)
    target = P.Target("t", (0.2, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), 1.0, "train")
    prev = P.preview(Counting(5), P.to_urdf(settings, preset_deg()), [target], moving=())   # nothing moves
    prev.moving = ()
    with robot.connect(dry_run=True, start_deg=preset_deg()) as arm:
        sessions = {j: robot.session(j, arm) for j in P.JOINTS}
        trial = P.record(arm, sessions, policy, prev, P.PreviewCheck(), tmp_path / "s_dry", "test", settings=settings,
                         dry_run=True, say=lambda _t: None)
    steps = np.load(trial / "policy.npz")
    assert 8 <= steps["decided"].sum() <= 11 and steps["decided"][0]   # 1 s: about 10 decisions, the first at once
    held = steps["action"]
    assert all((held[i] == held[i - 1]).all() for i in range(1, len(held)) if not steps["decided"][i])


def test_after_its_targets_each_joint_goes_back_to_the_start(tmp_path, checker, monkeypatch):
    """The way back (the user's call, Dec 8): one-joint moves to where the run started, checked before anything moves
    and again from where the arm stopped, logged in the run's folder."""
    from robotic_arm.settings import load

    settings = load()
    start = P.to_urdf(settings, preset_deg())
    goal = start + np.radians([8.0, 0, 0, 0, 0, 6.0])
    target = P.Kinematics().target("near", goal, hold_s=2.0, split="train")
    monkeypatch.setattr(checker.clearance, "worst", lambda q: Reading(0.2, "forearm_link", 0.05, ("a", "b")))
    policy = Toward(goal)
    prev, check = P.plan(policy, [target], preset_deg(), settings, checker, back=True, workers=False)
    assert check.back is not None
    moved = [m.joint for m in P.one_joint_moves(check.back)]
    assert check.ok and {"wrist_roll", "base_yaw"} <= set(moved)
    assert moved == [j for j in P.BACK_FIRST if j in moved]   # the first order tried, BACK_FIRST, passed
    session = tmp_path / "s_dry"
    with robot.connect(dry_run=True, start_deg=preset_deg()) as arm:
        sessions = {j: robot.session(j, arm) for j in P.JOINTS}
        P.record(arm, sessions, policy, prev, check, session, "test", settings=settings, dry_run=True,
                 say=lambda _t: None, checker=checker, workers=False)
        at = arm.read_positions(list(P.JOINTS))
    assert max(abs(at[j].deg) for j in P.JOINTS) < 0.5   # back at the preset
    (run,) = (session / "runs").iterdir()
    route = json.loads((run / "route.json").read_text())
    assert [s["kind"] for s in route["steps"]] == ["policy", "back"] and route["steps"][1]["done"]
    assert len(np.load(run / "moves.npz")["cmd_t_ns"]) >= 2


def test_an_arm_off_the_preview_stops_every_motor_and_keeps_its_data(tmp_path, checker, monkeypatch):
    """A preview 20 deg away from where the arm stands: the first step strays, 0xF7 goes to every board, and what
    was recorded is kept as <trial>_stopped."""
    from robotic_arm.settings import load

    settings = load()
    start = P.to_urdf(settings, preset_deg())
    shifted = start + np.radians([20.0, 0, 0, 0, 0, 0])
    prev = straight(shifted, shifted, 2.0, [P.Target("t", (0.2, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0), 2.0, "train")])
    session = tmp_path / "s_dry"
    with pytest.raises(P.Strayed), robot.connect(dry_run=True, start_deg=preset_deg()) as arm:
        fake = arm.fake
        sessions = {j: robot.session(j, arm) for j in P.JOINTS}
        P.record(arm, sessions, Toward(start), prev, P.PreviewCheck(), session, "test", settings=settings,
                 dry_run=True, say=lambda _t: None)
    assert fake is not None
    for board in fake.boards:
        assert any(f[0] == Cmd.EMERGENCY_STOP for f in fake.sent_to(board)), board
    stopped = session / "e2_pose_test_train_r1_stopped"
    assert recorder.done(stopped) and "Strayed" in json.loads((stopped / "meta.json").read_text())["stopped"]


def test_only_the_joints_named_move():
    """A first run on the arm moves one joint (AGENTS.md): the others' speed is 0, so their targets hold."""
    start = actuator.preset(P.JOINTS)
    targets = P.SpeedTargets(start, moving=("base_yaw",))
    for _ in range(20):
        goal = targets(np.ones(6))
    assert goal[0] > start[0] + 0.05
    assert goal[1:] == pytest.approx(start[1:])


# ---- P3: the targets file ------------------------------------------------------------------------------------------


def test_spread_picks_distinct_rows_from_every_cluster():
    from simgap.record import pose_targets as PT

    rng = np.random.default_rng(0)
    blobs = np.concatenate([rng.normal(c, 0.01, size=(30, 2)) for c in ((0, 0), (1, 0), (0, 1), (1, 1))])
    picked = PT.spread(blobs, 4, np.random.default_rng(1))
    assert len(set(picked)) == 4
    assert sorted(i // 30 for i in picked) == [0, 1, 2, 3]   # one from each blob


def test_the_targets_file_holds_the_agreed_split():
    """configs/pose_targets.toml (P3, the user's choices Dec 8): 10 test targets each its own run, 30 training ones
    five to a run, disjoint, inside the bounds the policy may reach."""
    from simgap.record import pose_targets as PT

    if not PT.OUT.exists():
        pytest.skip("configs/pose_targets.toml not written yet")
    targets = P.load_targets(PT.OUT)
    test = [t for t in targets if t.split == "test"]
    train = [t for t in targets if t.split == "train"]
    assert len(test) == PT.N_TEST and len(train) == PT.N_TRAIN
    assert len({t.run for t in test}) == PT.N_TEST
    assert all(sum(t.run == r for t in train) == PT.PER_RUN for r in {t.run for t in train})
    assert not {t.q for t in test} & {t.q for t in train}
    low, high = tasks.dash_bounds()
    assert all((low <= np.array(t.q)).all() and (np.array(t.q) <= high).all() for t in targets)
    assert P.runs(PT.OUT)[:2] == ["test-01", "test-02"] and P.load_targets(PT.OUT, run="train-2")[0].run == "train-2"
