"""Drive the simulated arm by hand in MuJoCo's viewer, through the same ramp a policy's targets go through.

    uv run python -m simgap.sim.view                        # the full arm (D1)
    uv run python -m simgap.sim.view --variant truncated --target
    uv run python -m simgap.sim.view --variant all          # every joint: the wrist, and the gripper (jaw_a, in m)
    uv run mjpython -m simgap.sim.view --delta runs/delta_v1_s2/model_999.pt    # with the delta model (macOS: mjpython)

Under Control, drag the `goal/<joint>` sliders. Each joint ramps to its goal at its speed and ramp as robotic-arm's
dashboard saved them (`actuator.session_caps`), as the real driver would. The motors' own targets are hidden: this loop sets them.

With --delta (an ArmDeltaAction checkpoint, M3), the "all" arm starts at the dashboard's preset and moves with the delta
model between the ramp and the servo, as in the fine-tuning task (`methods.finetune`): the sim's guess at the real arm.
A blue ghost takes the same goals without it: the original sim. The text gives how far apart their tips are, and Δ.
"""

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from simgap.sim import actuator, scene
from simgap.sim import constants as C

GOAL_PREFIX = "goal/"
GHOST_PREFIX = "ghost/"
GHOST_RGBA = (0.145, 0.490, 0.878, 0.35)   # the delta figures' blue: the original sim
HIDDEN_GROUP = 3  # MuJoCo's viewer hides actuator groups 3-5 from Control by default


def viewer_model(variant: str, target: bool, ghost: bool = False) -> mujoco.MjModel:
    """`scene.world`, plus a force-free `goal/<joint>` slider per motor, with the real motors' sliders hidden. ghost: a
    second, see-through arm on the same base, its motors hidden too."""
    spec = scene.world(variant, target=target)
    if ghost:
        spec.attach(scene.arm(variant), prefix=GHOST_PREFIX, frame=spec.worldbody.add_frame())
        for a in spec.actuators:
            if a.name.startswith(GHOST_PREFIX):
                a.group = HIDDEN_GROUP
        for geom in spec.geoms:
            if geom.parent.name.startswith(GHOST_PREFIX):
                geom.rgba = GHOST_RGBA
    for name in C.MOTORS[variant]:
        motor = next(a for a in spec.actuators if a.name == f"{C.ATTACHMENT_PREFIX}{name}")
        motor.group = HIDDEN_GROUP
        goal = spec.add_actuator(name=f"{GOAL_PREFIX}{name}", target=motor.target)
        goal.trntype = mujoco.mjtTrn.mjTRN_JOINT
        goal.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        goal.gainprm[0] = 0.0  # a slider only: it never pushes on the joint
        goal.biastype = mujoco.mjtBias.mjBIAS_NONE
        goal.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        goal.ctrlrange = np.array(motor.ctrlrange)
    return spec.compile()


def run(variant: str = C.DEFAULT_VARIANT, target: bool = False, delta: Path | None = None) -> None:
    from mujoco import viewer  # imported here: it needs a display, which SCC jobs and tests don't have

    if delta is not None:
        variant = "all"   # the delta model corrects the wrist too
    m = viewer_model(variant, target, ghost=delta is not None)
    d = mujoco.MjData(m)
    joints = C.MOTORS[variant]
    motors = [m.actuator(f"{C.ATTACHMENT_PREFIX}{j}").id for j in joints]
    goals = [m.actuator(f"{GOAL_PREFIX}{j}").id for j in joints]
    qpos = [m.joint(f"{C.ATTACHMENT_PREFIX}{j}").qposadr[0] for j in joints]
    dofs = [m.joint(f"{C.ATTACHMENT_PREFIX}{j}").dofadr[0] for j in joints]
    substeps = round(C.POLICY_DT / m.opt.timestep)
    corrector = None if delta is None else _Corrector(m, d, joints, delta)

    caps = actuator.session_caps(joints=joints)
    ramp = actuator.Ramp(d.qpos[qpos], caps)
    print(f"{len(motors)} motors; ramp caps (the dashboard's speeds and ramps): "
          + ", ".join(f"{j} {np.degrees(v):.0f} deg/s {np.degrees(a):.0f} deg/s^2" for j, v, a
                      in zip(joints, caps.speed, caps.accel, strict=True) if j not in C.GRIPPER)
          + ". Drag the goal/<joint> sliders under Control.")
    with viewer.launch_passive(m, d) as v:
        last_time = d.time
        while v.is_running():
            tick = time.perf_counter()
            with v.lock():
                if d.time < last_time:  # the viewer's Reset: start the ramp from wherever the arm is now
                    ramp.reset(d.qpos[qpos])
                    if corrector is not None:
                        corrector.reset()
                for k in range(substeps):
                    pos, vel = ramp.step(d.ctrl[goals], m.opt.timestep)
                    ctrl = actuator.servo_ctrl(pos, vel, joints)
                    if corrector is None:
                        d.ctrl[motors] = ctrl
                    else:
                        if k == 0:   # Δ is worked out every control step, from the state and command at its start
                            corrector.update(d.qpos[qpos], d.qvel[dofs], ctrl)
                        d.ctrl[motors] = ctrl + corrector.dq
                        d.ctrl[corrector.ghost_motors] = ctrl
                    mujoco.mj_step(m, d)
                last_time = d.time
                texts = None if corrector is None else corrector.texts()
            if texts is not None:
                v.set_texts(texts)   # outside the lock: set_texts waits for the window, which needs the lock
            v.sync()
            time.sleep(max(0.0, C.POLICY_DT - (time.perf_counter() - tick)))


class _Corrector:
    """The delta model between the ramp and the arm's servos, and the ghost that goes without it."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, joints, checkpoint: Path):
        from simgap.methods import delta
        from simgap.methods.finetune import FrozenDelta

        self.m, self.d, self.joints = m, d, list(joints)
        self.scale, self.names = delta.DELTA_SCALE, delta.DELTA_JOINTS
        self.corr = [self.joints.index(j) for j in delta.DELTA_JOINTS]
        self.actor = FrozenDelta(checkpoint)
        self.ghost_motors = [m.actuator(f"{GHOST_PREFIX}{j}").id for j in joints]
        self.tips = [m.site(f"{p}{scene.TIP_SITE}").id for p in (C.ATTACHMENT_PREFIX, GHOST_PREFIX)]
        # Both arms start still at the dashboard's preset (inside the motors' ranges), the goals on it.
        arm = [j for j in self.joints if j not in C.GRIPPER]
        start = dict(zip(arm, actuator.preset(arm), strict=True))
        for prefix in (C.ATTACHMENT_PREFIX, GHOST_PREFIX):
            for j, q in start.items():
                a = m.actuator(f"{prefix}{j}")
                q = float(np.clip(q, *m.actuator_ctrlrange[a.id]))
                d.qpos[m.joint(f"{prefix}{j}").qposadr[0]] = q
                if prefix == C.ATTACHMENT_PREFIX:
                    d.ctrl[m.actuator(f"{GOAL_PREFIX}{j}").id] = q
        mujoco.mj_forward(m, d)
        self.reset()

    def reset(self) -> None:
        import torch

        self.last = torch.zeros(1, len(self.corr))
        self.dq = np.zeros(len(self.joints))

    def update(self, q, qd, ctrl) -> None:
        import torch

        c = self.corr
        obs = torch.as_tensor(np.concatenate([q[c], qd[c], ctrl[c]]), dtype=torch.float32)[None]
        with torch.no_grad():
            self.last = self.actor(torch.cat([obs, self.last], dim=-1))
        self.dq = np.zeros(len(self.joints))
        self.dq[c] = self.scale * self.last[0].clamp(-1.0, 1.0).numpy()

    def texts(self):
        gap = 1e3 * np.linalg.norm(self.d.site_xpos[self.tips[0]] - self.d.site_xpos[self.tips[1]])
        left = "solid: sim + delta model (the guess at the real arm)\nblue: the original sim\ntip gap\n" + \
               "\n".join(f"delta {j}" for j in self.names)
        right = "\n\n" + f"{gap:.0f} mm\n" + "\n".join(f"{math.degrees(self.dq[i]):+.1f} deg" for i in self.corr)
        return [(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, left, right)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drive the simulated arm by hand in MuJoCo's viewer.")
    parser.add_argument("--variant", choices=C.VARIANTS, default=C.DEFAULT_VARIANT, help="D1 variant (docs/project-log.md)")
    parser.add_argument("--target", action="store_true", help="add the reach target")
    parser.add_argument("--delta", type=Path, help="a delta model's checkpoint (ArmDeltaAction): drive the arm with it")
    args = parser.parse_args(argv)
    run(args.variant, args.target, args.delta)


if __name__ == "__main__":
    main()
