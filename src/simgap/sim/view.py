"""Drive the simulated arm by hand in MuJoCo's viewer, through the same ramp a policy's targets go through.

    uv run python -m simgap.sim.view                        # the full arm (D1)
    uv run python -m simgap.sim.view --variant truncated --target
    uv run python -m simgap.sim.view --variant all          # every joint: the wrist, and the gripper (jaw_a, in m)

Under Control, drag the `goal/<joint>` sliders. Each joint ramps to its goal at its speed and ramp as robotic-arm's
dashboard saved them (`actuator.session_caps`), as the real driver would. The motors' own targets are hidden: this loop sets them.
"""

import argparse
import time

import mujoco
import numpy as np

from simgap.sim import actuator, scene
from simgap.sim import constants as C

GOAL_PREFIX = "goal/"
HIDDEN_GROUP = 3  # MuJoCo's viewer hides actuator groups 3-5 from Control by default


def viewer_model(variant: str, target: bool) -> mujoco.MjModel:
    """`scene.world`, plus a force-free `goal/<joint>` slider per motor, with the real motors' sliders hidden."""
    spec = scene.world(variant, target=target)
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


def run(variant: str = C.DEFAULT_VARIANT, target: bool = False) -> None:
    from mujoco import viewer  # imported here: it needs a display, which SCC jobs and tests don't have

    m = viewer_model(variant, target)
    d = mujoco.MjData(m)
    joints = C.MOTORS[variant]
    motors = [m.actuator(f"{C.ATTACHMENT_PREFIX}{j}").id for j in joints]
    goals = [m.actuator(f"{GOAL_PREFIX}{j}").id for j in joints]
    qpos = [m.joint(f"{C.ATTACHMENT_PREFIX}{j}").qposadr[0] for j in joints]
    substeps = round(C.POLICY_DT / m.opt.timestep)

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
                for _ in range(substeps):
                    pos, vel = ramp.step(d.ctrl[goals], m.opt.timestep)
                    d.ctrl[motors] = actuator.servo_ctrl(pos, vel, joints)
                    mujoco.mj_step(m, d)
                last_time = d.time
            v.sync()
            time.sleep(max(0.0, C.POLICY_DT - (time.perf_counter() - tick)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drive the simulated arm by hand in MuJoCo's viewer.")
    parser.add_argument("--variant", choices=C.VARIANTS, default=C.DEFAULT_VARIANT, help="D1 variant (PLAN.md)")
    parser.add_argument("--target", action="store_true", help="add the reach target")
    args = parser.parse_args(argv)
    run(args.variant, args.target)


if __name__ == "__main__":
    main()
