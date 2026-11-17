"""Drive the simulated arm by hand in MuJoCo's viewer, through the same ramp a policy's targets go through.

    uv run python -m simgap.sim.view                        # the full arm (D1)
    uv run python -m simgap.sim.view --variant truncated --target

Under Control, drag the `goal/<joint>` sliders. Each joint ramps to its goal at the session's speed and acceleration
caps (`configs/limits.toml`), as the real driver would. The motors' own targets are hidden: this loop sets them.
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
    """`scene.world`, plus a force-free `goal/<joint>` slider per driven joint, with the real motors' sliders hidden."""
    spec = scene.world(variant, target=target)
    for name in C.DRIVEN:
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
    motors = [m.actuator(f"{C.ATTACHMENT_PREFIX}{j}").id for j in C.DRIVEN]
    goals = [m.actuator(f"{GOAL_PREFIX}{j}").id for j in C.DRIVEN]
    qpos = [m.joint(f"{C.ATTACHMENT_PREFIX}{j}").qposadr[0] for j in C.DRIVEN]
    substeps = round(C.POLICY_DT / m.opt.timestep)

    caps = actuator.session_caps()
    ramp = actuator.Ramp(d.qpos[qpos], caps)
    print(f"{m.nu - len(goals)} motors; ramp caps {np.degrees(caps.speed):.0f} deg/s, {np.degrees(caps.accel):.0f} deg/s^2."
          " Drag the goal/<joint> sliders under Control.")
    with viewer.launch_passive(m, d) as v:
        last_time = d.time
        while v.is_running():
            tick = time.perf_counter()
            with v.lock():
                if d.time < last_time:  # the viewer's Reset: start the ramp from wherever the arm is now
                    ramp.reset(d.qpos[qpos])
                for _ in range(substeps):
                    pos, vel = ramp.step(d.ctrl[goals], m.opt.timestep)
                    d.ctrl[motors] = actuator.servo_ctrl(pos, vel)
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
