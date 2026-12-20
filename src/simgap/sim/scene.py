"""The arm's MuJoCo scene, built in code from the robotic-arm URDF (docs/sim.md, "Building the model").

- `arm(variant)` returns the arm alone as a `mujoco.MjSpec`, the shape Playground's envs attach to their own scene,
  like `mujoco_playground.robots.so101.sim.scene.so101()`.
- `world(variant, target)` puts the arm on a floor, for viewing and tests, with an optional reach target.

No model file is generated or committed. To look at the arm:

    uv run python -m simgap.sim.scene --view          # MuJoCo's viewer, driven through the ramp (simgap.sim.view)
    uv run python -m simgap.sim.scene --variant all --view                                  # every joint driven
    uv run python -m simgap.sim.scene --variant truncated --save-xml runs/scene/truncated.xml   # for inspection only

Every joint and motor number comes from `constants.py`. The URDF supplies only the geometry, the masses and the
joint limits.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from simgap.sim import constants as C

REPO = Path(__file__).resolve().parents[3]
URDF = REPO / "third_party" / "robotic-arm" / "cad" / "robot" / "arm.urdf"

TIP_SITE = "tip"  # the point the reach task moves; on the truncated arm, where the tip's markers sit
TARGET = "target"  # the reach target's mocap body and geom in `world(target=True)`
JAW_MIMIC = "jaw_mimic"  # the "all" variant's equality: jaw_b = -jaw_a


def arm(variant: str = C.DEFAULT_VARIANT, ranges: Sequence[tuple[str, float, float]] = ()) -> mujoco.MjSpec:
    """The arm with position motors on the joints `constants.MOTORS[variant]` names, collisions off, and a `tip` site.

    variant: "truncated" keeps base, shoulder, upper arm and elbow, plus a tip plate where the forearm attaches.
    "full" keeps every link and deletes the wrist and jaw joints, which welds those links to the elbow. "all" keeps
    every link and joint and drives them all: the wrist's three, and jaw_a, which jaw_b mimics.
    ranges: (joint, low, high) in radians, in place of the URDF's range for those joints, their motors' with them.
    The pose reach under the dashboard's rules uses it where the real arm goes past the URDF's placeholder ranges
    (`tasks.DASH_WIDEN`).
    """
    if variant not in C.VARIANTS:
        raise ValueError(f"variant must be one of {C.VARIANTS}, not {variant!r}")
    if not URDF.exists():
        raise FileNotFoundError(f"{URDF} missing: run `git submodule update --init`")
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.modelname = f"arm_{variant}"
    # The URDF's mesh paths are relative to its folder. Absolute paths survive attaching into another spec and
    # writing the XML elsewhere.
    for mesh in spec.meshes:
        mesh.file = str(URDF.parent / mesh.file)
    # The URDF's one equality is the jaw mimic, jaw_b = -jaw_a. Only "all" keeps the jaws' joints, and the mimic.
    (mimic,) = spec.equalities
    if variant == "all":
        mimic.name = JAW_MIMIC
        mimic.solref = C.MIMIC_SOLREF
        mimic.solimp = C.MIMIC_SOLIMP
    else:
        spec.delete(mimic)

    if variant == "truncated":
        _truncate(spec)
    elif variant == "full":
        _weld_past_elbow(spec)
    else:
        _add_tip(spec)
    for name, low, high in ranges:
        spec.joint(name).range = [low, high]
    _drive(spec, C.MOTORS[variant])
    # Self-contact between neighbouring link meshes made base_yaw drift in the setup spike (docs/sim.md). A real run's
    # poses are checked against the meshes instead (simgap.sim.clearance).
    for geom in spec.geoms:
        geom.contype = geom.conaffinity = 0
    _physics_options(spec)
    return spec


def world(variant: str = C.DEFAULT_VARIANT, target: bool = False) -> mujoco.MjSpec:
    """The arm bolted to a floor at the origin, with lights. Names inside the arm get `constants.ATTACHMENT_PREFIX`.

    target: also add the reach target, a mocap body with a visual-only sphere that touches nothing.
    """
    spec = mujoco.MjSpec()
    spec.modelname = f"arm_{variant}_world"
    spec.compiler.degree = False  # the URDF's angles are radians
    _physics_options(spec)
    spec.stat.center = [0.1, 0.0, 0.3]
    spec.stat.extent = 0.8
    spec.visual.global_.azimuth = 135
    spec.visual.global_.elevation = -25

    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.05], rgba=[0.32, 0.34, 0.33, 1.0],
        contype=0, conaffinity=0,
    )
    spec.worldbody.add_light(
        name="key", pos=[0.8, -0.8, 1.6], dir=[-0.45, 0.45, -0.77], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.6, 0.6, 0.6], castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill", pos=[-0.8, 0.6, 1.2], dir=[0.55, -0.4, -0.73], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.3, 0.3, 0.3], castshadow=False,
    )
    # base_link's frame is on the base's bottom face (docs/platform/hardware.md), so the floor at z = 0 is the table top.
    spec.attach(arm(variant), prefix=C.ATTACHMENT_PREFIX, frame=spec.worldbody.add_frame())

    if target:
        body = spec.worldbody.add_body(name=TARGET, mocap=True, pos=[0.15, 0.0, 0.3])
        body.add_geom(
            name=TARGET, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0.0, 0.0], rgba=[0.95, 0.45, 0.1, 0.5],
            contype=0, conaffinity=0,
        )
    return spec


def _truncate(spec: mujoco.MjSpec) -> None:
    """Delete everything past elbow_link, and bolt the tip plate on where the forearm attached."""
    forearm = spec.body("forearm_link")
    # forearm_link's frame on elbow_link is the forearm_roll joint frame: the forearm interface. [CAD]
    pos, quat = np.array(forearm.pos), np.array(forearm.quat)
    spec.delete(forearm)  # the forearm and every link past it, with their joints

    a, b, c = C.TIP_PLATE_SIZE
    m = C.TIP_PLATE_MASS
    plate = spec.body("elbow_link").add_body(name="tip_plate", pos=pos, quat=quat)
    plate.mass = m
    plate.inertia = [m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12]  # a solid box
    plate.explicitinertial = True  # the geom below is for looks; it adds no mass
    plate.add_geom(
        name="tip_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2, b / 2, c / 2], rgba=[0.9, 0.9, 0.85, 1.0],
    )
    plate.add_site(name=TIP_SITE, size=[0.006, 0.0, 0.0], rgba=[0.95, 0.45, 0.1, 1.0])


def _weld_past_elbow(spec: mujoco.MjSpec) -> None:
    """Delete every joint past the elbow, which welds the forearm, wrist and jaws to elbow_link."""
    for name in [j.name for j in spec.joints if j.name not in C.DRIVEN]:
        spec.delete(spec.joint(name))
    _add_tip(spec)


def _add_tip(spec: mujoco.MjSpec) -> None:
    """The `tip` site at tool0, the URDF's tool frame on wrist_roll_link."""
    spec.body("tool0").add_site(name=TIP_SITE, size=[0.006, 0.0, 0.0], rgba=[0.95, 0.45, 0.1, 1.0])


def _drive(spec: mujoco.MjSpec, motors: tuple[str, ...]) -> None:
    """[3]'s simulated joint on each joint in `motors`: a position servo plus armature, friction and a torque cap.

    The motor is a MuJoCo `position`-type actuator: force = Kp*(ctrl - q) - D*q', so I*q'' = Kp*(target - q) - D*q'
    + load, as in docs/methods.md. ctrl is the joint target in radians (metres for the jaw), limited to the joint's
    range. A joint that follows another through `constants.MIMIC` gets no motor and no numbers of its own: its
    leader's motor carries both, and the URDF's effort placeholder comes off it.
    """
    for follower, (leader, _) in C.MIMIC.items():
        if leader in motors:
            joint = spec.joint(follower)
            joint.armature = 0.0
            joint.damping[0] = 0.0
            joint.frictionloss = 0.0
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for name in motors:
        joint = spec.joint(name)
        joint.armature = C.ARMATURE[name]
        joint.damping[0] = C.DAMPING[name]
        joint.frictionloss = C.FRICTIONLOSS[name]
        # Overwrites the URDF's `effort` placeholder, which MuJoCo would otherwise turn into this same cap.
        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
        joint.actfrcrange = [-C.TORQUE_CAP[name], C.TORQUE_CAP[name]]

        motor = spec.add_actuator(name=name, target=name)
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.dyntype = mujoco.mjtDyn.mjDYN_NONE
        motor.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        motor.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        motor.gainprm[0] = C.KP[name]
        motor.biasprm[1] = -C.KP[name]
        motor.biasprm[2] = -C.KD[name]
        motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        motor.ctrlrange = np.array(joint.range)


def _physics_options(spec: mujoco.MjSpec) -> None:
    spec.option.timestep = C.TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the arm's scene; view it or write it out for inspection.")
    parser.add_argument("--variant", choices=C.VARIANTS, default=C.DEFAULT_VARIANT, help="D1 variant (docs/project-log.md)")
    parser.add_argument("--target", action="store_true", help="add the reach target")
    parser.add_argument("--save-xml", type=Path, metavar="PATH", help="write the compiled model's XML here")
    parser.add_argument("--view", action="store_true", help="drive the arm in MuJoCo's viewer (simgap.sim.view)")
    args = parser.parse_args(argv)

    spec = world(args.variant, target=args.target)
    model = spec.compile()
    shoulder = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{C.ATTACHMENT_PREFIX}shoulder_link")
    print(f"{spec.modelname}: {model.nq} joints, {model.nu} motors, {model.body_subtreemass[shoulder]:.3f} kg turns with base_yaw")
    for name in C.MOTORS[args.variant]:
        unit = "N" if name in C.GRIPPER else "N·m"
        print(f"  {name:15s} Kp {C.KP[name]:5.0f}  D {C.KD[name]:5.2f}  armature {C.ARMATURE[name]:.2e}  cap ±{C.TORQUE_CAP[name]:.2f} {unit}")
    if args.save_xml:
        args.save_xml.parent.mkdir(parents=True, exist_ok=True)
        args.save_xml.write_text(spec.to_xml())
        print(f"wrote {args.save_xml}")
    if args.view:
        from simgap.sim import view

        view.run(args.variant, args.target)


if __name__ == "__main__":
    main()
