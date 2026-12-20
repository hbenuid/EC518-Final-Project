"""Every number the simulated arm uses, and where it came from (docs/sim.md, docs/methods.md).

The scene (`scene.py`) reads its joint and motor numbers from here and nowhere else. In particular, it never inherits
the URDF's `effort` placeholder as a torque cap. Tags follow robotic-arm's `cad/lib/params.py`:
- [DESIGN]: a choice made in this project or in robotic-arm's design
- [CAD]: read from the URDF at the pinned submodule commit
- [ESTIMATE]: a guess, to be replaced when a datasheet or a measurement arrives

KP and KD are S2's tuning for the full arm (D1), checked against the session caps of Nov 17 (60 deg/s, 200 deg/s^2),
steeper than the dashboard's ramps the sim now uses (`actuator.session_caps`). E0 on the real joints revisits them. Sysid on E1 training trials fits DAMPING and FRICTIONLOSS.

Units: the revolute joints are in rad and N*m. The jaw is prismatic, so its entries are in m and N (KP in N/m, KD in
N*s/m, ARMATURE in kg, TORQUE_CAP in N).
"""

import math

# The joints with a motor (docs/platform/hardware.md), in actuator order. DRIVEN are the three that every variant drives, and
# the 3-DOF reach's. The "all" variant adds the wrist and the gripper. The gripper's one motor turns a pinion between
# two racks, so it drives jaw_a, and jaw_b follows through MIMIC.
DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")
WRIST = ("forearm_roll", "wrist_pitch", "wrist_roll")
GRIPPER = ("jaw_a",)
JOINTS = DRIVEN + WRIST + GRIPPER
MIMIC = {"jaw_b": ("jaw_a", -1.0)}  # jaw_b = -1 * jaw_a. [CAD] the URDF's <mimic>
# The mimic's equality, stiffer than MuJoCo's default (0.02 s, which let jaw_b sag 0.57 mm under its own 11 g): its
# time constant at 2 timesteps, the stiffest MuJoCo advises. jaw_b then stays within 0.03 mm of -jaw_a, moving or
# still, which is well inside a printed pinion's backlash. [DESIGN]
MIMIC_SOLREF = (0.004, 1.0)
MIMIC_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)

# The variants (docs/project-log.md D1). "truncated": nothing past elbow_link except a tip plate. "full": every link, with the
# wrist and jaw joints welded. "all": every link and every joint, each with its motor.
VARIANTS = ("truncated", "full", "all")
MOTORS = {"truncated": DRIVEN, "full": DRIVEN, "all": JOINTS}  # the joints each variant drives, in actuator order
DEFAULT_VARIANT = "full"  # [DESIGN] D1, decided Nov 17 (docs/project-log.md). The envs move to "all" in S6.

# Name prefix when an env attaches the arm to its own scene, as in Playground's SO-101 ("robot/").
ATTACHMENT_PREFIX = "arm/"

# ---- physics ----------------------------------------------------------------------------------------------------

TIMESTEP = 0.002  # s, 500 Hz physics. [DESIGN] docs/methods.md
POLICY_DT = 0.02  # s, 50 Hz policy, so 10 substeps. [DESIGN] as in ASAP [2]

# ---- drives -----------------------------------------------------------------------------------------------------

# The gripper's pinion: 14 teeth, module 1.02, so a 7.14 mm pitch radius. [CAD] lib/gripper/params.py PinionParams
GRIPPER_PINION_RADIUS = 14 * 1.02e-3 / 2  # m

# Motor radians per joint radian: motor turns per joint turn, robotic-arm's direction, named `reduction` here. For the
# jaw it is servo-output radians per metre of jaw travel, 1 / the pinion's pitch radius. [DESIGN] docs/platform/hardware.md
REDUCTION = {
    "base_yaw": 6.0,  # GT2 belt, 120T on 20T
    "shoulder_pitch": 21.0,  # 21-pin cycloidal
    "elbow_pitch": 22.5,  # 5:1 planetary, then GT2 90T on 20T
    "forearm_roll": 4.5,  # GT2 belt, 90T ring on 20T
    "wrist_pitch": 4.5,  # GT2 belt, 90T on 20T
    "wrist_roll": 2.0,  # GT2 belt, 40T on 20T
    "jaw_a": 1.0 / GRIPPER_PINION_RADIUS,  # 140 rad/m: the MG996R's output spline carries the pinion
}

# Rotor inertia, kg*m^2: typical NEMA 17 datasheet values, 68 g*cm^2 for the 48 mm motors, 54 g*cm^2 for the 40 mm
# ones (elbow, forearm roll, wrist pitch), about 20 g*cm^2 for the wrist_roll pancake. [ESTIMATE] Replace with the
# actual motors' datasheets. The MG996R's motor and gear train are undocumented, so the jaw gets none, and its sim
# is the two jaws' 22 g alone. That is wrong by a lot, but the ramp keeps the jaw slow and nothing touches it.
ROTOR_INERTIA = {
    "base_yaw": 68e-7,
    "shoulder_pitch": 68e-7,
    "elbow_pitch": 54e-7,
    "forearm_roll": 54e-7,
    "wrist_pitch": 54e-7,
    "wrist_roll": 20e-7,
    "jaw_a": 0.0,
}

# Motor holding torque, N*m. 0.59 for the 48 mm motors: the 17HS19-2004S1's rating at 2.0 A, the motor robotic-arm's
# CAD names for the shoulder (Nov 17, our call; cycloidal_drive.md §7 assumed 0.45). It holds only with the MKS
# working current set to 2000 mA, which E0 checks and records. 0.40 is typical for the 40 mm motors (17HS4401 class),
# 0.16 for a 20 mm pancake (17HS08 class). [ESTIMATE] The MG996R's is its stall torque at 4.8 V, 9.4 kgf*cm.
# [DATASHEET] TowerPro, unverified on the unit.
HOLDING_TORQUE = {
    "base_yaw": 0.59,
    "shoulder_pitch": 0.59,
    "elbow_pitch": 0.40,
    "forearm_roll": 0.40,
    "wrist_pitch": 0.40,
    "wrist_roll": 0.16,
    "jaw_a": 9.4 * 9.80665e-2,  # 0.92 N*m
}

# Drive efficiency. [ESTIMATE] GT2 belt 90 %, planetary 80 %, printed rack and pinion 90 %. The cycloidal uses the low
# end of cycloidal_drive.md §7's 55-65 %.
DRIVE_EFFICIENCY = {
    "base_yaw": 0.90,
    "shoulder_pitch": 0.55,
    "elbow_pitch": 0.80 * 0.90,
    "forearm_roll": 0.90,
    "wrist_pitch": 0.90,
    "wrist_roll": 0.90,
    "jaw_a": 0.90,
}

# Reflected rotor inertia at the joint: rotor inertia * reduction^2. MuJoCo's joint `armature`.
ARMATURE = {j: ROTOR_INERTIA[j] * REDUCTION[j] ** 2 for j in JOINTS}

# The joint torque cap: holding torque * reduction * efficiency. 3.19 / 6.81 / 6.48 N*m on the driven joints,
# 1.62 / 1.62 / 0.29 N*m on the wrist, 116 N on the jaws together. It becomes the joint's `actfrcrange`, which caps the
# total actuator torque on the joint, the role the URDF's effort placeholders had.
TORQUE_CAP = {j: HOLDING_TORQUE[j] * REDUCTION[j] * DRIVE_EFFICIENCY[j] for j in JOINTS}

# ---- the simulated joint: [3]'s position servo, I*q'' = Kp*(target - q) - D*q' + load (docs/methods.md) -------------

# Position gain, N*m/rad (N/m for the jaw). [ESTIMATE] From the 0.5 deg droop budget over the full arm's holdable
# workspace (`actuator.holdable`): the shoulder carries up to 5.45 N*m there, and 5.45 / 700 = 0.45 deg; the elbow up
# to 2.06, and 2.06 / 300 = 0.39 deg. base_yaw carries no gravity load, so 300 until E0 shows the bandwidth it reaches.
# The wrist from the same budget over its whole range: forearm_roll and wrist_pitch carry up to 0.18 N*m (0.35 deg at
# 30), wrist_roll 0.007 (0.2 deg at 2). The jaws' loads cancel through the mimic, so the jaw's 100 N/m only sets its
# bandwidth: 11 Hz, inside the other joints' 7-27 Hz (docs/sim.md).
KP = {
    "base_yaw": 300.0,
    "shoulder_pitch": 700.0,
    "elbow_pitch": 300.0,
    "forearm_roll": 30.0,
    "wrist_pitch": 30.0,
    "wrist_roll": 2.0,
    "jaw_a": 100.0,
}

# The largest link inertia each joint sees, kg*m^2 (kg for the jaw): the diagonal of MuJoCo's mass matrix without
# armature. [CAD] For the driven joints, over the full arm's holdable workspace. With the wrist free ("all"), the most
# they reach where the arm holds itself whatever the wrist does is 1-7 % more (docs/sim.md): left as is, which
# leaves them at damping ratio 0.97 or more there. For the wrist joints, over the wrist's whole range, which is all they
# depend on. For the jaw, both jaws, since jaw_b moves with it. tests/test_actuator.py checks these against the
# compiled models, so a submodule bump that moves the masses fails there instead of leaving KD stale.
LINK_INERTIA_MAX = {
    "base_yaw": 0.1401,
    "shoulder_pitch": 0.1829,
    "elbow_pitch": 0.0387,
    "forearm_roll": 2.21e-3,
    "wrist_pitch": 1.82e-3,
    "wrist_roll": 6.69e-5,
    "jaw_a": 0.0287,
}

# Velocity gain, N*m*s/rad (N*s/m for the jaw): critical damping at the largest inertia, D = 2*sqrt(Kp*I) with
# I = LINK_INERTIA_MAX + armature. Everywhere else the arm can hold itself, and on the lighter truncated arm, the joint
# is overdamped, so a move never overshoots its ramp.
KD = {j: 2.0 * math.sqrt(KP[j] * (LINK_INERTIA_MAX[j] + ARMATURE[j])) for j in JOINTS}

# Where the arm may be: each motor's gravity load within this share of its torque cap, which leaves the rest for
# accelerating (`actuator.holdable`), and the tip this far above the table. [DESIGN]
HOLD_MARGIN = 0.8
TABLE_CLEARANCE = 0.05  # m
# `actuator.holdable(free=...)` tries this many angles across each free joint's range, ends included. [DESIGN] Against
# a 13-point grid, 7 finds the wrist's worst shoulder load to within 0.01 N*m and its lowest tip to within 6 mm.
FREE_GRID = 7

# Passive joint damping (N*m*s/rad) and Coulomb friction (N*m). Zero until sysid fits them on E1 training trials.
DAMPING = {j: 0.0 for j in JOINTS}
FRICTIONLOSS = {j: 0.0 for j in JOINTS}

# ---- the truncated variant's tip (D1 chose the full arm; the truncated one stays buildable) --------------------------

# A plate at the forearm interface carrying the tip's markers. Placeholder until O1 designs it. [ESTIMATE]
TIP_PLATE_MASS = 0.05  # kg
TIP_PLATE_SIZE = (0.04, 0.04, 0.004)  # m, a square plate; only its inertia uses this
