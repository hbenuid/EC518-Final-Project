"""Every number the simulated arm uses, and where it came from (docs/sim.md, docs/methods.md).

The scene (`scene.py`) reads its joint and motor numbers from here and nowhere else. In particular, it never inherits
the URDF's `effort` placeholder as a torque cap. Tags follow robotic-arm's `cad/lib/params.py`:
- [DESIGN]: a choice made in this project or in robotic-arm's design
- [CAD]: read from the URDF at the pinned submodule commit
- [ESTIMATE]: a guess, to be replaced when a datasheet or a measurement arrives

These are S2's starting values. S2 retunes KP and KD against the MKS speed and acceleration limits and the bandwidth
E0 measures. Sysid on E1 training trials fits DAMPING and FRICTIONLOSS.
"""

import math

# The three joints this project drives (docs/hardware.md). Everything past the elbow is out of scope.
DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")

# The D1 variants (PLAN.md). "truncated": nothing past elbow_link except a tip plate. "full": every link, with the
# wrist and jaw joints welded.
VARIANTS = ("truncated", "full")
DEFAULT_VARIANT = "truncated"  # [DESIGN] PLAN.md's D1 recommendation; "full" stays one argument away

# Name prefix when an env attaches the arm to its own scene, as in Playground's SO-101 ("robot/").
ATTACHMENT_PREFIX = "arm/"

# ---- physics ----------------------------------------------------------------------------------------------------

TIMESTEP = 0.002  # s, 500 Hz physics. [DESIGN] docs/methods.md
POLICY_DT = 0.02  # s, 50 Hz policy, so 10 substeps. [DESIGN] as in ASAP [2]

# ---- drives -----------------------------------------------------------------------------------------------------

# Motor turns per joint turn (robotic-arm's direction, named `reduction` here). [DESIGN] docs/hardware.md
REDUCTION = {
    "base_yaw": 6.0,  # GT2 belt, 120T on 20T
    "shoulder_pitch": 21.0,  # 21-pin cycloidal
    "elbow_pitch": 22.5,  # 5:1 planetary, then GT2 90T on 20T
}

# NEMA 17 rotor inertia, kg*m^2: typical datasheet values, 68 g*cm^2 for the 48 mm motors and 54 g*cm^2 for the
# 40 mm elbow motor. [ESTIMATE] Replace with the actual motors' datasheets.
ROTOR_INERTIA = {
    "base_yaw": 68e-7,
    "shoulder_pitch": 68e-7,
    "elbow_pitch": 54e-7,
}

# Motor holding torque, N*m. 0.45 is cycloidal_drive.md §7's figure for the 48 mm motor; 0.40 is typical for 40 mm.
# [ESTIMATE] The MKS working-current setting scales this; E0 records it.
HOLDING_TORQUE = {
    "base_yaw": 0.45,
    "shoulder_pitch": 0.45,
    "elbow_pitch": 0.40,
}

# Drive efficiency. [ESTIMATE] GT2 belt 90 %, planetary 80 %. The cycloidal uses the low end of cycloidal_drive.md
# §7's 55-65 %, which gives its 5.2 N*m practical torque.
DRIVE_EFFICIENCY = {
    "base_yaw": 0.90,
    "shoulder_pitch": 0.55,
    "elbow_pitch": 0.80 * 0.90,
}

# Reflected rotor inertia at the joint: rotor inertia * reduction^2. MuJoCo's joint `armature`.
ARMATURE = {j: ROTOR_INERTIA[j] * REDUCTION[j] ** 2 for j in DRIVEN}

# The joint torque cap, N*m: holding torque * reduction * efficiency (2.4 / 5.2 / 6.5). It becomes the joint's
# `actfrcrange`, which caps the total actuator torque on the joint, the role the URDF's 5 N*m placeholder had.
TORQUE_CAP = {j: HOLDING_TORQUE[j] * REDUCTION[j] * DRIVE_EFFICIENCY[j] for j in DRIVEN}

# ---- the simulated joint: [3]'s position servo, I*q'' = Kp*(target - q) - D*q' + load (docs/methods.md) -------------

# Position gain, N*m/rad. [ESTIMATE] The shoulder's comes from the 0.5 deg droop budget: its peak gravity load on the
# truncated arm is 2.58 N*m, and 2.58 / 400 = 0.37 deg. base_yaw carries no gravity load and the elbow very little,
# so 300 until E0 shows the bandwidth the real joints reach.
KP = {
    "base_yaw": 300.0,
    "shoulder_pitch": 400.0,
    "elbow_pitch": 300.0,
}

# Link inertia each joint sees at the zero pose on the truncated arm, kg*m^2: the diagonal of MuJoCo's mass matrix
# without armature. [CAD] tests/test_scene.py checks these against the compiled model, so a submodule bump that moves
# the masses fails there instead of leaving KD stale.
LINK_INERTIA_REF = {
    "base_yaw": 0.02126,
    "shoulder_pitch": 0.04061,
    "elbow_pitch": 0.00135,
}

# Velocity gain, N*m*s/rad: critical damping, D = 2*sqrt(Kp*I) with I = link inertia + armature. On the full arm the
# inertias are up to 10x larger, so these gains are underdamped there (zeta about 0.3-0.5).
KD = {j: 2.0 * math.sqrt(KP[j] * (LINK_INERTIA_REF[j] + ARMATURE[j])) for j in DRIVEN}

# Passive joint damping (N*m*s/rad) and Coulomb friction (N*m). Zero until sysid fits them on E1 training trials.
DAMPING = {j: 0.0 for j in DRIVEN}
FRICTIONLOSS = {j: 0.0 for j in DRIVEN}

# ---- what is mounted past the elbow on the truncated arm ----------------------------------------------------------

# A plate at the forearm interface carrying the tip's markers. Placeholder until O1 designs it. [ESTIMATE]
TIP_PLATE_MASS = 0.05  # kg
TIP_PLATE_SIZE = (0.04, 0.04, 0.004)  # m, a square plate; only its inertia uses this
