# OptiTrack

OptiTrack is the ground truth. It measures the links themselves, after the belts and the cycloidal drive, where the
motor encoders cannot see. Access to the lab is arranged. Session dates are decision D5 in `PLAN.md`.

## Rigid bodies

Fourteen balls are glued straight onto the links (Dec 6), with no printed mounts (`PLAN.md` D6). Their spots live in
robotic-arm, `cad/robot/markers.json` beside the URDF, read here through the submodule
(`robotic_arm.kinematics.load_markers`). Per ball, the file gives its link, a surface point and normal in that link's
URDF frame (capture pose, mm), the ball's diameter, and how the spot was found. Ball centre = point + (glue +
diameter / 2) × normal. The glue (1 mm) is assumed, and the spots were read off photos and checked by eye, so each
centre is good to a few mm. Motive builds each body from the balls it actually sees: the file seeds the base frame
and the tip offset (below), it is not what Motive tracks.

robotic-arm supplies the arm: the URDF and meshes, `markers.json`, `robotic_arm.kinematics` and the dashboard's Twin.
This repo owns everything OptiTrack on top of it: the Motive bodies, streaming, logging, calibration and fits, and
checking the ball spots and the glue against what Motive records. If Motive shows a spot or the glue is off, the fix
to `markers.json` goes to robotic-arm as its own PR, then comes in with a pin bump.

| rigid body (Motive name) | on link | balls | measures |
|---|---|---|---|
| `arm_base` | `base_link` | B1–B5, 19 mm | the robot's base frame in the mocap frame; it should not move (a check that the clamp holds) |
| `arm_upper_arm` | `upper_arm_link` | U1–U3, 14 mm | base_yaw and shoulder_pitch, relative to `base` |
| `arm_forearm` | `forearm_link` | F1–F3, 14 mm | elbow_pitch, relative to `upper_arm` (and forearm_roll, once it is driven) |
| `arm_tip` | `wrist_roll_link`, the gripper's body, not its jaws | G1–G3, 14 mm | `tool0`'s position, for the reach error (and the wrist joints, once driven) |

There is no body on `shoulder_link` or on `elbow_link`:
- base_yaw's axis is perpendicular to shoulder_pitch's, so base → upper arm splits into both angles once both axes
  are fitted (below). E1 moves one joint at a time, so each axis fit has a still parent.
- elbow_pitch is read from the forearm. forearm_roll's axis is perpendicular to the elbow's, so while forearm_roll is
  held its play lands in the elbow fit's off-axis residual, not in the angle. The forearm hangs on the roll drive's
  two 6806 bearings in `elbow_link`, though, and their tilt about the elbow's direction does add into the angle. So
  elbow_pitch's `q_mocap` covers the elbow drive, its belt, `elbow_link` and the roll bearings' tilt. All of it is past
  the encoder, which is what H1 and the reach need, but it can't be split without balls on `elbow_link`.

How the spots were checked:
- **A pattern no rotation maps onto itself.** For every relabelling of a body's balls, the best proper-rotation fit
  (Kabsch) of the balls onto the relabelled balls: a small RMS means Motive can lock onto the wrong labels. B1–B4
  alone came within 2 mm of themselves under a 180° turn (B1↔B4, B2↔B3), so B5 went onto the motor mount's deck.
  With all five seen, the nearest relabelling misses by 43 mm. Hiding B5 brings the 2 mm case back. The base never
  moves, so a flip shows as a jump in its logged pose and is rejected. With all balls seen: upper arm 14 mm,
  forearm 9 mm, tip 15 mm. The closest triangles of two different bodies differ by ≥ 11.5 mm.
- **Three-ball bodies drop out when a ball is hidden.** The upper arm, forearm and tip lose tracking for those frames.
  That is a gap in the log, not a wrong pose. A fourth ball off the plane of the three would close it. The logger's
  check reports each body's longest gap.
- **A wide baseline.** Angular noise is roughly marker noise divided by baseline: 0.1 mm over 100 mm is about 0.06°.
  The effect H1 looks for at the shoulder is about ±0.38° of designed backlash (`docs/hardware.md`). Outermost
  balls: base 220 mm, upper arm 145 mm, forearm 149 mm, tip 97 mm.
- **On the right link.** Some parts sit on one link but turn with the next: the cycloidal drive's shell ring and
  housing bolts (`upper_arm_link`, not `shoulder_link`), the elbow's 90T and its screws (`elbow_link`), the roll pulley
  (`forearm_link`), and the jaws.
- **Clear of the arm**, checked in CAD over each joint's range. Closest in E1: B4, about 6 mm from the turret's
  `j1_motor_leg` at its nearest over a full base_yaw turn; U2, about 12 mm from the elbow's 90T; U3, about 14 mm from
  `j1_coupler`. Once forearm_roll is driven (R5), F2 comes within about 1.5 mm of the roll belt idler's screw at URDF
  +26° to +50°, and F3 within 1–2.5 mm of `elbow_link` at +158° to +166°: re-check before driving it.

## Joint angles from poses

The joint angle is not read from any single body's orientation. Per session, per joint *j* with parent body P and child
body C (base → upper_arm for base_yaw and shoulder_pitch, upper_arm → forearm for elbow_pitch):

1. **Axis fit.** Sweep joint *j* slowly over its safe range, with the others still. The relative rotation is
   `R_PC(t) = R_P(t)ᵀ R_C(t)`. Then `R_PC(0)ᵀ R_PC(t)` is a rotation about one fixed axis. Fit that axis as the
   principal direction (SVD) of the rotation vectors `log(R_PC(0)ᵀ R_PC(t))`. Store it in `session.json`.
2. **Angle.** `q_mocap(t)` is the signed angle of `R_PC(t0)ᵀ R_PC(t)` about the fitted axis. Its sign is set to match
   the URDF's positive direction, which E0 confirms.
3. **Zero.** Offset `q_mocap` so it equals `q_enc` at the session's reference pose: a jig pose, or the home switch's
   edge if wired. Report the offset.
4. **Residual.** The rotation left over off the fitted axis is bearing play and link compliance. Log its RMS too.
   It is a free extra measurement of the drives.

**Two joints between one pair of bodies.** base_yaw and shoulder_pitch both sit between `base` and `upper_arm`. Each
axis is fitted from its own sweep, with the other joint still. In a trial where only one of them moves, its angle is
step 2's. Where both move (the reach), each pose's relative rotation is split into the two angles about the two fitted
axes, as with Euler angles; the axes are perpendicular, so the split is well conditioned. The same goes for elbow_pitch
and forearm_roll between `upper_arm` and `forearm`, and for wrist_pitch and wrist_roll between `forearm` and `tip`
(also perpendicular), once those joints are driven.

The mocap-to-`base_link` transform is the best rigid fit of B1–B5's centres from `markers.json` onto `base`'s balls as
Motive measures them, cross-checked by the fitted base_yaw axis, which must be vertical through the base's centre.

The tip position for reaching is `tool0`, at (0, 0, 117.65) mm in `wrist_roll_link`, 50–90 mm from the G balls. The
G spots are good only to a few mm, about the reach's 6 mm settled error in sim, so the offset is calibrated rather than
taken from the file. Either way works: when defining `arm_tip` in Motive, put a temporary ball between the closed
fingertips, set the body's pivot to it, and remove it; or fit the offset by least squares over the sweeps from the base
frame and the encoder angles.

## Each session

1. Motive calibration (wanding) and ground plane. Record the calibration's mean error.
2. Rigid bodies loaded from the saved definitions. Check their names against the table above. In the first session,
   and after any ball is re-glued, cover each ball in turn with a finger and check the body drops out or holds, and
   never flips.
3. **Noise floor**: 30 s with everything still, giving the per-body position and angle σ.
4. Axis-fit sweeps for every assembled joint.
5. Sync move (`docs/data.md`).
6. The experiment script.
7. Sync move again at the end.

## Streaming (MQTT, the RASTIC lab)

The lab's Motive publishes each rigid body to the lab's MQTT broker (`rasticvm.internal:1883`, reachable only on the
lab network), one topic per body, `rb/<Motive name>`, as JSON: `pos` [x, y, z] in metres, `rot` [qx, qy, qz, qw], and a
`metadata` block with at least `motive_timestamp`, in Motive's frame (Y up). The mpc-quadrotor-landing project flew a
Crazyflie on this stream. The broker, and the topic each of our bodies arrives on, are in `configs/mocap.toml`; the
bodies carry an `arm_` prefix in Motive because the lab is shared.

`simgap.mocap.logger` subscribes with paho-mqtt (the `robot` extra), stamps each message with `time.time_ns()` as it
arrives, the clock the encoders use (`docs/data.md`), and keeps the raw payload beside the parsed pose, so a metadata
field found later is not lost. `simgap.record.e1` records the poses that arrive during each trial into its
`mocap.npz`.

**At the lab, first:** `uv run python -m simgap.mocap.logger` listens for 5 s and prints, per body, whether it
streams, its rate, its longest gap and how still it reads. A body that prints NOTHING is not defined, or not named as
`configs/mocap.toml` says, in Motive, or its markers are hidden.

**Latency.** The bridge adds a latency that NatNet's camera timestamps would have measured, and the bridge does not
forward them. The sync move (`docs/data.md`) measures the offset between `q_mocap` and `q_enc` per session instead,
which is what the gap decomposition needs. The rate is whatever the bridge forwards: record it from the check.

**Fallback: NatNet direct.** If the camera timestamps turn out to matter, Motive can also stream NatNet to the logging
PC. The `natnet` 0.3.0 client stays in the `robot` extra for that. Its known gaps, from reading its code: it skips the
NatNet 4.1 precision (PTP) timestamp fields, so the flags after them may be misread, and it does not parse
`HighResClockFrequency`. The official SDK's `NatNetClient.py` works over unicast.
