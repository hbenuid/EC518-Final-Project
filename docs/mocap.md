# OptiTrack

OptiTrack is the ground truth. It measures the links themselves, after the belts and the cycloidal drive, where the
motor encoders cannot see. Access to the lab is arranged. Session dates are decision D5 in `PLAN.md`.

## Rigid bodies

One rigid body per link that matters, each on a 3D-printed marker mount. Where the mount CAD lives is decision D6.

| rigid body (Motive name) | on link | measures |
|---|---|---|
| `base` | `base_link` | the robot's base frame in the mocap frame; it should not move (a check that the clamp holds) |
| `shoulder` | `shoulder_link` | base_yaw, relative to `base` |
| `upper_arm` | `upper_arm_link` | shoulder_pitch, relative to `shoulder` |
| `tip` | the wrist or gripper, near `tool0` (D1: the full arm) | elbow_pitch, relative to `upper_arm`, and the reach error |

`tip` measures elbow_pitch only while the wrist is held still. Once the wrist is driven during a session (PLAN.md R5),
three wrist joints sit between `upper_arm` and `tip`. elbow_pitch then needs a body on `elbow_link` (an `elbow`
mount), and each wrist joint needs a body on its child link before its angle can be read from poses.

Mount rules:
- **4–5 markers, in an asymmetric pattern** that is unique across all mounts, so Motive never swaps bodies.
- **A wide baseline.** Angular noise is roughly marker noise divided by baseline: 0.1 mm over 100 mm is about 0.06°.
  The effect H1 looks for at the shoulder is about ±0.38° of designed backlash (`docs/hardware.md`). Aim for ≥ 80 mm
  between the outermost markers.
- **Rigid on the link.** The mount bolts to existing holes or clamps on, and never flexes. A wobbling mount reads as
  drive compliance.
- Clear of the arm's sweep inside the safe box. Check it against the submodule's link meshes before printing.

## Joint angles from poses

The joint angle is not read from any single body's orientation. Per session, per joint *j* with parent body P and child
body C:

1. **Axis fit.** Sweep joint *j* slowly over its safe range, with the others still. The relative rotation is
   `R_PC(t) = R_P(t)ᵀ R_C(t)`. Then `R_PC(0)ᵀ R_PC(t)` is a rotation about one fixed axis. Fit that axis as the
   principal direction (SVD) of the rotation vectors `log(R_PC(0)ᵀ R_PC(t))`. Store it in `session.json`.
2. **Angle.** `q_mocap(t)` is the signed angle of `R_PC(t0)ᵀ R_PC(t)` about the fitted axis. Its sign is set to match
   the URDF's positive direction, which E0 confirms.
3. **Zero.** Offset `q_mocap` so it equals `q_enc` at the session's reference pose: a jig pose, or the home switch's
   edge if wired. Report the offset.
4. **Residual.** The rotation left over off the fitted axis is bearing play and link compliance. Log its RMS too.
   It is a free extra measurement of the drives.

The tip position for reaching is the `tip` body's origin plus a fixed offset, expressed in the robot's `base_link`
frame. The mocap-to-`base_link` transform comes from the `base` body plus its mount's known place on the CAD
`base_link`, cross-checked by the fitted base_yaw axis, which must be vertical through the base's centre.

## Each session

1. Motive calibration (wanding) and ground plane. Record the calibration's mean error.
2. Rigid bodies loaded from the saved definitions. Check their names against the table above.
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
