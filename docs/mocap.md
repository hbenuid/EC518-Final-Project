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
| `tip` | the locked wrist or gripper, near `tool0` (D1: full arm) | elbow_pitch, relative to `upper_arm`, and the reach error |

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

## Streaming (NatNet)

Motive streams rigid-body poses over NatNet to the logging PC (Fedora), over the network. `src/simgap/mocap/`
receives them and timestamps each frame on the host clock (`docs/data.md`).

**Client: `natnet` 0.3.0** from PyPI (TimSchneider42/python-natnet-client, MIT, pure Python). It is in the `robot`
extra. It handles NatNet 4.x and binds multicast correctly on Linux. The alternatives, and why not:

| client | why not |
|---|---|
| The official SDK's `PythonSample/NatNetClient.py` | Copies of it bind the multicast socket to the interface IP, which on Linux often delivers only data descriptions and no frames. It works over **unicast**, so keep it as the fallback. |
| `motioncapture` (libmotioncapture) | Its Python binding exposes no timestamps or latency |
| `optitrack`, `NatNetClient` 0.8.3, `mje-nz/python_natnet` | Windows-only, unmaintained since 2018, and NatNet 3 only, respectively |

Known gaps in `natnet` 0.3.0, from reading its code:
- it skips the precision (PTP) timestamp fields added in NatNet 4.1, so the flags after them may be misread
- it does not parse `HighResClockFrequency`

Verify both against a live stream in task O2, and patch or parse around them in `simgap.mocap`.

**Rate.** NatNet sends one frame per camera frame, and the stream cannot be throttled separately. Decimate on the
client if needed. The camera rate in this lab is unknown: record it in `session.json`. 120–240 Hz is typical.

**Timestamps in each frame** ([OptiTrack latency docs](https://docs.optitrack.com/developer-tools/natnet-sdk/latency-measurements)):
- `fTimestamp`: seconds on Motive's clock
- `CameraMidExposureTimestamp`, `CameraDataReceivedTimestamp`, `TransmitTimestamp`: host ticks, divided by
  `HighResClockFrequency` (from the server-info packet)
- System latency = transmit − mid-exposure, which is valid only with Ethernet cameras (mid-exposure is 0 otherwise).
  Software latency = transmit − data-received.

No Python client offers the native SDK's clock sync (`SecondsSinceHostTimestamp`). So the logger takes the kernel
receive time and subtracts the system latency, and the sync move cross-checks the result (`docs/data.md`). A sharper
option, if needed: fit a lower-envelope linear map from mid-exposure ticks to receive time across the session. That
also absorbs drift between the Motive PC's and the logging PC's clocks.

**Before lab time.** Test `simgap.mocap` against Motive playing back a recorded take, or a fake NatNet sender that
replays a capture, so lab sessions are spent on data, not debugging.
