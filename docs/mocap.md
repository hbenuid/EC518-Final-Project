# OptiTrack

OptiTrack is the ground truth. It measures the links themselves, after the belts and the cycloidal drive, where the
motor encoders cannot see. Access to the lab is arranged. Session dates are decision D5 in `docs/project-log.md`.

## Rigid bodies

Fourteen balls are glued straight onto the links (Dec 6), with no printed mounts (`docs/project-log.md` D6). Their spots live in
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
| `arm_upper_arm` | `upper_arm_link` | U1–U6, 14 mm | base_yaw and shoulder_pitch, relative to `base` |
| `arm_forearm` | `forearm_link` | F1–F4, 14 mm | elbow_pitch, relative to `upper_arm` (and forearm_roll, once it is driven) |
| `arm_tip` | `wrist_roll_link`, the gripper's body, not its jaws | G1–G4, 14 mm | `tool0`'s position, for the reach error (and the wrist joints, once driven) |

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
  moves, so a flip shows as a jump in its logged pose and is rejected. With all balls seen: upper arm 27 mm,
  forearm 25 mm, tip 10 mm (14, 9 and 15 mm with the first three balls each). Between bodies, three balls can nearly
  match three of another body's: F1–F3 and U2–U4 differ by at most 4 mm in each side (11.5 mm before U4). Each whole
  body's pattern stays ≥ 12.8 mm RMS from any as many balls of another, closest the tip's four as U1, U3, U4, U6.
- **A spare ball on every body.** A three-ball body loses tracking whenever one ball is hidden: a gap in the log, not
  a wrong pose. So every body has more: the base five, the upper arm six, the forearm and the tip four each. The
  logger's check reports each body's longest gap.
- **A wide baseline.** Angular noise is roughly marker noise divided by baseline: 0.1 mm over 100 mm is about 0.06°.
  The effect H1 looks for at the shoulder is about ±0.38° of designed backlash (`docs/platform/hardware.md`). Outermost
  balls: base 220 mm, upper arm 160 mm, forearm 149 mm, tip 97 mm.
- **On the right link.** Some parts sit on one link but turn with the next: the cycloidal drive's shell ring and
  housing bolts (`upper_arm_link`, not `shoulder_link`), the elbow's 90T and its screws (`elbow_link`), the roll pulley
  (`forearm_link`), and the jaws.
- **Clear of the arm**, checked in CAD over each joint's range. Closest in E1: B4, about 6 mm from the turret's
  `j1_motor_leg` at its nearest over a full base_yaw turn; U2, about 12 mm from the elbow's 90T; U3, about 14 mm from
  `j1_coupler`. Once forearm_roll is driven (R5), F2 comes within about 1.5 mm of the roll belt idler's screw at URDF
  +26° to +50°, and F3 within 1–2.5 mm of `elbow_link` at +158° to +166°: re-check before driving it. The Dec 7
  balls, over the dashboard's saved ranges (robotic-arm's check): U6 clears `shoulder_link` by ≥ 22.7 mm, F4 the
  wrist by ≥ 7.7 mm. G4, on the gripper cage's bottom lip, stands in the path of the wrist_roll home fin, which is not
  on the arm yet: up to 3.5 mm into it from about +39° to +102° of the arm's angle. Before the fin goes on, G4 moves
  or wrist_roll's range stays out of that zone (robotic-arm `cad/docs/open_issues.md`).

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

## The viewer: where OptiTrack puts the arm

`simgap.mocap.view` draws the arm where OptiTrack tracks it, beside the arm the encoders describe.

```
uv run python -m simgap.mocap.view register --natnet                   # from the balls: no motion
uv run mjpython -m simgap.mocap.view live --registration runs/mocap/<date>_natnet/registration.json
uv run mjpython -m simgap.mocap.view replay --session data/<session> --trial <trial> [--speed 2] [--loop]
```

On macOS the window needs `mjpython`, MuJoCo's launcher. `register` doesn't.

- **The registration** finds where each Motive body sits on its link (`simgap.mocap.register`). Three ways:
  - `--natnet`, the usual one: each body's balls as Motive defines them (`simgap.mocap.natnet`), matched to their
    spots in `markers.json`. Every labelling is tried; the closest fit wins, and the next one shows how unambiguous it
    was. No motion. It is as good as the spots, a few mm. Motive's raw definitions are kept beside it.
  - `--session`: a session's base_yaw and shoulder sweep trials (`simgap.record.e1 run ... --only sweep`), each pose
    beside the encoder angle of its moment: the robot-world/hand-eye problem, solved in closed form (Shah 2013). The
    sweeps go there and back, so the stream's lag behind the encoder pulls both ways and cancels.
  - `--snapshots`: still poses kept by `snap`, each with the angles the dashboard shows, typed in (the preset,
    base_yaw moved, the shoulder moved). The same solve.

  It is written to `runs/mocap/<name>/registration.json`, with how well it fits. It holds while Motive's body
  definitions and the glued balls do: re-register after either changes.
- **Checking the balls.** `register --natnet` prints how far each ball's `markers.json` spot is from where Motive
  measures it, given the best fit. Dec 6: base 1.8 mm RMS, upper arm 1.6, forearm 4.2 (F3 5.4), gripper 2.5; the
  next-best labellings were 42, 13, 11 and 16 mm, so each match is unambiguous. A correction to a spot is a
  robotic-arm PR (`AGENTS.md`).
- **Orange links** sit where their Motive body puts them: base, upper arm, forearm, gripper. The turret, elbow block
  and wrist are drawn from the joint angles read off the tracked links, in a paler tone. White spheres are the balls
  at their `markers.json` spots, so a ball Motive sees elsewhere stands out.
- **The blue ghost** is the arm at its encoder angles. In replay these are the trial's encoder, the hold pose and the
  preset. Live, they are the angles robotic-arm's dashboard sends one way over UDP to `127.0.0.1:8766`, 20 times a
  second (`docs/platform/robotic_arm.md`), for the joints it shows and counts from your homing. A joint it doesn't give stands
  where OptiTrack puts it. The line under the title says whether the angles arrive.
- **The text** gives each joint's angle from the encoder and from OptiTrack, in the arm's own degrees. It also gives
  each tracked pair's off-axis residual, each tracked link's gap from the ghost at its far end (mm, deg), and how far
  the base has moved since the first frame.
- **wrist_roll, Dec 6:** at rest near the preset, OptiTrack put wrist_roll at about URDF 169.9° where the
  dashboard's stream gave −1.1° (its 0): about 171° apart, good to a couple of degrees (the gripper's balls fit
  `markers.json` at 2.5 mm). We checked the arm: OptiTrack's gripper matches the real one, so the ball spots are
  right and the real gripper sits half a turn from where the URDF put it. We chose to fix the mapping, not
  the gripper: robotic-arm #221 moved wrist_roll's URDF offset from −1.1 to 178.9 (pinned at `748e311`).
- **Every joint against the dashboard, Dec 6, after #221** (one pose, the arm at rest; OptiTrack minus the dashboard,
  URDF degrees): base_yaw −0.1, shoulder_pitch +5.2, elbow_pitch +7.7, forearm_roll −2.0, wrist_pitch +0.6,
  wrist_roll −6.0. The registration is good to about 1–2° (the ball spots), so base_yaw agrees, and the shoulder's
  and elbow's gaps are real: a home switch that trips a few degrees from the CAD's home angle would give a constant
  offset, sag under gravity a load-dependent one. E1's poses split the two. base_link's Z leans 1.6° from Motive's up
  (the table, or Motive's ground plane).
- **The upper arm drops out at the preset, Dec 7.** With three balls it has no spare: one ball hidden or confused and
  the body is lost, and at the preset (the upper arm level over the base's back) it vanished twice, while the
  forearm and gripper, also three balls each, stayed. Motive's body was re-made: its layout fits `markers.json` at
  3.7 mm RMS (U3 5.0 mm; 1.6 mm on Dec 6). Two more balls went on the upper arm the same day, U4 on the elbow
  gearbox's flange and U5 under the slab (robotic-arm #223, spots from photos, pinned at `29451b2`), and Motive's body
  was re-made from all five: it fits `markers.json` at 3.8 mm RMS (U2 1.4, U1 2.9, U4 2.4, U3 4.3, U5 6.0 mm; the next
  labelling 16.8 mm), registered as `runs/mocap/2026-12-07_natnet5_old`. All four bodies then streamed at 120 Hz at the
  preset. U5 sits 6 mm from its photo estimate, past its ±5 mm: a correction to its spot is a robotic-arm PR.
- **A fourth ball on the forearm and the tip, Dec 7.** Three more balls were glued on: U6 on the upper arm's top
  strip, F4 on the forearm's side strip, G4 on the gripper cage (robotic-arm, pinned at `6d5fb21`). Motive's bodies
  are re-made from all their balls, then re-registered: `register --natnet` refuses a body whose Motive ball count
  differs from `markers.json`'s, and `runs/mocap/2026-12-07_natnet5_old` predates the new balls. Every registration made before the 19-ball bodies ends in `_old` (Dec 8): the windows use the newest that doesn't, and refuse a run with OptiTrack while there is none.
- **The 19-ball bodies, Dec 8.** Motive's four bodies were re-made from all their balls and registered as
  `runs/mocap/2026-12-08_natnet`: base 1.9 mm RMS, upper arm 2.9, forearm 4.4 (F3 5.4), tip 2.9; the next labellings
  42, 28, 24 and 10 mm. The same evening the elbow's home sensor fell off and was put back in a new place, so its home
  angle changed (−40.3 → 5.3, set by us on the arm; robotic-arm `1c0e0bc`, its limits, preset and URDF offset
  unchanged). At the preset, OptiTrack minus the encoder, arm degrees: base_yaw −1.2, shoulder_pitch −4.3,
  elbow_pitch −0.6, forearm_roll −0.9, wrist_pitch +1.0, wrist_roll +0.4. The elbow's old few-degree offset (Dec 6
  above) went with the old sensor spot, so elbow angles from before Dec 8 compare with later ones only with care.
- **The encoders against OptiTrack before every run.** Both recording windows (the current one and E1's outdated one) refuse to
  move the arm unless every joint OptiTrack pins down agrees with its encoder within 15° (`view.disagreements`), the
  three driven joints among them: a motor power cut restarts the boards' counts without the homing check noticing
  (`docs/platform/robotic_arm.md`). wrist_roll is left out (`view.SLIPPING`, our call, Dec 9): its drive slips (Lab 1),
  so OptiTrack sees the gripper, not the motor, and Lab 2 stopped on it 64° apart after three runs. A power cut still
  shows on the other joints, whose boards lose their counts with it.
  After re-homing, Dec 7 at the preset, with the five-ball upper arm (OptiTrack minus the dashboard): base_yaw −1.9°,
  shoulder −3.4°, elbow −0.4°, forearm_roll +2.0°, wrist_pitch −0.7°, wrist_roll −10.1°.
- **The live guard, during every run** (`simgap.record.guard`, our request, Dec 7): ten times a second the window
  takes the newest poses, checks each joint OptiTrack pins down against its encoder (20°, looser than the start's 15°
  for the two streams' lag in motion), and measures the arm with OptiTrack's angles against the table (3 cm) and
  itself (5 mm). Either stops the run. A frame without the base is passed over, so a tracking gap does not stop a
  run. The Dec 7 fall (the shoulder's ground wire) went −7°, −11°, −44° within half a second: the guard stops it at
  the third frame, and the recorder sooner, on the shoulder board's silence (0.25 s).

## Each session

1. Motive calibration (wanding) and ground plane. Record the calibration's mean error.
2. Rigid bodies loaded from the saved definitions. Check their names against the table above. In the first session,
   and after any ball is re-glued, cover each ball in turn with a finger and check the body drops out or holds, and
   never flips.
3. **Noise floor**: 30 s with everything still, giving the per-body position and angle σ.
4. Axis-fit sweeps for every assembled joint.
5. Sync move (`docs/data.md`).
6. The experiments, robotic-arm's dashboard closed, from the recording window
   (`uv run python -m simgap.record.window`). It previews each run in sim, then runs and records it, showing the
   arm as OptiTrack sees it beside the sim preview's and saving a video of each trial. Its "record" box also takes the
   rest (step 3) and the sync moves (steps 5 and 7), so a session's noise floor and sync moves land in its own folder.
   E1's recording window (`uv run python -m simgap.record.app`) is **outdated since Dec 8** (our call): it
   still works, for E1's single-joint trials, and says so in its title and a banner.
7. Sync move again at the end.

## Streaming (MQTT, the RASTIC lab)

Motive (3.4.1.1, on `172.16.0.27`) streams NatNet 4.2 over unicast. A relay on the lab's server (`rasticvm.internal`,
`172.16.0.100`) is its NatNet client and republishes each rigid body to the lab's MQTT broker there (port 1883,
reachable only on the lab network), one topic per body, `rb/<Motive name>`, as JSON: `pos` [x, y, z] in metres, `rot`
[qx, qy, qz, qw], in Motive's frame (Y up), and a `metadata` block: `tracking_error`, `frame_number`,
`camera_mid_exposure_ns`, `data_received_ns`, `transmit_ns` and `motive_timestamp`. The individual balls are not
relayed. The relay reports its own health on `mocap/health/*` (its config, frame rate, jitter, dropped frames). The
mpc-quadrotor-landing project flew a Crazyflie on this stream. The broker, and the topic each of our bodies arrives on,
are in `configs/mocap.toml`; the bodies carry an `arm_` prefix in Motive because the lab is shared.

`simgap.mocap.logger` subscribes with paho-mqtt (the `robot` extra), stamps each message with `time.time_ns()` as it
arrives, the clock the encoders use (`docs/data.md`), and keeps the raw payload beside the parsed pose, so the metadata
is not lost. `simgap.record.e1` and `simgap.record.policy` record the poses that arrive during each trial into its
`mocap.npz`.

**At the lab, first:** `uv run python -m simgap.mocap.logger` listens for 5 s and prints, per body, whether it
streams, its rate, its longest gap and how still it reads. A body that prints NOTHING is not defined, or not named as
`configs/mocap.toml` says, in Motive, or its markers are hidden. "Cannot reach the MQTT broker" means this computer is
not on the lab network. Dec 6, the arm at rest: all four bodies at 120 Hz, position scatter ≤ 0.06 mm, one 116 ms gap
shared by all four (the relay; its health topic reported 27 frames dropped in 5 s).

**Timing.** The relay forwards Motive's own clock (`camera_mid_exposure_ns`, `data_received_ns`, `transmit_ns`,
`motive_timestamp`) beside our arrival stamp. Arrival times are rough: the relay delivers frames in bursts, 5–150 ms
after the least-delayed frame (21 ms median; Dec 8, Lab 1), so a 50 Hz grid read by arrival time missed about 30 % of
moments. Motive's `motive_timestamp` runs every 8.333 ms without a gap, so `simgap.mocap.angles.pose_times` dates each
pose by it, put on our clock by the least-delayed frame of the trial (stable within 1–2 ms over a trial). What that
frame still took to arrive is measured by the sync moves (`docs/data.md`, `simgap.mocap.angles sync`): in Lab 1
OptiTrack ran **12–13 ms** behind the encoders at the session's start and end alike (sync_r1, r2, r3), with 0.10–0.11°
RMS left on the step. By arrival time instead it was 33–34 ms, 0.15–0.16° RMS. q_mocap is read at pose time minus
that shift.

**The wrist_roll drive slipped in Lab 1** (found Dec 9, from OptiTrack against the encoders, run by run). In DR train-1
to train-5 of round 1, OptiTrack saw the gripper turn 63–96 % of the encoder's motion about wrist_roll's axis; from
train-6 of round 1 (22:49) to the end of the session (every test run, DR and nominal, and all of round 2), 0–10 %,
while the encoder turned 30–134° a run, and what was left off the fit stayed near 1°: the gripper did not roll.
forearm_roll and wrist_pitch followed their encoders throughout (0.95–1.02 of their motion). Dec 7's 0.83 (`docs/project-log.md`
P1) was most likely the same slip.

**NatNet direct, for the balls.** `simgap.mocap.natnet` asks Motive once over unicast (NAT_CONNECT, then
NAT_REQUEST_MODELDEF on port 1510) for its model definitions, which hold every body's balls in the body's own frame, and
says goodbye; it never takes frames. NatNet 4.2 adds a quaternion after each rigid body's offset, which older readers
(and the `natnet` 0.3.0 client) don't skip. Motive also answers in other clients' layouts (the relay's, with no size per
data set); a reply that doesn't read as 4.2 is passed over and asked for again.
