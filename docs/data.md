# Data

No dataset exists for this arm, so the project records its own. Every real-robot trial logs three streams, the
commanded targets, the motor encoders and the OptiTrack poses, on **one clock: the logging PC's `CLOCK_REALTIME`**,
in ns (`time.time_ns()`). That is the clock the kernel uses for receive timestamps on both SocketCAN frames and UDP
sockets.

## Layout

```
data/                                   git-ignored; the shared copy lives where docs/project-log.md "Open decisions" says
  <session>/                            one bench sitting: one zeroing, one OptiTrack calibration
    session.json                        date, people, joint map, reductions, MKS settings, zero offsets,
                                        rigid-body definitions, fitted joint axes, this repo's commit,
                                        the robotic-arm submodule's commit
    <trial>/
      meta.json                         experiment (E1 / E2), method (M0–M4), trajectory or target, params,
                                        split (train / test), the speeds and ramps sent, the joint map, result notes
      cmd.npz                           t_ns, joint, target_counts, speed_rpm, acc, accepted
      enc.npz                           t_ns (round-trip midpoint), rtt_ns, joint, counts; every joint is read
                                        once before the first command and once after the last, the held ones too
      mocap.npz                         t_ns (arrival time), body, pos[3], quat[4] (x y z w),
                                        motive_timestamp, payload (the raw JSON message)
      policy.npz                        E2 only, one row per policy step: t_ns, the angles observed (q_urdf),
                                        their velocity, the observation (36), the action held (the policy's, asked
                                        where `decided`, every 0.1 s for v4b), the joint targets (goal_urdf) and the
                                        arm degrees sent, the target active, the preview row the arm was closest to
                                        and how far off it each joint was (stray_deg)
      preview.npz                       E2 only: the sim's run the trial was checked against (t_s, q_urdf, segment,
                                        action, goal_urdf, tip), from where the arm stood
    runs/<YYYY-MM-DDTHH-MM-SS>/         one run of the recorder: everything it did, in order
      route.json                        each step (a move into position, a trial, or E2's policy and its way
                                        back), its start and end t_ns, done
      moves.npz                         the moves into position (E1) or back to the start (E2): cmd_* and enc_*
                                        columns as in a trial's files
    videos/<trial>.mp4                  the recording window's view during the trial: the arm at its encoder
                                        angles and where OptiTrack tracks it, and beside it a panel with the
                                        run's time (m:ss.ss) and the angles
```

Sessions go in the main checkout's `data/`, also when the code runs from a git worktree of it (`recorder.data_root`):
the recording windows open on today's, `data/YYYY-MM-DD_e1` and `data/YYYY-MM-DD_e2`. Session names are
`YYYY-MM-DD_<short-tag>`. A folder ending in `_old` is kept for the record but predates the arm's current settings
(our call, Dec 8): `data/2026-12-07_e1_old`, recorded before wrist_roll's sign changed (its own session.json
still names it `2026-12-07_e1`), and the OptiTrack registrations made before the 19-ball bodies,
`runs/mocap/*_old`, which the windows never use. Trial names are `<exp>_<joint-or-reach>_<traj>_<rep>`, for example
`e1_shoulder_pitch-loaded_sin10-6_r3`, or `e1_all_<motion>_<rep>` for the all-joints set (`e1_all_hops-s2_r1`) and `e1_every_<motion>_<rep>` for the
every-joint set, the wrist included (`e1_every_wander-s3_r2`). A policy run on the pose reach (E2) is one trial,
`e2_pose_<method>_<run>_<rep>` (`e2_pose_dr_test-04_r2`, `e2_pose_dr_train-3_r1`: the run of
`configs/pose_targets.toml`), its targets in meta.json with each one's start and end; a
run that was stopped keeps what it recorded as `<trial>_stopped`. E2's meta.json holds every joint's zero, the held
ones' too. A dry run (simulated boards) records into `<session>_dry`.

**A recording replays in sim from its files alone** (our requirement, Dec 7): every command carries its time,
target, speed and ramp, every joint's angle is read at each trial's start and end, and `session.json` holds the
joint map (gear ratio, sign, zero) and the URDF map. `simgap.record.replay` rebuilds a trial, or a whole run from its
`runs/` folder, through the sim's actuator model and gives `q_sim` beside the encoder. On simulated boards it follows
the recorded encoder within 0.3° on every joint.

Raw streams are stored as recorded, with no resampling, smoothing or zero-shifting. Every derived quantity (`q_enc`,
`q_mocap`, `q_sim`, the gap terms) is computed by `src/simgap/analysis/` from the raw files plus `session.json`, so a
better axis fit or clock correction re-derives everything.

`.npz` is the default container: no extra dependency, and the sizes are small (3–7 joints × ~200 Hz × minutes). Switch
to Parquet only if multi-session queries get slow.

## The one clock

- **Commands**: `t_ns` is taken just before the CAN frame is sent.
- **Encoders**: polled reads are request/response round trips. `t_ns` is the midpoint and `rtt_ns` its duration, so
  the uncertainty is visible. With auto-reports (0x01) or SocketCAN (D7), `t_ns` is the frame's kernel receive
  timestamp. With slcan, python-can stamps `time.time()` after the USB path, which is worse but on the same clock.
- **OptiTrack**: `t_ns` is the time the logging PC received the pose from the lab's MQTT broker (`docs/mocap.md`).
  The relay delivers in bursts, so analysis dates each pose by Motive's own frame time instead, put on this clock by
  the trial's least-delayed frame; the sync move below measures what is left (12–13 ms in Lab 1, `docs/mocap.md`
  "Timing").
- **No clock steps during a session.** chrony may slew the clock but not step it. Check with `chronyc tracking`
  before recording, and keep `makestep` limited to boot.
- **Check every session**: each session starts with a sync move, a sharp ~10° step on base_yaw. Cross-correlating
  `q_enc` and `q_mocap` across that step gives the residual offset between the two streams. Store it in
  `session.json`, and stop and investigate if it is more than a few ms or drifts between the session's first and last
  sync moves.

## Splits

The train/test split is part of the experiment config, committed **before** the data it governs is recorded
(`docs/experiments.md`). Test trials are never used to fit anything: not the delta action models, not the
reality-shaping identification, not the DR ranges. `meta.json` carries the split so analysis can assert it.

## Sharing

Raw data does not go in git. Both people need the same copy, on the logging PC and on SCC for fine-tuning. Where it
lives is an open decision in `docs/project-log.md`.
