# Data

No dataset exists for this arm, so the project records its own. Every real-robot trial logs three streams, the
commanded targets, the motor encoders and the OptiTrack poses, on **one clock: the logging PC's `CLOCK_REALTIME`**,
in ns (`time.time_ns()`). That is the clock the kernel uses for receive timestamps on both SocketCAN frames and UDP
sockets.

## Layout

```
data/                                   git-ignored; the shared copy lives where PLAN.md "Open decisions" says
  <session>/                            one bench sitting: one zeroing, one OptiTrack calibration
    session.json                        date, people, joint map, reductions, MKS settings, zero offsets,
                                        rigid-body definitions, fitted joint axes, this repo's commit,
                                        the robotic-arm submodule's commit
    <trial>/
      meta.json                         experiment (E1 / E2), method (M0–M4), trajectory or target, params,
                                        split (train / test), result notes
      cmd.npz                           t_ns, joint, target_counts, speed_rpm, acc
      enc.npz                           t_ns (round-trip midpoint), rtt_ns, joint, counts
      mocap.npz                         t_ns (kernel receive time), frame_id, motive_timestamp,
                                        mid_exposure_ticks, data_received_ticks, transmit_ticks,
                                        body_id, pos[3], quat[4] (x y z w), marker_error
```

Session names are `YYYY-MM-DD_<short-tag>`. Trial names are `<exp>_<joint-or-reach>_<traj>_<rep>`, for example
`e1_shoulder_sin20-2.5_r3`.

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
- **OptiTrack**: `t_ns` is the kernel receive time of the NatNet packet (`SO_TIMESTAMPNS` on the UDP socket). The
  frame's camera mid-exposure and transmit ticks are logged raw. The estimated capture time is
  `t_ns − (transmit − mid_exposure) / HighResClockFrequency`, plus a sub-ms LAN transit that is ignored
  (`docs/mocap.md`).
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
lives is an open decision in `PLAN.md`.
