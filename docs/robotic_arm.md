# Using robotic-arm from here

robotic-arm is the arm itself: its CAD, its robot description and its motor software. This repo uses it through the
submodule `third_party/robotic-arm`, pinned to one commit (`29451b2`; the signatures below were checked at `732ce27`, and nothing in the package changed since). This
repo reads it and never edits it. A newer robotic-arm comes in only when the pin is moved on purpose (`AGENTS.md`),
and a fix to the arm's data goes back to robotic-arm (the end of this page). Drafted by a robotic-arm session from
its code, Dec 6, and fitted to this repo.

## The motor package

The `robot` extra installs it, editable, from `third_party/robotic-arm/software/control` (`pyproject.toml`'s
`[tool.uv.sources]`): `uv sync --extra sim --extra cpu --extra robot`, then `import robotic_arm`. It needs only
python-can and pyserial. robotic-arm's `cad/` is a separate uv project (build123d): this repo never installs or runs
it.

| module | what this repo uses it for |
|---|---|
| `robotic_arm.config` | `JOINTS`: each joint's name, CAN id, gear ratio, sign. Its `limits_deg` / `home_deg` are the CAD's, kept for the CAD's tests: no move uses them |
| `robotic_arm.settings` | `load()` → the arm's saved settings (`arm_settings.json`); `.joint(name)` → limits, home angle, speeds, ramp, `to_urdf(deg)` |
| `robotic_arm.arm` | `Arm`: read the encoders, move the joints, stop, on the bus. Experiments reach it through `simgap.robot.arm` (below) |
| `robotic_arm.kinematics` | `load()` the URDF model, `forward()` / `position()` the links for given angles, `load_markers()` the tracker balls |

## The arm's data files (read them, never write them)

| file in `third_party/robotic-arm/` | what | read with |
|---|---|---|
| `cad/robot/arm.urdf`, `cad/robot/meshes/*.stl` | links, joints, frames (the source of truth); meshes in mm (`scale 0.001` in the URDF) | `kinematics.load()`; the sim builds its MuJoCo model from the URDF (`simgap.sim.scene`) |
| `cad/robot/markers.json` | the OptiTrack balls: link, size, spot and normal in the link's frame (mm), how each was placed | `kinematics.load_markers()` → `Marker`, `.centre()` (metres) |
| `software/control/src/robotic_arm/arm_settings.json` | each joint's limits, preset, home angle, speeds, ramp, URDF mapping, as the user set them on the dashboard | `settings.load()`; `simgap.record` copies it into each `session.json` |

## Angles: two kinds, and the counts

- **Arm angle** (degrees): what the dashboard shows, what `Arm` reads and moves in, and what the saved limits and
  `configs/e1.toml` use. Its 0 is the joint homed and at its preset; its sign follows
  `config.JOINTS[...].sign`.
- **URDF angle**: the CAD's. `settings.load().joint(name).to_urdf(deg)` = `urdf_offset_deg` + `urdf_direction` × the
  arm angle, in degrees. It can pass ±180: the real gripper sits half a turn from the CAD's, so wrist_roll's
  0 is URDF 178.9 (robotic-arm #221), past the URDF's ±166 limit. `kinematics.forward(model, {joint: urdf_deg})` takes URDF angles in **degrees** (the jaws in
  mm) and returns each link's frame in `base_link` (metres). The sim and `simgap.mocap.register.ArmFK` take the same
  angles in **radians** (MuJoCo), from the same URDF.
- **Counts**: the boards' encoder units. `enc.npz` stores them raw; `Joint.counts_to_deg` turns them into arm angles.

## On the arm (experiments)

- **One program on the CANable at a time.** Close the dashboard before a run here, and run nothing else on the bus.
  slcan does not lock the serial port, so a second program would open it too and each would read part of the
  other's replies: `connect()` asks lsof and refuses (`BusyError`) while another program has the port open.
- **Use `simgap.robot.arm`**, not `Arm` directly: `connect()` opens the bus, checks the homing, sends every 0xF5 at
  the joint's saved normal speed (down to a whole RPM) and saved ramp `acc`, inside its saved Min / Max, sends 0xF7 to
  every board on Ctrl+C, STOP or any error, saves the homing on the way out, and has the dry run (`AGENTS.md`). Under it, `robotic_arm` does this:
  - The bus: `CANInterface("/dev/cu.usbmodem…", "slcan")` on the Mac (the CANable's serial port, 500 kbit/s), or
    `CANInterface("can0", "socketcan", bitrate=None)` on Linux.
  - `arm = Arm(can)` loads `arm_settings.json`. Use it as `with Arm(can) as arm:` (or call `arm.save_homing()`
    before letting go of the bus), so the encoders' last readings go back to the homing record and the dashboard
    started next keeps your homing.
  - `arm.check_homing()` lets moves go out: all six joints homed by the user in the dashboard (a homing run; a
    reference set by hand doesn't count), each on the same board and sign, its encoder within 40 counts of where
    the last program left it. Otherwise `HomingError` names each joint that fails, and nothing moves. After it,
    each joint's angles count from that homing. The record is `~/.config/robotic-arm/homing.json`
    (`robotic_arm.homing.default_path()`); nothing here writes it but `save_homing`.
    **It can pass on a lost homing.** Dec 7, after the motor power had gone off and on: the check passed, yet the
    elbow, forearm_roll and wrist_pitch read within 0.5° of their home angles and the shoulder 32.5° (past its Max)
    while OptiTrack put the whole arm at its preset, 20-85° away. The boards' counts had restarted and the record
    agreed with them. So both recording windows (the current one and E1's outdated one) also check the encoders
    against OptiTrack before they move (`simgap.mocap.view.disagreements`, `AGENTS.md`). The fix to the check itself belongs
    in robotic-arm.
  - `arm.read_positions(names)` → `{name: JointSample(deg, counts, timestamp)}`: the arm angle from each board's
    0x31 reply; `timestamp` is python-can's receive time for that reply.
  - `arm.move_joints({name: deg}, speed_dps=…, acc=…, limits=…)`: 0xF5 to each board, once `check_homing` has
    passed (any motion before it, through `send_all` too, raises `HomingError`). Every target is checked
    against the saved limits and top speed (and `limits`, the experiment's own, which can only narrow them) before
    anything is sent: one bad target raises `joint.LimitError` and nothing moves. Returns which boards accepted.
  - `arm.emergency_stop()`: 0xF7 to every board. It and `read_positions` need no homing.
- **Homing is the user's, from the dashboard only.** `Arm` refuses 0x90, 0x91, 0x92, 0x9A, 0x80, 0x3F and 0x41
  (homing setup, homing, set zero, single-turn zero return, calibration, restoring defaults, restart) with
  `HomingError`. Go through `Arm`, never `MotorDriver` directly, or the guard doesn't apply.
- **The dashboard's safety is not in the package**: no page-silence stop, jog keep-alive, landing (drift) check,
  S-curve smoothing or homing routines. A runner here provides its own stop (Ctrl+C sends 0xF7 to every board), and
  the motor power switch stays in reach.
- **Mixed firmware**: shoulder_pitch and elbow_pitch run V1.0.6, the others V1.0.9. Some replies differ (0x3B, 0x40);
  `motor_driver.py`'s docstrings say which.
- **The dashboard's API is the page's, not a program's.** Every `/api/` GET but `/api/twin` counts as the page being
  alive, so a script polling it would keep the dashboard's page-silence stop from firing. Nothing here calls it.
- **The dashboard's angles, for a program**: it sends them one way over UDP to `127.0.0.1:8766` (`--angles-port`, 0
  turns it off), 20 JSON datagrams a second, while it runs. Each is `{"v": 1, "t_ns", "simulated", "joints": {name:
  {"deg", "urdf_deg", "t_ns", "homed", "referenced", "online"}}}`: the dashboard's angle, the URDF angle through its
  own saved settings, and the encoder reply's receive time on `time.time_ns()`'s clock. `deg`, `urdf_deg` and `t_ns`
  are null before a reading; use them only where `homed` or `referenced` is true. Nothing on it can move, home, zero
  or change a setting, it never counts as the page, and only one program can listen. `dashboard/share.py` has the
  format; `v` goes up on any change. `simgap.mocap.view` reads it for its encoder ghost.

## When the arm's data needs a change

Never edit the submodule. A change to the arm (a limit, a ball's spot, a frame) is the user's call. A robotic-arm
session makes it there, on a branch and a pull request into its `main`, and this repo picks it up with a pin bump
(`AGENTS.md`). Settings the user saves on the dashboard land in robotic-arm's own checkout. This repo sees them only
after they are committed and merged there and the pin is moved here, as the shoulder's re-set home was at `898194f`.
A single live settings file for every program is being considered, not decided.
