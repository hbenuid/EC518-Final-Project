"""E1's recording window, outdated: preview a run in sim and scroll through it, then run it on the arm and record,
watching the arm as the encoders and OptiTrack see it, with a STOP.

    uv run python -m simgap.record.app

**Outdated since Dec 8** (the user's call; the window's title and banner say so): sessions run from the recording
window (`simgap.record.window`), which records the rest and the sync moves too. This window still works, for E1's
single-joint trials, and the recording window is built on it.

- **Pick** what to record (a joint's E1 trials, the all-joints set, the sync move or the rest) and the session
  folder, then **Check**: the run's route is laid out and checked in sim (simgap.record.safety): the dashboard's
  limits, speed and ramp, the table, the arm itself, the torque. Trials the session already has are left out.
- **Preview**: the arm moves through the route as the drivers' ramps would move it. During a run the timeline
  follows the run, and the panel gives the step, the seconds into it, the run's time and the clock. Drag the timeline, click a step
  in the list, or Play (space) at the speed chosen. Drag in the view to turn it, scroll to zoom. The arm turns red
  where a part comes too close.
- **Run on arm and record**: closes nothing for you. Close robotic-arm's dashboard first: only one program may use
  the CAN adapter, and the window refuses to connect while another has it. It reads where the arm stands, checks the
  encoders against OptiTrack (every joint within 15 deg, the three driven joints always among those checked: a power
  cut restarts the boards' counts without the homing check noticing), checks the route again from there, and asks
  before anything moves. Then the view shows the arm at its encoder angles (blue)
  and where OptiTrack tracks it (orange, through the newest registration in runs/mocap), with both angles beside it.
- **Video**: while each trial records, the view (both arms, nothing written over them) is saved to
  `<session>/videos/<trial>.mp4`, at FPS frames a second of real time, with a panel to its right: the run's time big
  at the top (m:ss.ss, as above the angles in the window), then the trial and every joint's encoder and OptiTrack
  angle.
  It is named so once the trial's data is saved; a trial that was stopped leaves `<trial>.partial.mp4`.
- **STOP** (or Esc) stops every motor within 50 ms (0xF7 to every board), as the dashboard's stop does; the motor
  power switch stays in reach too. A stopped run keeps the trials it finished: run it again to carry on.
- **Dry run** drives simulated boards instead of the arm, to try the whole run without it. It records into the
  session folder's name plus `_dry`, so its trials never mix with the arm's.
"""

from __future__ import annotations

import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from simgap.mocap import register as R
from simgap.mocap import view as V
from simgap.record import e1, recorder, safety
from simgap.record import guard as G
from simgap.record import trajectories as T
from simgap.robot import arm as robot

REPO = Path(__file__).resolve().parents[3]
WIDTH, HEIGHT = 720, 520
FPS = 30
WHAT = ("base_yaw", "shoulder_pitch", "elbow_pitch", "all", "every", "every-hops", "every-wander", "sync", "rest")
SPEEDS = ("1x", "5x", "10x", "30x", "100x")
PLAN_RGBA = (0.45, 0.6, 0.9, 1.0)
BAD_RGBA = (0.9, 0.15, 0.1, 1.0)
MONO = ("Menlo", 11)
OUTDATED = ("OUTDATED (Dec 8): run sessions from the recording window, uv run python -m simgap.record.window, "
            "which records the rest and the sync moves too. This window still works, for E1's single-joint trials.")


class TrialVideo:
    """An mp4 of the view, FPS frames a second of wall clock, written by a thread of its own so the window never waits
    on the encoder. A frame offered late is repeated, so the video keeps real time."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.q: queue.Queue = queue.Queue(maxsize=4 * FPS)
        self.next_t = time.monotonic()
        self.frames = self.dropped = 0
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self) -> None:
        import imageio.v2 as imageio

        writer = imageio.get_writer(self.path, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p",
                                    macro_block_size=8)
        try:
            while (frame := self.q.get()) is not None:
                writer.append_data(frame)
        finally:
            writer.close()

    def offer(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        while now >= self.next_t:
            try:
                self.q.put_nowait(frame)
                self.frames += 1
            except queue.Full:
                self.dropped += 1
            self.next_t += 1.0 / FPS

    def close(self, rename_to: Path | None = None) -> Path:
        self.q.put(None)
        self.thread.join(timeout=30.0)
        if rename_to is not None and self.path.exists():
            self.path.replace(rename_to)
            return rename_to
        return self.path


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    faces = ((("/System/Library/Fonts/Menlo.ttc", 1), ("DejaVuSansMono-Bold.ttf", 0)) if bold else
             (("/System/Library/Fonts/Menlo.ttc", 0), ("DejaVuSansMono.ttf", 0)))
    for name, index in faces:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


FONT = _font(13)
CLOCK_FONT = _font(40, bold=True)
CLOCK_TK = ("Menlo", 32, "bold")   # the run's time in the window, above the angles
PANEL_W = 560                      # the video's text panel, right of the view
PANEL_BG = (246, 246, 248)


def compose(img: np.ndarray, clock: str, text: str) -> np.ndarray:
    """A video frame: the view, nothing drawn over the arm, and to its right a pale panel with the run's time big at
    its top and `text` below (the user's call, Dec 8)."""
    h, w = img.shape[:2]
    im = Image.new("RGB", (w + PANEL_W, h), PANEL_BG)
    im.paste(Image.fromarray(img), (0, 0))
    draw = ImageDraw.Draw(im)
    x, y = w + 14, 12
    if clock:
        draw.text((x, y), clock, font=CLOCK_FONT, fill=(20, 20, 20))
        y = draw.textbbox((x, y), clock, font=CLOCK_FONT)[3] + 16
    draw.multiline_text((x, y), text, font=FONT, fill=(20, 20, 20), spacing=2)
    return np.asarray(im)


OLD = "_old"   # a registration or session folder ending so is kept for the record, never used for a new run


def newest_registration() -> Path | None:
    """The newest OptiTrack registration in runs/mocap that is not labelled old (OLD): those predate the arm's
    current balls or Motive bodies (the user's call, Dec 8). None until one is made."""
    found = sorted((p for p in V.RUNS.glob("*/registration.json") if not p.parent.name.endswith(OLD)),
                   key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


class Plan:
    """A checked route and its preview frames."""

    def __init__(self, what: str, checked: safety.Checked, sessions: dict, skipped: int):
        self.what, self.checked, self.skipped = what, checked, skipped
        self.frames = list(e1.frames(checked, sessions)) if checked.steps else []
        self.total = self.frames[-1][0] if self.frames else 0.0
        self.starts: dict[int, float] = {}
        for t, i, _, _ in self.frames:
            self.starts.setdefault(i, t)
        self.lines = e1.route_lines(checked, sessions)

    def at(self, clock: float) -> tuple[float, int, float, dict]:
        k = min(max(int(clock / e1.FRAME_DT), 0), len(self.frames) - 1)
        return self.frames[k]


class App:
    def __init__(self, root: tk.Tk, what: str = "base_yaw"):
        self.root = root
        root.title("simgap: E1 recording window (OUTDATED: use simgap.record.window)")
        self.cfg = T.load()
        self.sessions = e1.sessions_for()
        self.checkers: dict[tuple[str, ...], safety.Checker] = {}   # by the joints moved; built when first needed
        from robotic_arm.settings import load

        self.settings = load()                           # the dashboard's saved settings (its URDF map)
        self.urdf_map = V.settings_map()
        self.plan: Plan | None = None
        self.clock, self.playing, self.last = 0.0, False, time.monotonic()
        self.q: queue.Queue = queue.Queue()
        self.busy = False                                # a check or a run is going
        self.running = False
        self.stop = threading.Event()
        self.worker: threading.Thread | None = None
        self.live_enc: dict[str, float] = {}             # arm degrees, from the run's encoder readings
        self.logger = None                               # the run's MocapLogger
        self.tracker: V.Tracker | None = None
        self.registration = newest_registration()
        self.run_step: int | None = None
        self.run_step_at: float = 0.0                    # monotonic time the running step began
        self.guard_reason: str | None = None             # why the live guard stopped the run, if it did
        self.guard_wanted = True                         # the recording window's "live guard" box, read at Run
        self.run_started: float = 0.0                    # monotonic time the run's first step began
        self.run_dir: Path | None = None                 # the running session's folder
        self.video: TrialVideo | None = None
        self.video_trial: str | None = None
        self.live_text = ""
        self.run_clock = ""                              # the run's time while it runs, written big (m:ss.ss / total)
        self.frame: np.ndarray | None = None

        self._build_scene()
        self.open_on = what
        self._build_ui()
        root.bind("<Escape>", lambda _e: self.on_stop())
        root.bind("<space>", lambda _e: self.toggle_play())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.say("Dashboard settings every move keeps:\n" + e1.caps_line(self.sessions))
        self.say(f"OptiTrack registration: {self.registration or 'none current in runs/mocap (old ones end in _old): register before a run with OptiTrack'}")
        self.on_check()
        self.root.after(int(1000 / FPS), self.tick)

    # ---- the scene ---------------------------------------------------------------------------------------------------

    def _build_scene(self) -> None:
        self.model = V.build_scene(markers=True)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDTH, HEIGHT
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.enc_geoms = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith("enc/")]
        self.mc_geoms = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith("mc/")]
        self.enc_rgba = m.geom_rgba[self.enc_geoms].copy()
        self.mc_rgba = m.geom_rgba[self.mc_geoms].copy()
        self.qadr = {j: m.joint(f"enc/{j}").qposadr[0] for j in R.ARM_JOINTS}
        self.renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.05, 0.0, 0.25)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.25, 140.0, -18.0
        self.near = None    # a Clearance without slack, for the preview's live reading (built with the checker)

    def urdf(self, pose_deg: dict[str, float]) -> dict[str, float]:
        """URDF radians of an arm pose (arm degrees, as the dashboard shows them); a joint not given is at 0."""
        return {j: math.radians(self.settings.joint(j).to_urdf(pose_deg.get(j, 0.0))) for j in R.ARM_JOINTS}

    def show_arm(self, pose_deg: dict[str, float], colour=None, mocap_visible: bool = False) -> None:
        for j, rad in self.urdf(pose_deg).items():
            self.data.qpos[self.qadr[j]] = rad
        m = self.model
        m.geom_rgba[self.enc_geoms] = self.enc_rgba if colour is None else colour
        m.geom_rgba[self.mc_geoms] = self.mc_rgba if mocap_visible else (0, 0, 0, 0)

    def render(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        self.frame = self.renderer.render()
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.frame))
        self.canvas.itemconfig(self.image_id, image=self.photo)

    # ---- the window --------------------------------------------------------------------------------------------------

    def _build_ui(self) -> None:
        r = self.root
        tk.Label(r, text=OUTDATED, font=("Helvetica", 13, "bold"), fg="white", bg="#b35900", wraplength=1100,
                 justify="left", padx=8, pady=6).pack(fill="x")
        top = ttk.Frame(r, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="Record").pack(side="left")
        self.what = ttk.Combobox(top, values=WHAT, width=15, state="readonly")
        self.what.set(self.open_on)
        self.what.pack(side="left", padx=4)
        self.what.bind("<<ComboboxSelected>>", lambda _e: self._holds())
        ttk.Label(top, text="hold").pack(side="left")
        self.hold = ttk.Combobox(top, width=10, state="readonly")
        self.hold.pack(side="left", padx=4)
        self._holds()
        ttk.Label(top, text="session").pack(side="left", padx=(10, 0))
        self.session = ttk.Entry(top, width=34)
        self.session.insert(0, str(recorder.todays_session("e1")))
        self.session.pack(side="left", padx=4)
        self.mocap_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="OptiTrack", variable=self.mocap_on).pack(side="left", padx=4)
        self.dry = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="dry run (simulated arm)", variable=self.dry).pack(side="left", padx=4)
        self.check_btn = ttk.Button(top, text="Check", command=self.on_check)
        self.check_btn.pack(side="left", padx=6)

        mid = ttk.Frame(r, padding=(6, 0))
        mid.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(mid, width=WIDTH, height=HEIGHT, highlightthickness=0, bg="#e6e6ea")
        self.canvas.pack(side="left")
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<MouseWheel>", self._wheel)
        right = ttk.Frame(mid, padding=(8, 0))
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="The run, step by step (click to jump)").pack(anchor="w")
        lf = ttk.Frame(right)
        lf.pack(fill="both", expand=True)
        self.steps = tk.Listbox(lf, font=MONO, width=58, height=18, exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.steps.yview)
        self.steps.configure(yscrollcommand=sb.set)
        self.steps.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.steps.bind("<<ListboxSelect>>", self._jump)
        self._clock_label(right)
        self.info = tk.Label(right, font=MONO, justify="left", anchor="nw", width=64, height=14, bg="#f6f6f8")
        self.info.pack(fill="x")

        bar = ttk.Frame(r, padding=6)
        bar.pack(fill="x")
        self.play_btn = ttk.Button(bar, text="Play", width=7, command=self.toggle_play)
        self.play_btn.pack(side="left")
        self.speed = ttk.Combobox(bar, values=SPEEDS, width=5, state="readonly")
        self.speed.set("10x")
        self.speed.pack(side="left", padx=4)
        self._scale_lock = False
        self.scale = ttk.Scale(bar, from_=0.0, to=1.0, orient="horizontal", command=self._scrub)
        self.scale.pack(side="left", fill="x", expand=True, padx=6)
        self.time_lbl = ttk.Label(bar, text="0:00.00 / 0:00.00", width=20)
        self.time_lbl.pack(side="left")

        run = ttk.Frame(r, padding=6)
        run.pack(fill="x")
        self.run_btn = ttk.Button(run, text="Run on arm and record", command=self.on_run)
        self.run_btn.pack(side="left", ipady=6)
        self.stop_lbl = tk.Label(run, text="  STOP (Esc)  ", font=("Helvetica", 20, "bold"), fg="white", bg="#b0b0b0",
                                 relief="raised", bd=3)
        self.stop_lbl.pack(side="left", padx=12)
        self.stop_lbl.bind("<Button-1>", lambda _e: self.on_stop())
        self.status = ttk.Label(run, text="", font=("Helvetica", 13))
        self.status.pack(side="left", padx=8)

        lg = ttk.Frame(r, padding=(6, 0, 6, 6))
        lg.pack(fill="both")
        self.log = tk.Text(lg, height=9, font=MONO, wrap="none")
        lsb = ttk.Scrollbar(lg, command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        self.log.pack(side="left", fill="both", expand=True)
        lsb.pack(side="left", fill="y")

    def _clock_label(self, parent) -> None:
        """The run's time, big, above the angles: grey with the plan's length before a run, black while it runs."""
        self.clock_lbl = tk.Label(parent, font=CLOCK_TK, anchor="w", padx=6, bg="#f6f6f8")
        self.clock_lbl.pack(fill="x", pady=(6, 0))

    def show_clock(self) -> None:
        if self.running and self.run_clock:
            text, colour = self.run_clock, "black"
        else:
            total = getattr(self.plan, "total", 0.0) if self.plan is not None else 0.0
            text, colour = f"{_clock(0.0)} / {_clock(total)}", "#9a9a9a"
        if self.clock_lbl.cget("text") != text or self.clock_lbl.cget("fg") != colour:
            self.clock_lbl.configure(text=text, fg=colour)

    def _holds(self) -> None:
        what = self.what.get()
        holds = list(self.cfg["joint"][what]["holds"]) if what in e1.DRIVEN else []
        self.hold.configure(values=["every"] + holds)
        self.hold.set("every")

    def _press(self, e) -> None:
        self._xy = (e.x, e.y)

    def _drag(self, e) -> None:
        dx, dy = e.x - self._xy[0], e.y - self._xy[1]
        self._xy = (e.x, e.y)
        self.cam.azimuth -= dx * 0.4
        self.cam.elevation = min(max(self.cam.elevation - dy * 0.4, -89.0), 89.0)

    def _wheel(self, e) -> None:
        self.cam.distance = min(max(self.cam.distance * (0.92 if e.delta > 0 else 1.08), 0.3), 4.0)

    def say(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def _controls(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for w in (self.check_btn, self.run_btn, self.session):
            w.configure(state=state)
        for w in (self.what, self.hold):
            w.configure(state="readonly" if enabled else "disabled")

    # ---- the plan ----------------------------------------------------------------------------------------------------

    def selection(self) -> tuple[str, str | None, Path]:
        hold = self.hold.get()
        return self.what.get(), None if hold in ("", "every") else hold, Path(self.session.get()).expanduser()

    def trials(self, what: str, hold: str | None, session_dir: Path) -> list[T.Trial]:
        if what in ("sync", "rest"):
            return e1.session_trials(what, self.cfg, session_dir)
        return e1.trials_for(what, hold, self.sessions, self.cfg)

    def on_check(self) -> None:
        if self.busy:
            return
        what, hold, session_dir = self.selection()
        self.busy = True
        self._controls(False)
        self.playing = False
        self.set_status(f"checking {what} in sim ..." + (" (a whole box: about 30 s for all, a minute or two for every)"
                                                         if what == "all" or what in e1.EVERY else ""))

        def work() -> None:
            try:
                checker = self.checker_for(what)
                if self.near is None:
                    from simgap.sim.clearance import Clearance

                    self.near = Clearance(moving=safety.ARM_JOINTS, slack_deg=0.0)
                trials = self.trials(what, hold, session_dir)
                todo = [t for t in trials if not recorder.done(session_dir / t.name)]
                checked = safety.route(todo, {}, checker)
                self.q.put(("plan", Plan(what, checked, self.sessions, len(trials) - len(todo))))
            except Exception as e:  # noqa: BLE001 - any failure is shown in the window, never lost in a thread
                self.q.put(("error", f"check failed: {e!r}"))
            finally:
                self.q.put(("idle",))

        threading.Thread(target=work, daemon=True).start()

    def show_plan(self, plan: Plan, live: bool = False) -> None:
        self.plan = plan
        self.steps.delete(0, "end")
        bad = {p.split(":")[0] for p in plan.checked.problems}
        for i, step in enumerate(plan.checked.steps):
            if isinstance(step, safety.Run):
                traj = step.trial.trajectory
                text = f"{step.name}  ({traj.split}, {traj.duration_s:.0f} s)"
            else:
                text = f"   move {step.joint} to {step.to_deg:.1f}"
            self.steps.insert("end", ("!! " if step.name in bad else "") + text)
            if step.name in bad:
                self.steps.itemconfig(i, fg="red")
        self.clock = 0.0
        self.scale.configure(to=max(plan.total, 1e-3))
        head = "From where the arm stands:" if live else "From the preset:"
        self.say(head + "\n" + "\n".join(plan.lines[-2:] if not plan.checked.problems else plan.lines[-1:]))
        if plan.skipped:
            self.say(f"({plan.skipped} trials already recorded in this session are left out)")
        ok = not plan.checked.problems
        self.set_status(("check passed" if ok else "CHECK FAILED: nothing may move")
                        + f": {len(plan.checked.steps)} steps, {plan.total / 60:.1f} min of arm time")
        if not plan.checked.steps:
            self.set_status("nothing to record: every trial is already in this session")

    def _jump(self, _e) -> None:
        if self.plan is None or self.running or not self.steps.curselection():
            return
        self.clock = self.plan.starts.get(self.steps.curselection()[0], 0.0)

    def _scrub(self, value) -> None:
        if self._scale_lock or self.plan is None or self.running:
            return
        self.clock = float(value)
        self.playing = False
        self.play_btn.configure(text="Play")

    def toggle_play(self) -> None:
        if self.running or self.plan is None:
            return
        self.playing = not self.playing
        if self.playing and self.clock >= self.plan.total:
            self.clock = 0.0
        self.play_btn.configure(text="Pause" if self.playing else "Play")

    # ---- the run -----------------------------------------------------------------------------------------------------

    def on_run(self) -> None:
        if self.busy or self.plan is None:
            return
        if self.plan.checked.problems:
            messagebox.showerror("Cannot run", "The route failed its check: nothing may move.")
            return
        what, hold, session_dir = self.selection()
        dry = self.dry.get()
        if dry and not session_dir.name.endswith("_dry"):
            session_dir = session_dir.with_name(session_dir.name + "_dry")   # simulated trials never mix with real ones
            self.say(f"dry run: recording into {session_dir}")
        self.run_dir = session_dir
        if not dry and not messagebox.askokcancel(
                "Before the arm moves",
                "Is robotic-arm's dashboard closed?\n\nThe window will connect, read where the arm stands, check the "
                "route from there, and ask once more before anything moves."):
            return
        self.busy = self.running = True
        self.stop.clear()
        self.playing = False
        self._controls(False)
        self.stop_lbl.configure(bg="#d11a1a")
        self.live_enc = {}
        self.tracker = None
        if self.registration is not None and self.mocap_on.get() and not dry:
            self.tracker = V.Tracker(R.Registration.load(self.registration), R.ArmFK())
        trials = self.trials(what, hold, session_dir)
        self.worker = threading.Thread(target=self._run, args=(trials, session_dir, dry, self.mocap_on.get() and not dry,
                                                               what),
                                       daemon=True)
        self.worker.start()

    def checker_for(self, what: str) -> safety.Checker:
        """The route checker for the joints `what` moves, built once (it compiles models)."""
        moving = e1.moving_for(what)
        if moving not in self.checkers:
            self.checkers[moving] = safety.Checker(self.sessions, moving=moving)
        return self.checkers[moving]

    def _run(self, trials: list[T.Trial], session_dir: Path, dry: bool, with_mocap: bool, what: str) -> None:
        post = self.q.put
        say = lambda text: post(("say", text))   # noqa: E731
        try:
            todo = [t for t in trials if not recorder.done(session_dir / t.name)]
            if not todo:
                say("every trial is already recorded in this session")
                return
            preset = {j: 0.0 for j in safety.ARM_JOINTS}
            with robot.connect(dry_run=dry, start_deg=preset) as arm:
                sessions = e1.sessions_for(arm)
                read = arm.read_positions(list(safety.ARM_JOINTS), timeout=0.3)
                missing = [j for j in safety.ARM_JOINTS if j not in read]
                if missing:
                    say(f"no encoder reading from {missing}: nothing moved")
                    return
                self.live_enc = {j: read[j].deg for j in safety.ARM_JOINTS}   # whole: the window reads it
                say("The arm stands at " + ", ".join(f"{j} {self.live_enc[j]:.1f}" for j in safety.ARM_JOINTS))
                if with_mocap:
                    from simgap.mocap.logger import MocapLogger

                    self.logger = MocapLogger().__enter__()
                    if not self._encoders_agree_with_optitrack(say):
                        return
                elif not dry:
                    say("warning: OptiTrack is off, so the encoders were not checked against it")
                post(("status", "checking the route from where the arm stands ..."))
                checker = self.checker_for(what)
                checked = safety.route(todo, self.live_enc, checker)
                post(("plan_live", Plan("run", checked, sessions, len(trials) - len(todo))))
                if checked.problems:
                    say("CHECK FAILED from where the arm stands: nothing moved\n  " + "\n  ".join(checked.problems))
                    return
                answer, ready = {}, threading.Event()
                minutes = sum(e1.step_time(s, sessions) for s in checked.steps) / 60
                trials_n = sum(isinstance(s, safety.Run) for s in checked.steps)
                text = (f"{'DRY RUN: simulated arm. ' if dry else ''}The arm will move for about {minutes:.0f} min: "
                        f"{trials_n} trials into {session_dir.name}.\n\nTable clear, base screwed down, power switch "
                        "in reach?")
                post(("confirm", text, answer, ready))
                while not ready.wait(0.1):
                    if self.stop.is_set():
                        return
                if not answer.get("go"):
                    say("cancelled: nothing moved")
                    return
                recorder.new_session(session_dir, [], arm, dry)
                if self.logger is not None:
                    recorder.add_to_session(session_dir, "mocap", self.logger.info())
                post(("status", "RUNNING: STOP or Esc stops every motor"))

                def on_sample(j: str, deg: float) -> None:
                    self.live_enc[j] = deg

                self.guard_reason = None
                watching = threading.Event()
                if not self.guard_wanted:
                    say("LIVE GUARD OFF (unticked): OptiTrack does not stop the run")
                elif self.logger is not None and self.registration is not None:
                    guard = G.LiveGuard(self.registration, self.settings, self.urdf_map, e1.moving_for(what))
                    guard.clearance.measure(guard.urdf(self.live_enc))   # builds what it measures with, before moving
                    watching.set()
                    threading.Thread(target=self._watch, args=(guard, watching, post), daemon=True).start()
                    say(f"live guard on: stops the run if OptiTrack sees a part within {G.FLOOR_TRIP_M * 100:g} cm "
                        f"of the table or {G.GAP_TRIP_M * 1000:g} mm of another, or a joint {G.DRIFT_DEG:g} deg from "
                        "its encoder")
                elif not dry:
                    say("warning: no live guard (OptiTrack off or not registered)")
                try:
                    e1.execute(arm, sessions, checked, session_dir, self.cfg, self.logger, self.stop, on_sample,
                               lambda i: post(("step", i)), say, dry, on_saved=lambda name: post(("saved", name)))
                finally:
                    watching.clear()
                say(f"done: every trial recorded in {session_dir}")
        except recorder.Stopped:
            if self.guard_reason:
                say(f"STOPPED BY THE LIVE GUARD: {self.guard_reason}. 0xF7 sent to every motor. Look at the arm "
                    "before running again; the trials finished before the stop are kept.")
            else:
                say("STOPPED: 0xF7 sent to every motor. The trials finished before the stop are kept; run again to "
                    "carry on.")
        except recorder.BoardSilent as e:
            say(f"STOPPED: {e}. 0xF7 sent to every motor. The trials finished before the stop are kept.")
        except robot.BusyError as e:
            say(str(e))
        except Exception as e:  # noqa: BLE001 - connect() already sent 0xF7; the window must say why it ended
            say(f"run ended by an error (0xF7 sent to every motor if anything was moving): {e!r}")
        finally:
            if self.logger is not None:
                self.logger.__exit__(None, None, None)
                self.logger = None
            post(("ended",))

    def _watch(self, guard: G.LiveGuard, watching: threading.Event, post) -> None:
        """The live guard's loop, while the run moves the arm: on a reason, or if the guard itself fails, stop."""
        while watching.is_set() and not self.stop.is_set():
            logger = self.logger
            if logger is None:
                return
            now = time.time_ns()
            bodies = {b: R.pose(p, q) for b, (t_ns, p, q) in logger.latest().items() if now - t_ns < V.STALE_S * 1e9}
            try:
                reason = guard.check(bodies, dict(self.live_enc))
            except Exception as e:  # noqa: BLE001 - a guard that cannot check stops the run rather than go blind
                reason = f"the live guard failed: {e!r}"
            if reason:
                self.guard_reason = reason
                self.stop.set()
                post(("status", "STOPPED BY THE LIVE GUARD"))
                return
            time.sleep(G.PERIOD_S)

    def _encoders_agree_with_optitrack(self, say) -> bool:
        """Before anything moves: the encoder angles against OptiTrack's (V.disagreements). False, with the reason
        said, if they disagree, or if OptiTrack shows no base within 3 s."""
        if self.registration is None:
            say("No current OptiTrack registration in runs/mocap (the old ones end in _old): nothing moved. Re-make the "
                "bodies in Motive and register (uv run python -m simgap.mocap.view register --natnet), or untick "
                "OptiTrack to run without it.")
            return False
        logger = self.logger
        if logger is None:
            say("OptiTrack is not streaming: nothing moved. Untick OptiTrack to run without it.")
            return False
        deadline = time.monotonic() + 3.0
        bodies: dict = {}
        while time.monotonic() < deadline:
            now = time.time_ns()
            bodies = {b: R.pose(p, q) for b, (t_ns, p, q) in logger.latest().items()
                      if now - t_ns < V.STALE_S * 1e9}
            if "base" in bodies and len(bodies) == len(R.BODIES):
                break
            time.sleep(0.1)
        if "base" not in bodies:
            say("OptiTrack shows no base body: nothing moved. Untick OptiTrack to run without it.")
            return False
        tracker = V.Tracker(R.Registration.load(self.registration), R.ArmFK())
        v = tracker.step(bodies, self.urdf(self.live_enc))
        if v is None:   # the base was seen above, so the tracker has its anchor: not expected
            say("OptiTrack's arm could not be placed: nothing moved. Untick OptiTrack to run without it.")
            return False
        problems, unchecked = V.disagreements(v, self.live_enc, self.urdf_map, skip=V.SLIPPING)
        blind = [j for j in e1.DRIVEN if j in unchecked]
        if blind:
            missing = [b for b in R.BODIES if b not in bodies]
            say(f"OptiTrack cannot check {', '.join(blind)}: {', '.join(missing) or 'a body'} not tracked. Nothing "
                "moved. Get every body tracked in Motive, or untick OptiTrack to run without it.")
            return False
        if problems:
            say("The encoders and OptiTrack disagree, so the motors' positions cannot be trusted: nothing moved.\n"
                "  " + "\n  ".join(problems) + "\nHome the arm in robotic-arm's dashboard (a power cut restarts the "
                "boards' counts), close the dashboard, and run again.")
            return False
        say("encoders agree with OptiTrack within "
            f"{V.AGREE_DEG:g} deg" + (f" (not checked: {', '.join(unchecked)})" if unchecked else ""))
        return True

    def on_stop(self) -> None:
        if self.running:
            self.stop.set()
            self.set_status("STOPPING ...")

    def on_close(self) -> None:
        if self.running:
            if not messagebox.askokcancel("Quit", "A run is going: stop every motor and quit?"):
                return
            self.stop.set()
            if self.worker is not None:
                self.worker.join(timeout=5.0)
        self.root.destroy()

    # ---- every frame -------------------------------------------------------------------------------------------------

    def drain(self) -> None:
        while True:
            try:
                msg = self.q.get_nowait()
            except queue.Empty:
                return
            kind = msg[0]
            if kind == "plan":
                self.show_plan(msg[1])
            elif kind == "plan_live":
                self.show_plan(msg[1], live=True)
            elif kind == "say":
                self.say(msg[1])
            elif kind == "error":
                self.say(msg[1])
                self.set_status(msg[1])
            elif kind == "status":
                self.set_status(msg[1])
            elif kind == "idle":
                self.busy = False
                self._controls(True)
            elif kind == "step":
                self.run_step = msg[1]
                self.run_step_at = time.monotonic()
                if msg[1] == 0:
                    self.run_started = self.run_step_at
                self.end_video()
                step = self.plan.checked.steps[msg[1]] if self.plan is not None else None
                if isinstance(step, safety.Run) and self.run_dir is not None:
                    self.video_trial = step.trial.name
                    self.video = TrialVideo(self.run_dir / "videos" / f"{step.trial.name}.partial.mp4")
                self.steps.selection_clear(0, "end")
                self.steps.selection_set(msg[1])
                self.steps.see(msg[1])
            elif kind == "confirm":
                text, answer, ready = msg[1:]
                answer["go"] = messagebox.askokcancel("Start the run?", text, icon="warning")
                ready.set()
            elif kind == "saved":
                if self.video is not None and self.video_trial == msg[1]:
                    self.end_video(saved=True)
            elif kind == "ended":
                self.end_video()
                self.busy = self.running = False
                self.run_clock = ""
                self.run_step = None
                self.stop_lbl.configure(bg="#b0b0b0")
                self._controls(True)
                self.set_status("run ended")
                self.after_run_check()

    def after_run_check(self) -> None:
        """Once a run ends: check again what the window shows, from where the arm now stands."""
        self.on_check()

    def end_video(self, saved: bool = False) -> None:
        """Close the trial's video: named <trial>.mp4 if its data was saved, left .partial.mp4 if not."""
        if self.video is None:
            return
        video, name = self.video, self.video_trial
        self.video = self.video_trial = None
        final = video.path.with_name(f"{name}.mp4") if saved else None
        path = video.close(final)
        self.say(f"  video {path.name}: {video.frames / FPS:.0f} s" + (f", {video.dropped} frames dropped"
                                                                       if video.dropped else ""))

    def tick(self) -> None:
        try:
            self.drain()
            now = time.monotonic()
            dt, self.last = now - self.last, now
            if self.running and self.live_enc:
                self.show_live()
            elif self.plan is not None and self.plan.frames:
                self.show_preview(dt)
            self.render()
            self.show_clock()
            if self.video is not None and self.frame is not None:
                self.video.offer(compose(self.frame, self.run_clock, self.live_text))
        finally:
            self.root.after(int(1000 / FPS), self.tick)

    def show_preview(self, dt: float) -> None:
        plan = self.plan
        if plan is None:
            return
        if self.playing:
            self.clock = min(plan.total, self.clock + dt * float(self.speed.get().rstrip("x")))
            if self.clock >= plan.total:
                self.playing = False
                self.play_btn.configure(text="Play")
        self._scale_lock = True
        self.scale.set(self.clock)
        self._scale_lock = False
        t, i, into, pose = plan.at(self.clock)
        reading = self.near.measure(self.urdf(pose)) if self.near else None
        problem = reading.problem() if reading else None
        self.show_arm(pose, BAD_RGBA if problem else PLAN_RGBA)
        step = plan.checked.steps[i]
        if self.playing:
            self.steps.selection_clear(0, "end")
            self.steps.selection_set(i)
            self.steps.see(i)
        self.time_lbl.configure(text=f"{_clock(t)} / {_clock(plan.total)}")
        if isinstance(step, safety.Run):
            traj = step.trial.trajectory
            head = f"{step.name}\n{traj.split}, {into:5.1f} of {traj.duration_s:.1f} s"
        else:
            head = f"{step.name}\nmoving into position"
        lines = [head, "", "PREVIEW (sim): the arm as the ramps would move it", ""]
        lines += [f"{j:15s} {pose[j]:8.1f} deg" for j in e1.DRIVEN]
        if reading:
            low = reading.floor_link.removesuffix("_link")
            a, b = (x.removesuffix("_link") for x in reading.gap_links)
            lines += ["", f"lowest part   {low:10s} {reading.floor_m * 100:5.1f} cm above the table",
                      f"closest pair  {a} / {b}  {reading.gap_m * 1000:.0f} mm"]
        if problem:
            lines += ["", f"TOO CLOSE: {problem}"]
        self.info.configure(text="\n".join(lines), fg="red" if problem else "black")

    def show_live(self) -> None:
        enc = dict(self.live_enc)
        q_enc = self.urdf(enc)
        v = None
        if self.tracker is not None and self.logger is not None:
            now = time.time_ns()
            bodies = {b: R.pose(pos, rot) for b, (t_ns, pos, rot) in self.logger.latest().items()
                      if now - t_ns < V.STALE_S * 1e9}
            if "base" in bodies:
                v = self.tracker.step(bodies, q_enc)
        hidden = False
        if v is not None:
            V.put(self.model, self.data, v)
            hidden = self.hide_encoders()
            self.model.geom_rgba[self.enc_geoms] = (0, 0, 0, 0) if hidden else self.enc_rgba
            self.model.geom_rgba[self.mc_geoms] = self.mc_rgba
            left, right = V.text(v, self.urdf_map, "")
            body = "\n".join(f"{a:22s}{b}" for a, b in zip(left.split("\n"), right.split("\n"), strict=False))
        else:
            self.show_arm(enc, None)
            body = "\n".join(f"{j:15s} encoder {d:8.2f} deg" for j, d in enc.items())
            if self.tracker is not None:
                body += "\n\nOptiTrack: no base body seen yet"
        step, progress = "", ""
        wall = time.strftime("%H:%M:%S")
        if self.plan is not None and self.run_step is not None and self.run_step < len(self.plan.checked.steps):
            step = self.plan.checked.steps[self.run_step].name
            into, length, at = self.run_progress()
            self.follow(at)
            self.run_clock = f"{_clock(time.monotonic() - self.run_started)} / {_clock(self.plan.total)}"
            progress = (f"step {self.run_step + 1} of {len(self.plan.checked.steps)}: {into:6.2f} / {length:.2f} s   "
                        f"(plan {_clock(at)})   {wall}")
        key = "orange = OptiTrack (encoder arm hidden)" if hidden else "blue = encoders, orange = OptiTrack"
        self.info.configure(text=f"LIVE: {key}\n{step}\n{progress}\n{body}", fg="black")
        self.live_text = f"{step}\n{progress or wall}\n{key}\n\n{body}"

    def hide_encoders(self) -> bool:
        """Whether the live view leaves out the encoders' blue arm while OptiTrack's is drawn: never here, while the
        recording window's 'encoder arm' box can. Without OptiTrack's arm, blue is always drawn."""
        return False

    def run_progress(self) -> tuple[float, float, float]:
        """The running step: (seconds into it, its planned length, where that puts the run on the plan's
        timeline). A step that runs past its planned length holds the timeline at its end."""
        plan, i = self.plan, self.run_step
        if plan is None or i is None:
            raise RuntimeError("run_progress needs a run under way")
        start = plan.starts.get(i, 0.0)
        end = plan.starts.get(i + 1, plan.total)
        into = time.monotonic() - self.run_step_at
        return into, end - start, start + min(into, end - start)

    def follow(self, at: float) -> None:
        """The timeline and its clock, following the run."""
        self.clock = at
        self._scale_lock = True
        self.scale.set(at)
        self._scale_lock = False
        total = self.plan.total if self.plan is not None else 0.0
        self.time_lbl.configure(text=f"{_clock(at)} / {_clock(total)}")


def _clock(seconds: float) -> str:
    """m:ss.ss"""
    seconds = round(max(seconds, 0.0), 2)
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--record", choices=WHAT, default="base_yaw", help="what the window opens on (default base_yaw)")
    args = parser.parse_args()
    root = tk.Tk()
    App(root, args.record)
    root.mainloop()


if __name__ == "__main__":
    main()

