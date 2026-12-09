"""The recording window (PLAN.md P4, D12): preview a trained policy's run in sim, then run it on the arm, watching the
arm as the encoders, OptiTrack and the sim preview see it, with a STOP; and the session's rest and sync moves. It was
the policy loop's window (`policy_app`) until Dec 8, when E1's window (`simgap.record.app`) became outdated.

    uv run python -m simgap.record.window [--checkpoint runs/posedash_dr_s0/model_2999.pt]
        [--targets configs/pose_targets.toml]

- **Pick** the policy (a checkpoint, by default the chosen DR policy v4b; empty: an untrained one, for dry runs), the
  targets (P3's configs/pose_targets.toml and one of its runs: test-01 ... test-10, train-1 ... train-6; empty: three
  of the task's own bank targets, for dry runs) and the session folder, then **Check** (optional since Dec 8: Run
  previews and checks each run again from where the arm stands, and picking `policy` no longer starts it): the policy runs in sim from
  the dashboard's preset through the targets (`simgap.record.policy.plan`), asked as often as it was trained to be
  (every 0.1 s for v4b), and every pose of it is checked (the dashboard's limits, the torque, 5 cm off the table,
  1 cm between parts, the driven joints 10 deg either side). With "back to the start", so are the one-joint moves
  that bring the arm back to the preset afterwards. The first check also starts the clearance workers and builds the
  policy: a minute or two.
- **Preview**: the green arm is the sim's, moving as the policy moves it, and the orange ball with its bars is the
  target. Drag the timeline, click a target in the list, or Play (space) at the speed chosen.
- **Run on arm and record**: close robotic-arm's dashboard first (one program on the CAN adapter). The window
  connects, reads where the arm stands, checks the encoders against OptiTrack, previews and checks the run again from
  there, and asks before anything moves. Then the view shows **orange, the arm as OptiTrack sees it; green, the sim
  preview** at the moment of its path the real arm is closest to (it may lag); and, with "encoder arm" ticked, **blue,
  the arm at its encoder angles**. Blue is hidden by default (the user's call, Dec 8: the encoders follow the sim within
  1-2 deg, and no result uses them), but the policy still runs on the encoders. The text gives every joint's angle
  from each, and how far the arm is from the preview's path. That stops nothing (the user's call, Dec 8: where the sim
  arm is must not stop a recording run); past 10 deg on a joint, the arm is outside the poses the check covered, and
  the green arm and the text turn red.
- **STOP** (or Esc) stops every motor (0xF7 to every board). The live guard stops the run too when OptiTrack sees the
  arm within 3 cm of the table or 5 mm of itself, or a joint 20 deg from its encoder, and the run stops when a board
  goes silent for 0.25 s. **live guard** is unticked by default, so the OptiTrack watch is off unless ticked (the user's call,
  Dec 8, after Motive's misreads stopped two runs); the question before the arm moves says so, and each policy
  trial's meta.json keeps `live_guard`. The silent-board stop and STOP stay.
- **Run time**: while the policy runs, its time (m:ss.ss of the planned total, the loop's own clock) is written big
  above the angles, and at the top of the video's panel.
- **Video**: the view during the run is saved to `<session>/videos/<trial>.mp4`, nothing written over the arm, with
  a panel to its right: the run's time big, then the text beside the view.
- **Groups**: the run list starts with "all train" and "all test" (`P.GROUPS`): every run of that split, one after
  another, by the policy and method named, each its own trial, chained (the user's call, Dec 8): the first starts at
  the preset, each next where the one before ended, and only the last goes back to the preset. Check checks the
  chain as it will run, each run with a way back to the preset from its end (a group can end after any run), and the
  timeline plays all of it, then the way back; click a row to go to it. Run asks once, after the first run's check
  from where the arm stands, which must be the preset (within `P.PRESET_DEG`), and its encoder check against
  OptiTrack. Before each next run the arm holds at the last target while the run is checked again from there, but the
  encoders are not checked against OptiTrack again (the user's call, Dec 8; the live guard still watches); a refusal
  ends the group and brings the arm back to the preset, checked from where it stands (`P.go_back`), unless the
  encoders cannot be trusted. STOP stops the run and the group, the arm where it is; "stop after this run" ends the
  group between runs and brings the arm back. A group skips the runs the session already holds (`P.recorded`:
  finished, every joint moving, the same checkpoint), so Run goes on where a stopped group left off, and a finished
  group starts its next round (each run's r2, ...). `P.LEFT_OUT` lists the runs no group takes (test-07, Dec 8).
- **Dry run** drives simulated boards instead of the arm, into the session folder's name plus `_dry`.
- **Rest and sync** (the "record" box): the session's noise floor and sync moves (docs/data.md), recorded into the
  same session folder as its policy runs: rest, then a sync move, before them, and a sync move again after. They run
  exactly as in the E1 window (`simgap.record.app`): checked as a route, the encoders checked against OptiTrack, the
  live guard on, numbered after those the session has (sync_r1, sync_r2, ...).
"""

from __future__ import annotations

import math
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

import mujoco
import numpy as np

from simgap.mocap import register as R
from simgap.mocap import view as V
from simgap.record import app as A
from simgap.record import e1, recorder, safety
from simgap.record import guard as G
from simgap.record import policy as P
from simgap.robot import arm as robot

REPO = A.REPO
MONO = A.MONO


# The DR policy the user chose on Dec 8, after its video (PLAN.md P2): v4b, deciding 10 times a second.
CHOSEN = Path("runs") / "posedash_v4b_dr_s0" / "model_799.pt"
SESSION = ("rest", "sync")     # the session's own trials, recorded as the E1 window records them (A.App)
WHAT = ("policy", *SESSION)


def newest_checkpoint() -> Path | None:
    """The chosen DR policy (CHOSEN) if this checkout has it, else the newest pose-reach DR checkpoint in runs/."""
    if (REPO / CHOSEN).exists():
        return REPO / CHOSEN
    found = sorted((REPO / "runs").glob("posedash*dr*/model_*.pt"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


class PolicyPlan:
    """A checked preview, as the window's timeline reads it (App.plan)."""

    def __init__(self, prev: P.Preview, check: P.PreviewCheck):
        self.prev, self.check = prev, check
        self.frames = [True]          # App.tick: there is something to preview
        self.total = prev.total_s
        bounds = P.schedule(prev.targets)
        self.starts = {i: float(bounds[i]) for i in range(len(prev.targets))}
        self.lines = P.check_lines(prev, check)


class GroupPlan:
    """A group's runs the session does not hold yet (`P.round_left`), checked as the group runs them: the first from
    the preset, each next from where the one before ends, each with a way back checked from its end (a group can end
    after any run). The timeline plays them all, then the last run's way back to the preset (`P.chained`)."""

    def __init__(self, group: str, method: str, checkpoint: str, path: str, session_dir: Path, round_n: int,
                 items: list[tuple[str, PolicyPlan]], of: int, left_out: list[str], sessions, settings):
        self.group, self.method, self.checkpoint, self.path = group, method, checkpoint, path
        self.session_dir, self.round, self.items, self.of, self.left_out = session_dir, round_n, items, of, left_out
        self.frames = [True] if items else []   # App.tick: there is something to preview
        self.prev: P.Preview | None = None      # the whole group's timeline
        self.run_starts: list[float] = []
        self.back_at = self.total = 0.0
        self.starts: dict[int, float] = {}
        if items:
            last = items[-1][1].check
            self.prev, self.run_starts, self.back_at = P.chained([p.prev for _, p in items], last.back, sessions,
                                                                 settings)
            self.total = self.prev.total_s
            bounds = P.schedule(self.prev.targets)
            self.starts = {i: float(bounds[i]) for i in range(len(self.prev.targets))}

    @property
    def ok(self) -> bool:
        return bool(self.items) and all(p.check.ok for _, p in self.items)

    def row_at(self, clock: float) -> int:
        """The list's row at `clock`: a run, or the way back after them (the last row)."""
        return int(np.searchsorted([*self.run_starts, self.back_at], clock, side="right")) - 1

    def key(self) -> tuple:
        return self.group, self.method, self.checkpoint, self.path, self.session_dir


@dataclass(frozen=True)
class Job:
    """One policy run for the worker thread: the run the window names, or one run of a group."""

    checkpoint: str
    method: str
    targets: str                            # the targets file ("": bank targets, for dry runs)
    run: str
    moving: tuple[str, ...] | None = None   # None: every joint moves


class RecordingApp(A.App):
    # The policy's checked preview, a group's, or a rest or sync plan. App's methods read only the last: those that
    # would meet a PolicyPlan or a GroupPlan are overridden here, and pass an A.Plan on to App's.
    plan: PolicyPlan | GroupPlan | A.Plan | None   # ty: ignore[incompatible-attribute-override]

    def __init__(self, root: tk.Tk, checkpoint: Path | None = None, targets: Path | None = None,
                 session: Path | None = None, method: str = "dr", run: str | None = None):
        """session, method, run: what the boxes open on (default: today's _e2 folder, dr, the targets' first run)."""
        self.open_checkpoint = checkpoint if checkpoint is not None else newest_checkpoint()
        default = REPO / "configs" / "pose_targets.toml"
        self.open_targets = targets if targets is not None else (default if default.exists() else None)
        self.open_session = session if session is not None else recorder.todays_session("e2")
        self.open_method, self.open_run = method, run
        self.policies: dict[str, P.Policy] = {}
        self.from_preset: dict[tuple, PolicyPlan] = {}   # checked previews from the preset (`checked`)
        self.pause = threading.Event()                    # "stop after this run": a group ends between runs
        self.group_line = ""                              # while a group runs: which run of it
        self.preview_row: int | None = None       # during a run: the preview row the arm is closest to
        self.stray = np.zeros(len(P.JOINTS))
        self.run_seg = 0
        self.run_elapsed = 0.0
        self.trial: str | None = None
        self.checker: safety.Checker | None = None
        super().__init__(root, "base_yaw")
        root.title("simgap: recording window (policy runs, rest, sync)")

    # ---- the scene ---------------------------------------------------------------------------------------------------

    def _build_scene(self) -> None:
        self.model = V.build_scene(markers=True, preview=True)
        m = self.model
        m.vis.global_.offwidth, m.vis.global_.offheight = A.WIDTH, A.HEIGHT
        self.data = mujoco.MjData(m)

        def geoms(prefix: str) -> list[int]:
            return [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(prefix)]

        self.enc_geoms, self.mc_geoms, self.sim_geoms = geoms("enc/"), geoms("mc/"), geoms("sim/")
        self.target_geoms = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == "target"]
        self.enc_rgba, self.mc_rgba = m.geom_rgba[self.enc_geoms].copy(), m.geom_rgba[self.mc_geoms].copy()
        self.sim_rgba = m.geom_rgba[self.sim_geoms].copy()
        m.site_rgba[:] = 0.0   # the arms' tip sites: dots in the view, not parts
        self.qadr = {j: m.joint(f"enc/{j}").qposadr[0] for j in R.ARM_JOINTS}
        self.sim_qadr = [m.joint(f"sim/{j}").qposadr[0] for j in P.JOINTS]
        self.target_mocap = int(m.body("target").mocapid[0])
        self.renderer = mujoco.Renderer(m, A.HEIGHT, A.WIDTH)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.05, 0.0, 0.25)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.25, 140.0, -18.0
        self.near = None

    def show_sim(self, row: int | None, bad: bool = False) -> None:
        """The green arm at the preview's `row` and its target; hidden with None."""
        m = self.model
        prev = getattr(self.plan, "prev", None)   # a rest or sync plan (A.Plan) has no policy preview
        if row is None or prev is None:
            m.geom_rgba[self.sim_geoms] = (0, 0, 0, 0)
            m.geom_rgba[self.target_geoms] = (0, 0, 0, 0)
            return
        m.geom_rgba[self.sim_geoms] = A.BAD_RGBA if bad else self.sim_rgba
        m.geom_rgba[self.target_geoms] = (0.95, 0.45, 0.1, 0.6)
        self.data.qpos[self.sim_qadr] = prev.q[row]
        target = prev.targets[prev.segment[row]]
        self.data.mocap_pos[self.target_mocap] = target.pos
        self.data.mocap_quat[self.target_mocap] = target.quat

    # ---- the window --------------------------------------------------------------------------------------------------

    def _build_ui(self) -> None:
        r = self.root
        top = ttk.Frame(r, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="record").pack(side="left")
        self.what = ttk.Combobox(top, values=WHAT, width=7, state="readonly")
        self.what.set("policy")
        self.what.pack(side="left", padx=(4, 10))
        self.what.bind("<<ComboboxSelected>>", lambda _e: self._on_what())
        ttk.Label(top, text="policy").pack(side="left")
        self.ckpt = ttk.Entry(top, width=36)
        self.ckpt.insert(0, str(self.open_checkpoint or ""))
        self.ckpt.pack(side="left", padx=4)
        ttk.Label(top, text="targets").pack(side="left")
        self.targets_entry = ttk.Entry(top, width=24)
        self.targets_entry.insert(0, str(self.open_targets or ""))
        self.targets_entry.pack(side="left", padx=4)
        ttk.Label(top, text="run").pack(side="left")
        self.run_box = ttk.Combobox(top, width=9, state="readonly")
        self.run_box.pack(side="left", padx=2)
        self.targets_entry.bind("<FocusOut>", lambda _e: self._runs())
        self._runs()
        if self.open_run and self.open_run in self.run_box.cget("values"):
            self.run_box.set(self.open_run)
        ttk.Label(top, text="method").pack(side="left", padx=(6, 0))
        self.method = ttk.Entry(top, width=8)
        self.method.insert(0, self.open_method)
        self.method.pack(side="left", padx=4)
        top2 = ttk.Frame(r, padding=(6, 0, 6, 6))
        top2.pack(fill="x")
        ttk.Label(top2, text="session").pack(side="left")
        self.session = ttk.Entry(top2, width=40)
        self.session.insert(0, str(self.open_session))
        self.session.pack(side="left", padx=4)
        self.mocap_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(top2, text="OptiTrack", variable=self.mocap_on).pack(side="left", padx=4)
        self.dry = tk.BooleanVar(value=self.open_checkpoint is None)
        ttk.Checkbutton(top2, text="dry run (simulated arm)", variable=self.dry).pack(side="left", padx=4)
        self.show_enc = tk.BooleanVar(value=False)   # the blue encoder arm: hidden by default (the user's call, Dec 8)
        ttk.Checkbutton(top2, text="encoder arm", variable=self.show_enc).pack(side="left", padx=4)
        # The live guard (simgap.record.guard), off unless ticked: the user's call, Dec 8, after Motive's misreads of
        # the forearm and the gripper stopped two runs of all train with the arm fine.
        self.guard_on = tk.BooleanVar(value=False)
        self.guard_box = ttk.Checkbutton(top2, text="live guard", variable=self.guard_on)
        self.guard_box.pack(side="left", padx=4)
        self.back = tk.BooleanVar(value=True)
        ttk.Checkbutton(top2, text="back to the start", variable=self.back).pack(side="left", padx=4)
        ttk.Label(top2, text="move only").pack(side="left", padx=(6, 0))
        self.move_only = ttk.Entry(top2, width=14)   # e.g. base_yaw: the first run on the arm moves one joint
        self.move_only.pack(side="left", padx=4)
        self.check_btn = ttk.Button(top2, text="Check", command=self.on_check)
        self.check_btn.pack(side="left", padx=6)

        mid = ttk.Frame(r, padding=(6, 0))
        mid.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(mid, width=A.WIDTH, height=A.HEIGHT, highlightthickness=0, bg="#e6e6ea")
        self.canvas.pack(side="left")
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<MouseWheel>", self._wheel)
        right = ttk.Frame(mid, padding=(8, 0))
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="The targets, in order (click to jump)").pack(anchor="w")
        lf = ttk.Frame(right)
        lf.pack(fill="both", expand=True)
        self.steps = tk.Listbox(lf, font=MONO, width=58, height=10, exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.steps.yview)
        self.steps.configure(yscrollcommand=sb.set)
        self.steps.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.steps.bind("<<ListboxSelect>>", self._jump)
        self._clock_label(right)
        self.info = tk.Label(right, font=MONO, justify="left", anchor="nw", width=64, height=20, bg="#f6f6f8")
        self.info.pack(fill="x")

        bar = ttk.Frame(r, padding=6)
        bar.pack(fill="x")
        self.play_btn = ttk.Button(bar, text="Play", width=7, command=self.toggle_play)
        self.play_btn.pack(side="left")
        self.speed = ttk.Combobox(bar, values=A.SPEEDS, width=5, state="readonly")
        self.speed.set("5x")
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
        self.pause_var = tk.BooleanVar(value=False)   # read by the worker through self.pause (Tk's rule: main thread)
        ttk.Checkbutton(run, text="stop after this run", variable=self.pause_var,
                        command=lambda: self.pause.set() if self.pause_var.get() else self.pause.clear()
                        ).pack(side="left", padx=4)
        self.status = ttk.Label(run, text="", font=("Helvetica", 13))
        self.status.pack(side="left", padx=8)

        lg = ttk.Frame(r, padding=(6, 0, 6, 6))
        lg.pack(fill="both")
        self.log = tk.Text(lg, height=9, font=MONO, wrap="none")
        lsb = ttk.Scrollbar(lg, command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        self.log.pack(side="left", fill="both", expand=True)
        lsb.pack(side="left", fill="y")

    def _runs(self) -> None:
        """The runs of the targets file named, in the run list after the groups ("all train", "all test"); the one
        picked is kept if still there, else the first run."""
        text = self.targets_entry.get().strip()
        try:
            names = P.runs(Path(text).expanduser()) if text else []
        except (OSError, ValueError):
            names = []
        self.run_box.configure(values=[*P.GROUPS, *names] if names else [])
        if self.run_box.get() not in names and self.run_box.get() not in (P.GROUPS if names else ()):
            self.run_box.set(names[0] if names else "")

    def _controls(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for w in (self.check_btn, self.run_btn, self.session, self.ckpt, self.targets_entry, self.method,
                  self.move_only, self.guard_box):
            w.configure(state=state)
        for w in (self.run_box, self.what):
            w.configure(state="readonly" if enabled else "disabled")

    def hide_encoders(self) -> bool:
        return not self.show_enc.get()

    # ---- the plan ----------------------------------------------------------------------------------------------------

    def selection(self) -> tuple[str, str | None, Path]:
        """A.App's: what to record, no hold, the session folder (the rest and the sync run through A.App)."""
        return self.what.get(), None, Path(self.session.get()).expanduser()

    def picked(self) -> tuple[str, str, str, tuple[str, ...] | None]:
        """What the window names: the checkpoint, the targets file, its run, the joints that move (None: all). Read
        on the main thread (Tk's rule), then handed to the worker threads."""
        move = tuple(j.strip() for j in self.move_only.get().split(",") if j.strip())
        unknown = [j for j in move if j not in P.JOINTS]
        if unknown:
            raise ValueError(f"move only: no joint {', '.join(unknown)} (one of {', '.join(P.JOINTS)})")
        return self.ckpt.get().strip(), self.targets_entry.get().strip(), self.run_box.get(), move or None

    def policy(self, checkpoint: str) -> P.Policy:
        """The checkpoint's policy, built once (it builds the task's env)."""
        if checkpoint not in self.policies:
            self.policies[checkpoint] = P.Policy(Path(checkpoint).expanduser() if checkpoint else None)
        return self.policies[checkpoint]

    @staticmethod
    def targets(path: str, run: str) -> list[P.Target]:
        if path:
            return P.load_targets(Path(path).expanduser(), run=run or None)
        return P.bank_targets(3)

    def checker_for(self, what: str = "") -> safety.Checker:
        if what in SESSION:
            return A.App.checker_for(self, what)    # E1's: the driven joints moving
        if self.checker is None:
            self.checker = safety.Checker(self.sessions, moving=P.JOINTS)
        return self.checker

    def session_dir(self, dry: bool) -> Path:
        """The session folder named, plus _dry for a dry run, so simulated trials never mix with the arm's."""
        session_dir = Path(self.session.get()).expanduser()
        if dry and not session_dir.name.endswith("_dry"):
            session_dir = session_dir.with_name(session_dir.name + "_dry")
        return session_dir

    def checked(self, policy: P.Policy, checkpoint: str, path: str, run: str, back: bool,
                moving: tuple[str, ...] | None, start: dict[str, float] | None = None) -> PolicyPlan:
        """The run's preview from `start` (arm degrees; None: the preset), checked, its way back to the preset. Kept for
        the window's life: the same policy on the same targets from the same pose previews and checks the same (the
        sim is deterministic), so a group's chain and the check after a run cost nothing the second time. The check
        from where the arm really stands is never kept: it runs before every run."""
        start = start if start is not None else {j: 0.0 for j in P.JOINTS}
        key = (checkpoint, path, run, back, moving, tuple(round(start[j], 6) for j in P.JOINTS))
        if key not in self.from_preset:
            preset = {j: 0.0 for j in P.JOINTS}   # where a run goes back to, and a group's load cap counts from
            prev, check = P.plan(policy, self.targets(path, run), start, self.settings, self.checker_for(), back,
                                 moving=moving, back_to=preset, load_from=preset)
            self.from_preset[key] = PolicyPlan(prev, check)
        return self.from_preset[key]

    def _on_what(self) -> None:
        """Rest and sync are checked as soon as they are picked (seconds). A policy run is not: its Check is optional
        (the user's call, Dec 8), a preview of the whole run, since Run previews and checks every run again from where
        the arm stands before it moves."""
        if self.what.get() in SESSION:
            self.on_check()
        else:
            self.set_status("policy: Run checks each run from where the arm stands before it moves; Check (optional) "
                            "previews the whole run first")

    def after_run_check(self) -> None:
        """After a run, only rest and sync are checked again on their own (a policy run's Check is optional)."""
        if self.what.get() in SESSION:
            self.on_check()

    def on_check(self) -> None:
        if self.busy:
            return
        if self.what.get() in SESSION:
            A.App.on_check(self)
            return
        self.busy = True
        self._controls(False)
        self.playing = False
        self.set_status("building the policy and previewing from the preset (a minute or two the first time) ...")
        self._runs()
        back = self.back.get()
        try:
            checkpoint, path, run, moving = self.picked()
            group = run if run in P.GROUPS else None
            if group is not None:
                if not path:
                    raise ValueError(f"{group}: a group runs P3's targets: name the targets file")
                if moving:
                    raise ValueError(f"{group}: a group moves every joint: empty 'move only' (a one-joint run goes "
                                     "on its own)")
                if not back:
                    raise ValueError(f"{group}: a group needs 'back to the start': each run starts from the preset, "
                                     "where the run before it left the arm")
        except ValueError as e:
            self.q.put(("error", str(e)))
            self.q.put(("idle",))
            return
        method = self.method.get().strip() or "dr"
        session_dir = self.session_dir(self.dry.get())

        def work() -> None:
            try:
                policy = self.policy(checkpoint)
                if group is None:
                    self.q.put(("plan", self.checked(policy, checkpoint, path, run, back, moving)))
                    return
                runs, left_out = P.group_runs(Path(path).expanduser(), P.GROUPS[group], method)
                sha = policy.describe().get("sha256")
                n, left = P.round_left({r: P.recorded(session_dir, method, r, sha) for r in runs})
                items, start = [], None
                for i, r in enumerate(left):
                    self.q.put(("status", f"{group}: checking {r} ({i + 1} of {len(left)}) from "
                                          + ("the preset" if start is None else "where the run before ends") + " ..."))
                    item = self.checked(policy, checkpoint, path, r, back, None, start)
                    items.append((r, item))
                    if not item.check.ok:
                        break   # the runs after it would start from a pose the group never reaches
                    start = P.to_arm(self.settings, item.prev.q[-1])
                self.q.put(("plan", GroupPlan(group, method, checkpoint, path, session_dir, n, items, len(runs),
                                              left_out, self.sessions, self.settings)))
            except Exception as e:  # noqa: BLE001 - any failure is shown in the window, never lost in a thread
                self.q.put(("error", f"check failed: {e!r}"))
            finally:
                self.q.put(("idle",))

        threading.Thread(target=work, daemon=True).start()

    def show_group(self, plan: GroupPlan) -> None:
        """A group's runs in the list, each with its start, time and check, then the way back; the timeline plays them
        all (click a row to go to it)."""
        self.plan = plan
        self.steps.delete(0, "end")
        for i, ((run, p), at) in enumerate(zip(plan.items, plan.run_starts, strict=True)):
            text = f"{at:6.1f} s  {run:9s} {p.total:4.0f} s   "
            self.steps.insert("end", (text + "check passed") if p.check.ok else ("!! " + text + "CHECK FAILED"))
            if not p.check.ok:
                self.steps.itemconfig(i, fg="red")
        if plan.items:
            self.steps.insert("end", f"{plan.back_at:6.1f} s  back to the preset, one joint at a time "
                                     f"({plan.total - plan.back_at:.0f} s)")
        self.clock = 0.0
        self.scale.configure(to=max(plan.total, 1e-3))
        lines = [(f"{plan.group} by {plan.method}, into {plan.session_dir.name}: round {plan.round}, "
                  f"{len(plan.items)} of its {plan.of} runs left (those the session holds are skipped), "
                  f"{plan.total / 60:.1f} min of arm time"),
                 ("The arm goes from each run's last target straight to the next run's, and back to the preset "
                  "once, at the end. Between runs it holds still while the next is checked from where it stands.")]
        lines += [f"left out: {r}, {P.left_out(plan.method)[r]}" for r in plan.left_out]
        for run, p in plan.items:
            if not p.check.ok:
                lines += [f"{run}:", *p.lines]
        self.say("From the preset:\n" + "\n".join(lines))
        self.set_status(("check passed" if plan.ok else "CHECK FAILED: nothing may move")
                        + f": {plan.group}, {len(plan.items)} runs, {plan.total / 60:.1f} min of arm time")

    def show_plan(self, plan: PolicyPlan | GroupPlan | A.Plan, live: bool = False) -> None:
        if isinstance(plan, A.Plan):
            A.App.show_plan(self, plan, live)
            return
        if isinstance(plan, GroupPlan):
            self.show_group(plan)
            return
        self.plan = plan
        prev, check = plan.prev, plan.check
        self.steps.delete(0, "end")
        bad = {p.split("(")[1].split(")")[0] for p in check.problems if "(" in p}
        for i, t in enumerate(prev.targets):
            text = f"{plan.starts[i]:6.1f} s  {t.name:14s} {t.split:5s} hold {t.hold_s:4.1f} s"
            self.steps.insert("end", ("!! " if t.name in bad else "") + text)
            if t.name in bad:
                self.steps.itemconfig(i, fg="red")
        self.clock = 0.0
        self.scale.configure(to=max(plan.total, 1e-3))
        head = "From where the arm stands:" if live else "From the preset:"
        self.say(head + "\n" + "\n".join(plan.lines))
        self.set_status(("check passed" if check.ok else "CHECK FAILED: nothing may move")
                        + f": {len(prev.targets)} targets, {plan.total:.0f} s of arm time")

    def show_preview(self, dt: float) -> None:
        plan = self.plan
        if isinstance(plan, A.Plan):
            self.show_sim(None)
            A.App.show_preview(self, dt)
            return
        if plan is None:
            return
        group = plan if isinstance(plan, GroupPlan) else None
        one = plan   # a run, or a group's whole chain
        if one.prev is None:
            return
        if self.playing:
            self.clock = min(one.total, self.clock + dt * float(self.speed.get().rstrip("x")))
            if self.clock >= one.total:
                self.playing = False
                self.play_btn.configure(text="Play")
        self._scale_lock = True
        self.scale.set(self.clock)
        self._scale_lock = False
        prev = one.prev
        row = prev.at(self.clock)
        pose = P.to_arm(self.settings, prev.q[row])
        reading = self.near.measure(self.urdf(pose)) if self.near else None
        problem = reading.problem() if reading else None
        self.model.geom_rgba[self.enc_geoms] = (0, 0, 0, 0)
        self.model.geom_rgba[self.mc_geoms] = (0, 0, 0, 0)
        self.show_sim(row, bad=problem is not None)
        seg = int(prev.segment[row])
        line = seg if group is None else group.row_at(prev.t[row])   # a group's list holds its runs and the way back
        if self.playing:
            self.steps.selection_clear(0, "end")
            self.steps.selection_set(line)
            self.steps.see(line)
        self.time_lbl.configure(text=f"{A._clock(prev.t[row])} / {A._clock(one.total)}")
        target = prev.targets[seg]
        if group is not None and prev.t[row] > group.back_at:
            lines = [f"{group.group}: back to the preset, one joint at a time, at the dashboard's speed and ramp",
                     "", "PREVIEW (sim): green", ""]
        else:
            err = np.linalg.norm(prev.tip[row] - np.asarray(target.pos)) * 1e3
            k = 0 if group is None else min(line, len(group.items) - 1)   # the last row of a run is still its
            head = [] if group is None else [f"{group.group}: run {k + 1} of {len(group.items)}, "
                                             + group.items[k][0]]
            lines = [*head, f"target {target.name} ({target.split})", (f"{prev.t[row] - one.starts[seg]:5.1f} of "
                     f"{target.hold_s:.1f} s"), "", "PREVIEW (sim): green, the policy in nominal ArmReachPoseDash",
                     f"tip {err:6.1f} mm from the target", ""]
        lines += [f"{j:15s} {pose[j]:8.1f} deg" for j in P.JOINTS]
        if reading:
            low = reading.floor_link.removesuffix("_link")
            a, b = (x.removesuffix("_link") for x in reading.gap_links)
            lines += ["", f"lowest part   {low:10s} {reading.floor_m * 100:5.1f} cm above the table",
                      f"closest pair  {a} / {b}  {reading.gap_m * 1000:.0f} mm"]
        if problem:
            lines += ["", f"TOO CLOSE: {problem}"]
        self.info.configure(text="\n".join(lines), fg="red" if problem else "black")

    def _jump(self, _e) -> None:
        if self.plan is None or self.running or not self.steps.curselection():
            return
        i = self.steps.curselection()[0]
        if isinstance(self.plan, GroupPlan):   # a group's list: its runs, then the way back
            self.clock = [*self.plan.run_starts, self.plan.back_at][i]
            return
        self.clock = self.plan.starts.get(i, 0.0)

    # ---- the run -----------------------------------------------------------------------------------------------------

    def on_run(self) -> None:
        if self.busy:
            return
        self.guard_wanted = self.guard_on.get()
        what = self.what.get()
        group = self.run_box.get() if what not in SESSION and self.run_box.get() in P.GROUPS else None
        if what in SESSION:
            if not isinstance(self.plan, A.Plan):
                messagebox.showerror("Cannot run", f"The preview is not of {what}: press Check first.")
                return
            A.App.on_run(self)
            return
        dry = self.dry.get()
        if not dry and not self.ckpt.get().strip():
            messagebox.showerror("Cannot run", "The arm runs a trained policy: name its checkpoint.")
            return
        if not dry and not self.targets_entry.get().strip():
            messagebox.showerror("Cannot run", "The arm runs P3's targets: name the targets file (the bank's are "
                                               "for dry runs).")
            return
        try:
            checkpoint, path, run, moving = self.picked()
        except ValueError as e:
            messagebox.showerror("Cannot run", str(e))
            return
        method = self.method.get().strip() or "dr"
        session_dir = self.session_dir(dry)
        # Check is optional (the user's call, Dec 8): every run is previewed and checked again from where the arm
        # stands before it moves (_one_run). A Check of these very choices that failed still stops Run here.
        minutes = 0.0
        expand = None   # a group run without its Check: the worker lists its runs
        if group is not None:
            if moving or not self.back.get():
                messagebox.showerror("Cannot run", f"{run} moves every joint and goes back to the preset: empty "
                                                   "'move only' and tick 'back to the start'.")
                return
            plan = self.plan if isinstance(self.plan, GroupPlan) else None
            if plan is not None and plan.key() == (run, method, checkpoint, path, session_dir):
                if not plan.ok:
                    messagebox.showerror("Cannot run", f"A run of {run} failed its check: nothing may move.")
                    return
                jobs = [Job(checkpoint, method, path, r) for r, _ in plan.items]
                minutes = plan.total / 60
            else:
                jobs, expand = [], Job(checkpoint, method, path, run)
        else:
            plan = self.plan if isinstance(self.plan, PolicyPlan) else None
            if plan is not None and plan.prev.targets[0].run == run and not plan.check.ok:
                messagebox.showerror("Cannot run", "The preview failed its check: nothing may move.")
                return
            jobs = [Job(checkpoint, method, path, run, moving)]
        if dry:
            self.say(f"dry run: recording into {session_dir}")
        self.run_dir = session_dir
        if not dry and not messagebox.askokcancel(
                "Before the arm moves",
                "Is robotic-arm's dashboard closed?\n\nThe window will connect, read where the arm stands, check the "
                "encoders against OptiTrack, preview and check the run from there, and ask once more before anything "
                "moves."):
            return
        self.busy = self.running = True
        self.stop.clear()
        self.pause.clear()
        self.pause_var.set(False)
        self.playing = False
        self._controls(False)
        self.stop_lbl.configure(bg="#d11a1a")
        self.live_enc = {}
        self.preview_row = None
        self.run_elapsed, self.run_clock = 0.0, ""
        self.tracker = None
        with_mocap = self.mocap_on.get() and not dry
        if self.registration is not None and with_mocap:
            self.tracker = V.Tracker(R.Registration.load(self.registration), R.ArmFK())
        args = (session_dir, dry, with_mocap, self.back.get(), jobs, group, minutes, expand)
        self.worker = threading.Thread(target=self._run_policy, args=args, daemon=True)
        self.worker.start()

    def _run_policy(self, session_dir: Path, dry: bool, with_mocap: bool, back: bool, jobs: list[Job],
                    group: str | None, minutes: float, expand: Job | None = None) -> None:
        """The jobs, one after another on one connection: a single run, or a group's runs, chained (each from where
        the one before ended; only the last goes back to the preset). The first stop or refusal ends them all: after
        a refusal between runs, the arm goes back to the preset, checked from where it stands, unless the encoders
        cannot be trusted; after a stop, it stays where it is."""
        post = self.q.put
        say = lambda text: post(("say", text))   # noqa: E731
        done = 0
        try:
            if expand is not None and group is not None:   # a group run without its Check: list its runs here
                post(("status", f"{group}: building the policy and listing the runs the session does not hold ..."))
                policy = self.policy(expand.checkpoint)
                runs, _ = P.group_runs(Path(expand.targets).expanduser(), P.GROUPS[group], expand.method)
                sha = policy.describe().get("sha256")
                _, left = P.round_left({r: P.recorded(session_dir, expand.method, r, sha) for r in runs})
                jobs = [Job(expand.checkpoint, expand.method, expand.targets, r) for r in left]
            with robot.connect(dry_run=dry, start_deg={j: 0.0 for j in safety.ARM_JOINTS}) as arm:
                sessions = e1.sessions_for(arm)
                if with_mocap:
                    from simgap.mocap.logger import MocapLogger

                    self.logger = MocapLogger().__enter__()
                elif not dry:
                    say("warning: OptiTrack is off, so the encoders are not checked against it")
                last: PolicyPlan | None = None   # the last run recorded: the arm stands where it ended
                ending = "done"
                for i, job in enumerate(jobs):
                    if self.stop.is_set():   # STOP between a group's runs: nothing is moving
                        raise recorder.Stopped("stopped by the user between runs")
                    if group is not None:
                        if i and self.pause.is_set():
                            say(f"{group}: stopping after {jobs[i - 1].run}, as asked ('stop after this run')")
                            ending = "back"
                            break
                        self.group_line = f"{group} by {job.method}: run {i + 1} of {len(jobs)}, {job.run}"
                        say(f"---- {self.group_line}")
                    result, plan = self._one_run(arm, sessions, session_dir, dry, back, job, group, len(jobs),
                                                 minutes, first=i == 0, last=group is None or i == len(jobs) - 1,
                                                 post=post, say=say)
                    if result != "recorded":
                        ending = "back" if result == "refused" else "stay"
                        break
                    last = plan
                    done += 1
                if group is not None and last is not None and ending == "back":
                    self._go_back(arm, sessions, session_dir, dry, last, post, say)
                elif group is not None and last is not None and ending == "stay":
                    say("the arm stays where the last run left it: bring it to the preset from the dashboard")
        except P.Strayed as e:
            say(f"STOPPED: the arm left the preview's path: {e}. 0xF7 sent to every motor. What was recorded is kept "
                "as <trial>_stopped.")
        except recorder.Stopped:
            if self.guard_reason:
                say(f"STOPPED BY THE LIVE GUARD: {self.guard_reason}. 0xF7 sent to every motor. Look at the arm "
                    "before running again.")
            else:
                say("STOPPED: 0xF7 sent to every motor. What was recorded is kept as <trial>_stopped.")
        except recorder.BoardSilent as e:
            say(f"STOPPED: {e}. 0xF7 sent to every motor.")
        except robot.BusyError as e:
            say(str(e))
        except Exception as e:  # noqa: BLE001 - connect() already sent 0xF7; the window must say why it ended
            say(f"run ended by an error (0xF7 sent to every motor if anything was moving): {e!r}")
        finally:
            if group is not None:
                say(f"{group}: all {len(jobs)} runs recorded into {session_dir}" if done == len(jobs) else
                    f"{group}: {done} of {len(jobs)} runs recorded. With the arm at the preset, Check and Run {group} "
                    "again to go on: the runs the session holds are skipped.")
            if self.logger is not None:
                self.logger.__exit__(None, None, None)
                self.logger = None
            self.group_line = ""
            post(("ended",))

    def _guard(self, post, say, dry: bool) -> threading.Event:
        """The live guard, watching while the returned event is set (clear it when the arm stops moving)."""
        self.guard_reason = None
        watching = threading.Event()
        if not self.guard_wanted:
            say("LIVE GUARD OFF (unticked): OptiTrack does not stop the run, nor does the sim preview; the stop on a "
                "silent board and STOP still do")
        elif self.logger is not None and self.registration is not None:
            guard = G.LiveGuard(self.registration, self.settings, self.urdf_map, safety.ARM_JOINTS)
            guard.clearance.measure(guard.urdf(self.live_enc))   # builds what it measures with, before moving
            watching.set()
            threading.Thread(target=self._watch, args=(guard, watching, post), daemon=True).start()
            say(f"live guard on: stops the run if OptiTrack sees a part within {G.FLOOR_TRIP_M * 100:g} cm "
                f"of the table or {G.GAP_TRIP_M * 1000:g} mm of another, or a joint {G.DRIFT_DEG:g} deg from "
                "its encoder")
        elif not dry:
            say("warning: no live guard (OptiTrack off or not registered)")
        return watching

    def _on_sample(self, j: str, deg: float) -> None:
        self.live_enc[j] = deg

    def _go_back(self, arm, sessions, session_dir: Path, dry: bool, last: PolicyPlan, post, say) -> None:
        """A group ended between runs: back to the preset from the last run's end, checked from where the arm stands
        (`P.go_back`), the live guard on."""
        self._backing(post)
        watching = self._guard(post, say, dry)
        try:
            ok = P.go_back(arm, sessions, session_dir, {j: 0.0 for j in P.JOINTS}, self.checker_for(),
                           last.check.back, dry_run=dry, stop=self.stop, on_sample=self._on_sample, say=say)
        finally:
            watching.clear()
        say("back at the preset" if ok else "the arm stays where it is: bring it to the preset from the dashboard")

    def _one_run(self, arm, sessions, session_dir: Path, dry: bool, back: bool, job: Job, group: str | None,
                 runs: int, minutes: float, first: bool, last: bool, post, say) -> tuple[str, PolicyPlan | None]:
        """One policy run, from reading where the arm stands to its way back (only if `last`: a group's other runs
        leave the arm at their last target, for the next to start from). Returns "recorded" and the run's checked
        plan; or, nothing moved, "refused" (the arm may go back to the preset) or "stay" (it may not: the encoders
        cannot be trusted, or it was never moved). A group's first run starts at the preset, and only it asks. Only
        it checks the encoders against OptiTrack, too (the user's call, Dec 8: the check between runs stopped the first
        `all train` when Motive misread the forearm by 17 deg); the live guard watches every run."""
        policy, targets = self.policy(job.checkpoint), self.targets(job.targets, job.run)
        read = arm.read_positions(list(safety.ARM_JOINTS), timeout=0.3)
        missing = [j for j in safety.ARM_JOINTS if j not in read]
        if missing:
            say(f"no encoder reading from {missing}: nothing moved")
            return "stay", None
        self.live_enc = {j: read[j].deg for j in safety.ARM_JOINTS}
        say("The arm stands at " + ", ".join(f"{j} {self.live_enc[j]:.1f}" for j in safety.ARM_JOINTS))
        if group is not None and first:
            off = [f"{j} {self.live_enc[j]:.1f}" for j in P.JOINTS if abs(self.live_enc[j]) > P.PRESET_DEG]
            if off:
                say(f"not at the preset ({', '.join(off)} deg; a group starts there, within {P.PRESET_DEG:g} deg): "
                    "nothing moved. Bring the arm to the preset from the dashboard and close it.")
                return "stay", None
        if (first or group is None) and self.logger is not None and not self._encoders_agree_with_optitrack(say):
            return "stay", None
        post(("status", f"previewing and checking {job.run or 'the run'} from where the arm stands ..."))
        start = {j: self.live_enc[j] for j in P.JOINTS}
        preset = {j: 0.0 for j in P.JOINTS} if group is not None else None   # a group's: back to it, cap from it
        prev, check = P.plan(policy, targets, start, self.settings, self.checker_for(), back, moving=job.moving,
                             back_to=preset, load_from=preset)
        post(("plan_live", PolicyPlan(prev, check)))
        if not check.ok:
            say(f"CHECK FAILED for {job.run or 'the run'} from where the arm stands: nothing moved")
            return "refused", None
        if first:
            dry_text = "DRY RUN: simulated arm. " if dry else ""
            if group is None:
                text = (f"{dry_text}The policy will drive the arm for {prev.total_s:.0f} s through "
                        f"{len(prev.targets)} targets"
                        + (", then each joint goes back to where it stands now, one at a time" if back else ""))
            else:
                how_long = f"{minutes:.1f} min of arm time" if minutes else "not previewed as a whole (no Check)"
                text = (f"{dry_text}{group} by {job.method}: {runs} runs, one after another, {how_long}. "
                        "The arm goes from each run's last target straight to the next run's, and back to the "
                        "preset once, at the end, one joint at a time. Before each next run, the run must pass its check "
                        "again from where the arm stands (it holds still meanwhile); the encoders are checked against "
                        "OptiTrack only now, and the live guard, if ticked, watches every run. You are not asked again. STOP (Esc) stops the run and the group, the arm where it "
                        "is; 'stop after this run' ends the group between runs and brings the arm back to the preset")
            answer, ready = {}, threading.Event()
            if not self.guard_wanted:
                text = "LIVE GUARD OFF: OptiTrack will not stop the run. " + text
            post(("confirm", text + f", into {session_dir.name}.\n\nTable clear, base screwed down, power switch "
                                    "in reach?", answer, ready))
            while not ready.wait(0.1):
                if self.stop.is_set():
                    return "refused", None
            if not answer.get("go"):
                say("cancelled: nothing moved")
                return "refused", None
        if self.stop.is_set():   # STOP while this run was being checked: nothing of it has moved
            raise recorder.Stopped("stopped by the user before the run")

        def on_step(k: int, elapsed: float, seg: int, row: int, stray: np.ndarray) -> None:
            self.preview_row, self.stray, self.run_seg, self.run_elapsed = row, stray, seg, elapsed

        watching = self._guard(post, say, dry)
        post(("status", f"RUNNING{': ' + self.group_line if self.group_line else ''}. STOP or Esc stops every motor"))
        try:
            P.record(arm, sessions, policy, prev, check, session_dir, job.method, settings=self.settings,
                     dry_run=dry, stop=self.stop, on_sample=self._on_sample, on_step=on_step, mocap=self.logger,
                     say=say, extra={"live_guard": self.guard_wanted}, on_start=lambda name: post(("video", name)),
                     on_saved=lambda name: post(("saved", name)), checker=self.checker_for(),
                     on_back=lambda: self._backing(post), go_back_after=last)
        finally:
            watching.clear()
        say(f"done: {job.run or 'the run'} recorded into {session_dir}"
            + ("" if last else "; the arm holds at its last target for the next run"))
        return "recorded", PolicyPlan(prev, check)

    def _backing(self, post) -> None:
        """The policy's part is over: the joints go back one at a time, so there is no preview to show or follow."""
        self.preview_row = None
        post(("status", "MOVING BACK to the start, one joint at a time: STOP or Esc stops every motor"))

    # ---- every frame -------------------------------------------------------------------------------------------------

    def drain(self) -> None:
        """App.drain, plus the policy run's video: started as the arm starts moving, named once its trial is saved."""
        keep = []
        while True:
            try:
                msg = self.q.get_nowait()
            except Exception:  # noqa: BLE001 - queue.Empty
                break
            if msg[0] == "video":
                self.end_video()
                if self.run_dir is not None:
                    self.trial = msg[1]
                    self.video_trial = msg[1]
                    self.video = A.TrialVideo(self.run_dir / "videos" / f"{msg[1]}.partial.mp4")
                    self.run_started = time.monotonic()
            elif msg[0] == "saved":
                if self.video is not None:
                    video, self.video = self.video, None
                    path = video.close(video.path.with_name(f"{msg[1]}.mp4"))
                    self.say(f"  video {path.name}: {video.frames / A.FPS:.0f} s")
            elif msg[0] == "ended":
                self.preview_row = None
                keep.append(msg)
            else:
                keep.append(msg)
        for msg in keep:
            self.q.put(msg)
        super().drain()

    def show_live(self) -> None:
        if isinstance(self.plan, A.Plan):
            self.show_sim(None)
            A.App.show_live(self)
            return
        enc = dict(self.live_enc)
        q_enc = self.urdf(enc)
        v = None
        if self.tracker is not None and self.logger is not None:
            now = time.time_ns()
            bodies = {b: R.pose(pos, rot) for b, (t_ns, pos, rot) in self.logger.latest().items()
                      if now - t_ns < V.STALE_S * 1e9}
            if "base" in bodies:
                v = self.tracker.step(bodies, q_enc)
        if v is not None:
            V.put(self.model, self.data, v)
            self.model.geom_rgba[self.enc_geoms] = self.enc_rgba
            self.model.geom_rgba[self.mc_geoms] = self.mc_rgba
        else:
            self.show_arm(enc, None)
        if not self.show_enc.get():
            self.model.geom_rgba[self.enc_geoms] = (0, 0, 0, 0)   # hidden: only a display; the run still uses them
        row = self.preview_row
        stray = self.stray if row is not None else None
        off = bool(stray is not None and stray.max() > P.TRACK_DEG)   # outside the checked poses; stops nothing
        self.show_sim(row, bad=off)
        prev = self.plan.prev if self.plan is not None else None
        sim = P.to_arm(self.settings, prev.q[row]) if prev is not None and row is not None else {}
        lines = [f"{'arm deg':15s} {'encoder':>8s} {'OptiTrack':>9s} {'sim':>8s} {'off path':>8s}"]
        for i, j in enumerate(P.JOINTS):
            mc = "" if v is None or j not in v.q_mocap else f"{V.arm_deg(j, v.q_mocap[j], self.urdf_map):9.1f}"
            lines.append(f"{j:15s} {enc.get(j, math.nan):8.1f} {mc:>9s} {sim.get(j, math.nan):8.1f} "
                         + ("" if stray is None else f"{stray[i]:8.1f}"))
        head = ("LIVE: orange = OptiTrack, green = sim preview" + (", blue = encoders" if self.show_enc.get() else
                                                                     "\n(tick 'encoder arm' for the encoders' blue)"))
        progress = ""
        if prev is not None and row is not None:
            target = prev.targets[self.run_seg]
            lag = self.run_elapsed - prev.t[row]
            self.run_clock = f"{A._clock(self.run_elapsed)} / {A._clock(prev.total_s)}"
            progress = (f"target {self.run_seg + 1} of {len(prev.targets)}: {target.name}   "
                        f"arm {lag:+.2f} s behind the preview")
            self.follow(min(self.run_elapsed, prev.total_s))
        if v is None and self.tracker is not None:
            lines.append("\nOptiTrack: no base body seen yet")
        body = "\n".join(lines)
        worst = "" if stray is None else f"furthest off the preview's path: {stray.max():.1f} deg (no stop; past " \
                                         f"{P.TRACK_DEG:g}, outside the checked poses)"
        trial = "\n".join(x for x in (self.group_line, self.trial or "") if x)
        self.info.configure(text=f"{head}\n{trial}\n{progress}\n{worst}\n\n{body}",
                            fg="red" if off else "black")
        self.live_text = f"{trial}\n{progress or time.strftime('%H:%M:%S')}\n{head}\n{worst}\n\n{body}"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, help="the policy (default: the newest runs/posedash_dr*/model_*.pt)")
    parser.add_argument("--targets", type=Path,
                        help="the targets file (default: configs/pose_targets.toml if there, else bank targets for dry "
                             "runs)")
    parser.add_argument("--session", type=Path, help="the session folder (default: today's, data/YYYY-MM-DD_e2)")
    parser.add_argument("--method", default="dr", help="the trial names' method: dr (M1), nominal (M0), dr_delta ...")
    parser.add_argument("--run", help="the run or group to open on, e.g. 'all test' (default: the targets' first)")
    args = parser.parse_args()
    root = tk.Tk()
    session = args.session.expanduser().resolve() if args.session is not None else None
    RecordingApp(root, args.checkpoint, args.targets, session, args.method, args.run)
    root.mainloop()


if __name__ == "__main__":
    main()
