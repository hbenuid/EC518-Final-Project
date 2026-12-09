"""A video of one policy run in two sims: the sim with the delta model (M3, docs/methods.md) as the solid arm, the
original sim as a blue ghost over it. It shows what the delta model fixed in the sim: where the original sim's arm
reaches the target, the sim with Δ stops short, as the real arm did.

    uv run python -m simgap.analysis.sims_video                       # M0 nominal, Lab 1's test chain, 2x speed
    uv run python -m simgap.analysis.sims_video --side-by-side        # the two sims in two panels instead
    uv run python -m simgap.analysis.sims_video --speed 8 --out runs/delta/video_sims_ghost_8x.mp4 \
        --gif runs/presentation/media/sims_ghost_nominal_8x_960.gif                # the slides' GIF
    uv run python -m simgap.analysis.sims_video --speed 1 --policy runs/posedash_v4b_dr_s0/model_799.pt --method dr

Both sims run the policy through the test targets that one of Lab 1's groups ran (docs/experiments.md E2), in its
order, each held its 14 s, from where the arm stood at the group's start: the targets chained as on the arm, each sim
going on from where its own arm ended the target before.
- **The original sim** is the recording window's preview (`policy.preview`, nominal ArmReachPoseDash in plain MuJoCo).
- **The sim with Δ** is its twin with the delta model between the driver's ramp and the servo, worked out every
  POLICY_DT from the sim's state (`DeltaSim`, as `finetune.DeltaArm` does it in the -Delta envs), and the policy
  observing what the encoders would read: each joint's angle minus its Δ, and the tip from those angles.

The view gives how far each sim's tip is from the target, live (side by side, each panel also how far the policy
believes it is: the encoder reading, in the original sim the same). The band below gives the real arm's settled
distance on the same target by OptiTrack, its rounds averaged (`e2_scores`, every session in `e2_scores.SESSIONS`). At
the end the video holds on each sim's settled distance: the median over the targets of each target's median over its
hold's last 2 s, as `e2_scores` scores a run. Writes runs/delta/video_sims_ghost_<method>_<delta model>.mp4 (or,
side by side, video_sims_<method>_<delta model>.mp4), 1920x1080.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from simgap.analysis import e2_scores
from simgap.analysis.renders import INK, INK2, PLATE, _font
from simgap.methods import delta
from simgap.methods.finetune import FrozenDelta
from simgap.record import policy as P
from simgap.record import recorder
from simgap.sim import constants as C
from simgap.sim import scene, tasks, video

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "delta"
SESSION = "2026-12-08_e2"                                # Lab 1: its groups' chains are simulated
POLICY = REPO / "runs" / "posedash_v4b_s2" / "model_799.pt"   # M0 nominal, as Lab 1 ran it
DELTA = REPO / "runs" / "delta_v1_s2" / "model_999.pt"         # the delta model picked Dec 9
FPS = 25
W, H, GAP, BAND = 956, 930, 8, 150   # a panel, the gap between the two, the band below: 1920 x 1080
LINE_RGBA = (0.80, 0.0, 0.0, 1.0)   # the line from the tip to the target
LINE_RADIUS = 0.0025                # m
GHOST_RGB, GHOST_ALPHA = (0.145, 0.490, 0.878), 0.32   # the original sim's ghost: delta_video's blue
GHOST_INK = (30, 100, 190)                              # its text, darker for legibility
END_S = 5.0                          # the last frame is held this long, with the settled distances
BACKGROUND = (252, 252, 252)
CORR = [P.JOINTS.index(j) for j in delta.DELTA_JOINTS]


class DeltaSim(P.PreviewSim):
    """`PreviewSim` with the frozen delta model between the ramp and the servo: every POLICY_DT, Δ = DELTA_SCALE x
    clip(π_Δ(s), -1, 1) from the corrected joints' angles, speeds and servo targets and its own last action, held, and
    added to the servo's target every physics step (`finetune.DeltaArm`'s twin; wrist_roll gets none). Δ starts at 0.
    `encoders` and `encoder_tip()` are what the arm's encoders would read: each angle minus its Δ."""

    def __init__(self, checkpoint: Path):
        super().__init__()
        self.actor = FrozenDelta(checkpoint)
        self.kin = P.Kinematics()
        self.delta = np.zeros(len(P.JOINTS))
        self.last = torch.zeros(1, len(CORR))

    def reset(self, q) -> None:
        super().reset(q)
        self.delta = np.zeros(len(P.JOINTS))
        self.last = torch.zeros(1, len(CORR))

    def step(self, action, targets: P.SpeedTargets) -> np.ndarray:
        d, ramp = self.data, self.ramp
        if ramp is None:
            raise RuntimeError("reset() puts the arm somewhere before it steps")
        for s in range(self.substeps):
            goal = targets.substep(action)
            pos, vel = ramp.step(goal, C.TIMESTEP)
            ctrl = pos + self.feedforward * vel
            if s == 0:   # each policy step starts on a multiple of POLICY_DT, when DeltaArm works Δ out anew
                obs = np.concatenate([self.q[CORR], self.qd[CORR], ctrl[CORR]])
                with torch.no_grad():
                    self.last = self.actor(torch.cat([torch.as_tensor(obs, dtype=torch.float32)[None], self.last], -1))
                self.delta[CORR] = delta.DELTA_SCALE * self.last[0].clamp(-1.0, 1.0).numpy()
            d.ctrl[self.act] = ctrl + self.delta
            mujoco.mj_step(self.model, d)
        return targets.target.copy()

    @property
    def encoders(self) -> np.ndarray:
        return self.q - self.delta

    def encoder_tip(self) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.tip(self.encoders)


@dataclass
class Track:
    """A sim's run, one row per policy step, row 0 the start: the joints (URDF rad), the tip (m), the tip the policy
    believes (m), and the target active."""

    q: np.ndarray
    tip: np.ndarray
    seen: np.ndarray
    segment: np.ndarray


def original(policy: P.Policy, start_q: np.ndarray, targets: list[P.Target]) -> Track:
    prev = P.preview(policy, start_q, targets)
    return Track(prev.q, prev.tip, prev.tip, prev.segment)


def with_delta(policy: P.Policy, start_q: np.ndarray, targets: list[P.Target], checkpoint: Path) -> Track:
    """`policy.preview`'s loop in `DeltaSim`, the policy observing the encoders' reading."""
    sim = DeltaSim(checkpoint)
    sim.reset(start_q)
    goals = P.SpeedTargets(sim.encoders)
    bounds = P.schedule(targets)
    n = round(bounds[-1] / C.POLICY_DT)
    q, tip, seen = np.zeros((n + 1, len(P.JOINTS))), np.zeros((n + 1, 3)), np.zeros((n + 1, 3))
    segment = np.zeros(n + 1, dtype=int)
    q[0], tip[0], seen[0] = sim.q, sim.tip()[0], sim.encoder_tip()[0]
    held = np.zeros(len(P.JOINTS))
    for k in range(n):
        seg = int(np.searchsorted(bounds, k * C.POLICY_DT, side="right")) - 1
        if k % policy.every == 0:
            pos, mat = sim.encoder_tip()
            held = policy(P.observation(sim.encoders, sim.qd, pos, mat, targets[seg], held))
        sim.step(held, goals)
        q[k + 1], tip[k + 1], seen[k + 1], segment[k + 1] = sim.q, sim.tip()[0], sim.encoder_tip()[0], seg
    return Track(q, tip, seen, segment)


def distances(track: Track, targets: list[P.Target]) -> tuple[np.ndarray, np.ndarray]:
    """Each row's tip distance from its target, and the believed tip's, mm."""
    goal = np.array([targets[s].pos for s in track.segment])
    return 1e3 * np.linalg.norm(track.tip - goal, axis=1), 1e3 * np.linalg.norm(track.seen - goal, axis=1)


def settled(mm: np.ndarray, targets: list[P.Target]) -> np.ndarray:
    """Each target's median distance over its hold's last SETTLE_S, ending END_MARGIN_NS before the hold does."""
    bounds = P.schedule(targets)
    t = np.arange(len(mm)) * C.POLICY_DT
    out = []
    for end in bounds[1:]:
        b = end - e2_scores.END_MARGIN_NS / 1e9
        out.append(float(np.median(mm[(t >= b - e2_scores.SETTLE_S) & (t < b)])))
    return np.array(out)


def chain(session: Path, method: str) -> tuple[list[P.Target], np.ndarray]:
    """The test targets `method`'s first round in `session` ran, in their order, and where the arm stood at the start
    (the encoders, URDF rad, from the first run's preview)."""
    trials = sorted(t for t in e2_scores.scored_trials(session, (method,)) if t.endswith("_r1"))
    if not trials:
        raise SystemExit(f"{session.name}: no finished test runs by {method}")
    metas = [json.loads((session / t / "meta.json").read_text())["targets"][0] for t in trials]
    targets = [P.Target(m["name"], P._vec3(m["pos"]), P._quat(m["quat"]), float(m["hold_s"]), m["split"],
                        run=m.get("run", "")) for m in metas]
    with np.load(session / trials[0] / "preview.npz") as f:
        start = f["q_urdf"][0].copy()
    return targets, start


def real_arm(method: str) -> dict[str, tuple[float, float, int]]:
    """Each target's settled distance on the real arm by `method`, rounds averaged: OptiTrack's (the rounds it saw),
    the encoders' (every round), and how many rounds."""
    scorer = e2_scores.Scorer()
    scores = [scorer.score(recorder.data_root() / s, t) for s in e2_scores.SESSIONS
              for t in e2_scores.scored_trials(recorder.data_root() / s, (method,))]
    by: dict[str, list[e2_scores.Score]] = {}
    for s in scores:
        by.setdefault(s.run, []).append(s)
    out = {}
    for run, ss in by.items():
        seen = [s.real_mm for s in ss if np.isfinite(s.real_mm)]
        out[run] = (float(np.mean(seen)) if seen else float("nan"), float(np.mean([s.enc_mm for s in ss])), len(ss))
    return out


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _plate(d: ImageDraw.ImageDraw, lines: Sequence[tuple[str, ImageFont.FreeTypeFont, tuple[int, ...]]], x: int = 14,
           y: int = 14) -> None:
    """Lines of text (text, font, ink) on a rounded plate at the panel's top left."""
    w = max(d.textlength(text, font=font) for text, font, _ in lines)
    heights = [font.size * 1.45 for _, font, _ in lines]
    d.rounded_rectangle([x, y, x + w + 28, y + sum(heights) + 14], radius=10, fill=PLATE)
    yy = y + 9
    for (text, font, ink), h in zip(lines, heights, strict=True):
        d.text((x + 14, yy), text, font=font, fill=ink)
        yy += h


def panel(img: np.ndarray, title: str, tip_mm: float, seen_mm: float, final: bool) -> np.ndarray:
    """The sim's name, its tip's distance from the target and the distance the policy believes; live, or, at the end,
    the settled medians."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2, f3 = _font("semibold", 34), _font("semibold", 30 if not final else 44), _font("normal", 24)
    if final:
        lines = [(title, f1, INK), (f"settled {tip_mm:.0f} mm from the target", f2, INK),
                 (f"the policy believes {seen_mm:.0f} mm", f3, INK2),
                 ("median over the targets of the last 2 s of each", _font("normal", 20), INK2)]
    else:
        lines = [(title, f1, INK), (f"tip {tip_mm:3.0f} mm from the target", f2, INK),
                 (f"the policy believes {seen_mm:3.0f} mm", f3, INK2)]
    _plate(d, lines)
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def _line(scn, a: np.ndarray, b: np.ndarray) -> None:
    """A thin capsule from a to b, added to a rendered scene."""
    if scn.ngeom >= scn.maxgeom or np.linalg.norm(b - a) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(LINE_RGBA, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, LINE_RADIUS, a, b)
    scn.ngeom += 1


def band(top: str, bottom: str) -> np.ndarray:
    """The strip below the panels: two lines, centred."""
    im = Image.new("RGB", (2 * W + GAP, BAND), BACKGROUND)
    d = ImageDraw.Draw(im)
    for text, font, ink, y in ((top, _font("normal", 26), INK2, 26), (bottom, _font("semibold", 30), INK, 76)):
        d.text(((2 * W + GAP - d.textlength(text, font=font)) / 2, y), text, font=font, fill=ink)
    return np.asarray(im)


def film(tracks: list[tuple[str, Track]], targets: list[P.Target], real: dict[str, tuple[float, float, int]],
         label: str, speed: float, out: Path) -> None:
    model = video.look_scene(tasks.POSE_VARIANT, True, W, H)
    d = mujoco.MjData(model)
    adr = [model.joint(C.ATTACHMENT_PREFIX + j).qposadr[0] for j in P.JOINTS]
    mocap = int(model.body(scene.TARGET).mocapid[0])
    tip = model.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id
    cam = video.camera(lookat=(0.02, 0.0, 0.385), distance=1.05, azimuth=135.0, elevation=-14.0)
    gap = np.full((H, GAP, 3), BACKGROUND, np.uint8)
    mm = [distances(tr, targets) for _, tr in tracks]
    total = P.schedule(targets)[-1]
    rows = np.arange(0, len(tracks[0][1].q), speed / FPS / C.POLICY_DT).round().astype(int)
    rows = rows[rows < len(tracks[0][1].q)]
    pace = "real time" if speed == 1 else f"{speed:g}x speed"
    frames = []

    def shots(k: int, final: bool) -> list[np.ndarray]:
        out_ = []
        for (title, tr), (tip_mm, seen_mm) in zip(tracks, mm, strict=True):
            target = targets[tr.segment[k]]
            d.qpos[adr] = tr.q[k]
            d.mocap_pos[mocap], d.mocap_quat[mocap] = target.pos, target.quat
            mujoco.mj_forward(model, d)   # the lights too, which mj_kinematics leaves unplaced
            renderer.update_scene(d, camera=cam)
            _line(renderer.scene, d.site_xpos[tip], np.asarray(target.pos))
            if final:
                out_.append(panel(renderer.render().copy(), title, float(np.median(settled(tip_mm, targets))),
                                  float(np.median(settled(seen_mm, targets))), True))
            else:
                out_.append(panel(renderer.render().copy(), title, tip_mm[k], seen_mm[k], False))
        return out_

    with mujoco.Renderer(model, H, W) as renderer:
        for k in rows:
            seg = int(tracks[0][1].segment[k])
            name = targets[seg].name
            opti, enc, n = real.get(targets[seg].run or name, (np.nan, np.nan, 0))
            top = f"{label} in both sims   ·   target {name} ({seg + 1} of {len(targets)})   ·   " \
                  f"{_clock(k * C.POLICY_DT)} / {_clock(total)}, {pace}   ·   red line: tip to target"
            bottom = (f"The real arm on {name}: {opti:.0f} mm from the target by OptiTrack, its encoders said "
                      f"{enc:.0f} mm ({n} runs)" if np.isfinite(opti) else
                      f"The real arm on {name}: OptiTrack lost the tip; its encoders said {enc:.0f} mm ({n} runs)")
            s = shots(k, False)
            frames.append(np.concatenate([np.concatenate([s[0], gap, s[1]], axis=1), band(top, bottom)], axis=0))
        s = shots(rows[-1], True)
    opti_all = [v[0] for v in real.values() if np.isfinite(v[0])]
    enc_all = [v[1] for v in real.values()]
    end = np.concatenate([np.concatenate([s[0], gap, s[1]], axis=1), band(
        f"{label}, settled distance from the target, median over the {len(targets)} test targets",
        f"The real arm: {np.median(opti_all):.0f} mm by OptiTrack, its encoders said {np.median(enc_all):.0f} mm "
        f"(median of {len(opti_all)} targets, runs averaged)")], axis=0)
    frames += [end] * round(END_S * FPS)
    video.write_mp4(frames, out, fps=FPS)


def ghost_scene() -> mujoco.MjModel:
    """The look scene (`video.look_scene`) with a second arm at the same spot, "ghost/", see-through blue."""
    spec = scene.world(tasks.POSE_VARIANT, target=True)
    spec.attach(scene.arm(tasks.POSE_VARIANT), prefix="ghost/", frame=spec.worldbody.add_frame())
    video.dress(spec, 2 * W + GAP, H)
    tasks.add_target_axes(spec.body(scene.TARGET))
    for geom in spec.geoms:
        if geom.parent.name.startswith("ghost/"):
            geom.rgba = [*GHOST_RGB, GHOST_ALPHA]
            geom.contype = geom.conaffinity = 0
    return spec.compile()


def ghost_plate(img: np.ndarray, lines: Sequence[tuple[str, ImageFont.FreeTypeFont, tuple[int, ...]]]) -> np.ndarray:
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    _plate(ImageDraw.Draw(over), lines, x=24, y=24)
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def film_ghost(solid: Track, ghost: Track, targets: list[P.Target], real: dict[str, tuple[float, float, int]],
               label: str, speed: float, out: Path) -> None:
    """One view: the sim with Δ as the solid arm, the original sim's arm as a blue ghost over it, a red line from the
    solid arm's tip to the target, and each one's distance from the target."""
    model = ghost_scene()
    d = mujoco.MjData(model)
    adr = {arm: [model.joint(arm + j).qposadr[0] for j in P.JOINTS] for arm in (C.ATTACHMENT_PREFIX, "ghost/")}
    mocap = int(model.body(scene.TARGET).mocapid[0])
    tip = model.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id
    cam = video.camera(lookat=(0.02, 0.0, 0.385), distance=1.05, azimuth=135.0, elevation=-14.0)
    mm_solid, mm_ghost = distances(solid, targets)[0], distances(ghost, targets)[0]
    total = P.schedule(targets)[-1]
    rows = np.arange(0, len(solid.q), speed / FPS / C.POLICY_DT).round().astype(int)
    rows = rows[rows < len(solid.q)]
    pace = "real time" if speed == 1 else f"{speed:g}x speed"
    big, small = _font("semibold", 34), _font("normal", 30)

    def shot(k: int) -> np.ndarray:
        target = targets[solid.segment[k]]
        d.qpos[adr[C.ATTACHMENT_PREFIX]], d.qpos[adr["ghost/"]] = solid.q[k], ghost.q[k]
        d.mocap_pos[mocap], d.mocap_quat[mocap] = target.pos, target.quat
        mujoco.mj_forward(model, d)   # the lights too, which mj_kinematics leaves unplaced
        renderer.update_scene(d, camera=cam)
        _line(renderer.scene, d.site_xpos[tip], np.asarray(target.pos))
        return renderer.render().copy()

    frames = []
    with mujoco.Renderer(model, H, 2 * W + GAP) as renderer:
        for k in rows:
            seg = int(solid.segment[k])
            name = targets[seg].name
            opti, _, n = real.get(targets[seg].run or name, (np.nan, np.nan, 0))
            img = ghost_plate(shot(k), [
                ("Sim + delta model (solid arm)", big, INK), (f"tip {mm_solid[k]:3.0f} mm from the target", small, INK),
                ("Original sim (blue ghost)", big, GHOST_INK), (f"tip {mm_ghost[k]:3.0f} mm from the target", small,
                                                                GHOST_INK)])
            top = f"{label}   ·   target {name} ({seg + 1} of {len(targets)})   ·   " \
                  f"{_clock(k * C.POLICY_DT)} / {_clock(total)}, {pace}   ·   red line: tip to target"
            bottom = (f"The real arm on {name}: {opti:.0f} mm from the target (OptiTrack, {n} runs)"
                      if np.isfinite(opti) else f"The real arm on {name}: OptiTrack lost the tip")
            frames.append(np.concatenate([img, band(top, bottom)], axis=0))
        last = shot(rows[-1])
    s_solid, s_ghost = np.median(settled(mm_solid, targets)), np.median(settled(mm_ghost, targets))
    opti_all = np.median([v[0] for v in real.values() if np.isfinite(v[0])])
    end = np.concatenate([ghost_plate(last, [
        (f"Settled, median of the {len(targets)} targets", small, INK2),
        (f"Sim + delta model: {s_solid:.0f} mm", _font("semibold", 48), INK),
        (f"Original sim: {s_ghost:.0f} mm", _font("semibold", 48), GHOST_INK)]), band(
        f"{label}, settled distance from the target (median of each hold's last 2 s)",
        f"The real arm: {opti_all:.0f} mm (OptiTrack). The original sim said {s_ghost:.0f} mm; "
        f"with the delta model, {s_solid:.0f} mm.")], axis=0)
    frames += [end] * round(END_S * FPS)
    video.write_mp4(frames, out, fps=FPS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--side-by-side", action="store_true", help="two panels instead of the ghost over the arm")
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--method", default="nominal", help="whose Lab 1 chain to run, and real-arm scores to show")
    parser.add_argument("--label", default="The nominal policy")
    parser.add_argument("--delta", type=Path, default=DELTA)
    parser.add_argument("--session", default=SESSION)
    parser.add_argument("--speed", type=float, default=2.0, help="sim seconds per video second")
    parser.add_argument("--out", type=Path, help="the mp4 (default: runs/delta/video_sims[_ghost]_<method>_<delta>.mp4)")
    parser.add_argument("--gif", type=Path, help="also a looping GIF of it, 960 px wide at 10 fps, for slides")
    args = parser.parse_args(argv)
    targets, start = chain(recorder.data_root() / args.session, args.method)
    policy = P.Policy(args.policy)
    tracks = [("Original sim", original(policy, start, targets)),
              ("Sim + delta model", with_delta(policy, start, targets, args.delta))]
    real = real_arm(args.method)
    print(f"{'target':10s}" + "".join(f"{t:>26s}" for t, _ in tracks) + f"{'real arm (OptiTrack / enc)':>30s}")
    rows = [(settled(a, targets), settled(b, targets)) for a, b in (distances(tr, targets) for _, tr in tracks)]
    for i, t in enumerate(targets):
        opti, enc, _ = real.get(t.run or t.name, (np.nan, np.nan, 0))
        print(f"{t.name:10s}" + "".join(f"{a[i]:13.0f} (sees {b[i]:3.0f})" for a, b in rows)
              + f"{opti:20.0f} / {enc:3.0f}")
    print(f"{'median':10s}" + "".join(f"{np.median(a):13.0f} (sees {np.median(b):3.0f})" for a, b in rows))
    kind = "" if args.side_by_side else "ghost_"
    out = args.out or OUT / f"video_sims_{kind}{args.method}_{args.delta.parent.name}.mp4"
    if args.side_by_side:
        film(tracks, targets, real, args.label, args.speed, out)
    else:
        film_ghost(tracks[1][1], tracks[0][1], targets, real, args.label, args.speed, out)
    print(f"-> {out}")
    if args.gif:
        video.write_gif(out, args.gif, fps=10, width=960)
        print(f"-> {args.gif}")


if __name__ == "__main__":
    main()
