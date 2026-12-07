"""How close the arm's parts come to the table and to each other, measured on the CAD's meshes (the URDF's).

The arm never hits the table or itself (the user's rule, Dec 7), so every pose a run on the real arm will pass through
is measured here before anything moves (`simgap.record.safety`):

- **The table**: the lowest vertex of each link's mesh, above the table top. base_link's frame is on the base's
  bottom face, so the table top is z = 0 (docs/hardware.md). base_link and shoulder_link are left out: one is the
  base, the other turns on it about the vertical axis, so its lowest point stays 7.6 cm up whatever the arm does.
- **Itself**: the gap between two links, measured by MuJoCo's `mj_geomDistance` between their convex hulls. A hull
  wraps its link like shrink-wrap, so it reads every gap short: the real gap is at least as wide. Only pairs that the
  run can bring together are measured: a moving joint lies between them, and no joint connects them directly (a link
  and its parent meet at their joint by design). With the wrist held, the forearm, wrist and gripper keep their
  places on each other (their hulls 10.4 mm apart at the preset), so those pairs are not measured.
- **Slack**: the real arm stands a few degrees from the model (OptiTrack, Dec 6: the shoulder +5.2, the elbow +7.7),
  so `worst` measures a pose with each moving joint at -slack, 0 and +slack, every combination, and keeps the worst.

Angles here are the URDF's, in radians, as MuJoCo takes them; `simgap.record.safety` maps the arm's degrees to them.
Joints not given stand at 0.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco

from simgap.sim import constants as C
from simgap.sim import scene

FLOOR_M = 0.05      # every moving part at least this far above the table top
GAP_M = 0.01        # every two parts the run can bring together at least this far apart (hull to hull)
SLACK_DEG = 10.0    # each moving joint checked this far either side of where it is sent
BASE = "base_link"  # the URDF's root link: MuJoCo merges its geom into the world body
FIXED_HEIGHT = (BASE, "shoulder_link")   # links whose height no joint changes


@dataclass(frozen=True)
class Reading:
    """The closest a pose comes: to the table (`floor_m`, by `floor_link`) and between two parts (`gap_m`)."""

    floor_m: float
    floor_link: str
    gap_m: float
    gap_links: tuple[str, str]

    def problem(self, floor_m: float = FLOOR_M, gap_m: float = GAP_M) -> str | None:
        """What is too close, in words, or None when the pose is clear."""
        out = []
        if self.floor_m < floor_m:
            out.append(f"{self.floor_link} {self.floor_m * 100:.1f} cm above the table (needs {floor_m * 100:g})")
        if self.gap_m < gap_m:
            a, b = self.gap_links
            out.append(f"{a} and {b} {self.gap_m * 1000:.0f} mm apart (needs {gap_m * 1000:g})")
        return "; ".join(out) or None


class Clearance:
    """The arm's meshes on the `all` variant, posed by URDF angle and measured.

    moving: the joints a run moves; they decide which pairs are measured and which joints get the slack.
    """

    def __init__(self, moving: Sequence[str] = C.DRIVEN, slack_deg: float = SLACK_DEG):
        spec = scene.arm("all")
        spec.compiler.discardvisual = False   # the URDF importer drops geoms that collide with nothing: keep them
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.link = [m.body(int(b)).name if b else BASE for b in m.geom_bodyid]
        body = {(m.body(b).name if b else BASE): b for b in range(m.nbody)}

        def up(name: str) -> list[tuple[str, str]]:
            """(link, the joint that carries it) from `name` up to the root."""
            chain, b = [], body[name]
            while b:
                joint = m.joint(int(m.body_jntadr[b])).name if m.body_jntnum[b] else ""
                chain.append((m.body(b).name, joint))
                b = int(m.body_parentid[b])
            return chain

        def measured(a: str, b: str) -> bool:
            """Whether the run can bring links a and b together: the joints between them are more than one, and
            one of them moves."""
            ua, ub = up(a), up(b)
            common = {lk for lk, _ in ua} & {lk for lk, _ in ub}
            path = [j for lk, j in ua + ub if lk not in common]
            return len(path) > 1 and any(j in moving for j in path)

        n = m.ngeom
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if measured(self.link[i], self.link[j])]
        self.low = [g for g in range(n) if self.link[g] not in FIXED_HEIGHT]
        self.verts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:
                                     m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]].copy()
                      for g in self.low}
        self.qadr = {j: m.joint(j).qposadr[0] for j in C.JOINTS + tuple(C.MIMIC)}
        self.slack = [(self.qadr[j], math.radians(slack_deg)) for j in moving] if slack_deg else []

    def pair_names(self) -> list[tuple[str, str]]:
        return [(self.link[i], self.link[j]) for i, j in self.pairs]

    def _pose(self, q: Mapping[str, float]) -> None:
        d = self.data
        d.qpos[:] = 0.0
        for name, angle in q.items():
            d.qpos[self.qadr[name]] = angle
        for follower, (leader, ratio) in C.MIMIC.items():
            d.qpos[self.qadr[follower]] = ratio * d.qpos[self.qadr[leader]]

    def _measure_posed(self) -> Reading:
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        floor, low = math.inf, ""
        for g in self.low:
            z = float((d.geom_xpos[g][2] + self.verts[g] @ d.geom_xmat[g].reshape(3, 3)[2]).min())
            if z < floor:
                floor, low = z, self.link[g]
        gap, near = math.inf, ("", "")
        for i, j in self.pairs:
            dist = mujoco.mj_geomDistance(m, d, i, j, 0.1, None)
            if dist < gap:
                gap, near = dist, (self.link[i], self.link[j])
        return Reading(floor, low, gap, near)

    def measure(self, q: Mapping[str, float]) -> Reading:
        """The pose `q` (URDF radians by joint name) exactly as given."""
        self._pose(q)
        return self._measure_posed()

    def worst(self, q: Mapping[str, float]) -> Reading:
        """The closest `q` comes with every moving joint at -slack, 0 and +slack: the lowest floor and the narrowest
        gap, each from whichever combination gives it."""
        self._pose(q)
        base = self.data.qpos.copy()
        readings = []
        for offsets in itertools.product(*[(-s, 0.0, s) for _, s in self.slack]):
            self.data.qpos[:] = base
            for (adr, _), off in zip(self.slack, offsets, strict=True):
                self.data.qpos[adr] += off
            readings.append(self._measure_posed())
        return lowest(readings)


def lowest(readings: Sequence[Reading]) -> Reading:
    """The worst of several readings: the lowest floor and the narrowest gap among them."""
    floor = min(readings, key=lambda r: r.floor_m)
    gap = min(readings, key=lambda r: r.gap_m)
    return Reading(floor.floor_m, floor.floor_link, gap.gap_m, gap.gap_links)
