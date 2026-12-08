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
- **Close pairs on their surfaces**: a hull reads short most where two parts sit close, as the gripper does by the
  forearm (hulls 10.4 mm apart at the preset, 1.1 mm with wrist_pitch at +35). A pair whose hulls come within
  REFINE_M is measured on its meshes' surfaces instead: a lattice of points SAMPLE_M apart on every triangle of both,
  the nearest two found, less the most the lattice can miss on each side (SAMPLE_M / sqrt 3: no point of a triangle
  whose edges are all under SAMPLE_M lies further from its corners), so it still reads short. Never less than the
  hulls' gap. Dec 7: the gripper stays 11-13 mm from the forearm over the wrist's whole range.
- **Slack**: the real arm stands a few degrees from the model (OptiTrack, Dec 6: the shoulder +5.2, the elbow +7.7),
  so `worst` measures a pose with each slack joint (the driven ones the run moves) at -slack, 0 and +slack, every
  combination, and keeps the worst. A moving wrist joint gets its slack along its path instead
  (`simgap.record.safety`).

Angles here are the URDF's, in radians, as MuJoCo takes them; `simgap.record.safety` maps the arm's degrees to them.
Joints not given stand at 0.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]  # compiled (scipy's _ckdtree): ty sees no members

from simgap.sim import constants as C
from simgap.sim import scene

FLOOR_M = 0.05      # every moving part at least this far above the table top
GAP_M = 0.01        # every two parts the run can bring together at least this far apart (hull to hull)
SLACK_DEG = 10.0    # each moving joint checked this far either side of where it is sent
BASE = "base_link"  # the URDF's root link: MuJoCo merges its geom into the world body
FIXED_HEIGHT = (BASE, "shoulder_link")   # links whose height no joint changes
REFINE_M = 0.02     # hulls closer than this: measure the pair on its surfaces
SAMPLE_M = 0.002    # the surface points' spacing
SURFACE_SHORT_M = 2 * SAMPLE_M / math.sqrt(3)   # the most two lattices can read a gap long by
VOXEL_M = 0.003     # one coarse point per cube of this side finds where to look first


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

    moving: the joints a run moves; they decide which pairs are measured. slack_joints: those of them `worst` turns
    either side (default: the driven ones).
    """

    def __init__(self, moving: Sequence[str] = C.DRIVEN, slack_deg: float = SLACK_DEG,
                 slack_joints: Sequence[str] | None = None):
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
        slack_joints = [j for j in moving if j in C.DRIVEN] if slack_joints is None else list(slack_joints)
        self.slack = [(self.qadr[j], math.radians(slack_deg)) for j in slack_joints] if slack_deg else []
        self._surface: dict[int, tuple[np.ndarray, cKDTree, np.ndarray, np.ndarray]] = {}

    def _lattice(self, g: int, spacing: float) -> np.ndarray:
        """Points over geom g's mesh, at most `spacing` apart on every triangle, in the mesh's frame."""
        m = self.model
        mid = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        pts = [v]
        for a, b, c in v[f]:
            k = math.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing)
            if k <= 1:
                continue
            i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
            keep = (i + j) <= k
            u, w = i[keep, None] / k, j[keep, None] / k
            pts.append(a + u * (b - a) + w * (c - a))
        return np.unique(np.round(np.vstack(pts), 6), axis=0)

    def surface(self, g: int) -> tuple[np.ndarray, cKDTree, np.ndarray, np.ndarray]:
        """Geom g's fine lattice (SAMPLE_M), its tree, one of its points per VOXEL_M cube (the coarse set), and the
        coarse point of each fine point's cube. Built on first use."""
        if g not in self._surface:
            fine = self._lattice(g, SAMPLE_M)
            _, first, parent = np.unique(np.floor(fine / VOXEL_M).astype(np.int64), axis=0, return_index=True,
                                         return_inverse=True)
            self._surface[g] = (fine, cKDTree(fine), fine[first], parent.ravel())
        return self._surface[g]

    def surface_gap(self, i: int, j: int) -> float:
        """Geoms i and j's gap measured on their surfaces as posed, less SURFACE_SHORT_M (so never longer than it
        is).

        j's coarse points first find where the two come closest: every fine point of j lies within c = VOXEL_M x
        sqrt 3 (its cube's diagonal) of its cube's coarse point, which is itself a fine point, so the nearest fine
        pair has its j point in a cube whose coarse point is no more than c further from i than the nearest coarse
        point. Only the fine points of those cubes are compared."""
        d = self.data
        _, ti, _, _ = self.surface(i)
        fj, _, cj, parent = self.surface(j)
        Ri, Rj = d.geom_xmat[i].reshape(3, 3), d.geom_xmat[j].reshape(3, 3)

        def into_i(points: np.ndarray) -> np.ndarray:
            return (d.geom_xpos[j] + points @ Rj.T - d.geom_xpos[i]) @ Ri

        c = VOXEL_M * math.sqrt(3)
        coarse, _ = ti.query(into_i(cj), k=1, distance_upper_bound=REFINE_M + SURFACE_SHORT_M + c)
        best = coarse.min()
        if not np.isfinite(best):
            return REFINE_M
        fine, _ = ti.query(into_i(fj[coarse[parent] <= best + c]), k=1)
        return float(fine.min()) - SURFACE_SHORT_M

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
            if dist < REFINE_M:
                dist = max(dist, self.surface_gap(i, j))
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
