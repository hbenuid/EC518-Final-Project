"""How close the arm's parts come to the table and to each other, measured on the CAD's meshes (the URDF's).

The arm never hits the table or itself (our rule, Dec 7), so every pose a run on the real arm will pass through
is measured here before anything moves (`simgap.record.safety`):

- **The table**: the lowest vertex of each link's mesh, above the table top. base_link's frame is on the base's
  bottom face, so the table top is z = 0 (docs/platform/hardware.md). base_link and shoulder_link are left out: one is the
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

The reading is the narrowest gap and its pair, so a pair whose bounding spheres lie further apart than the narrowest
gap found so far is not measured, and the surface search skips what cannot be the nearest points: the reading is the
same, to the bit, as measuring everything. A mesh's surface lattice is built once per process.

Angles here are the URDF's, in radians, as MuJoCo takes them; `simgap.record.safety` maps the arm's degrees to them.
Joints not given stand at 0.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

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
CUBE_M = VOXEL_M * math.sqrt(3)   # a cube's diagonal: the furthest a fine point lies from its cube's coarse point
ROUNDING_M = 1e-9   # margin on the bounds that only prune the search, against float rounding
HULL_REACH_M = 0.1  # mj_geomDistance's distmax: hulls further apart read this
BOUND_SLACK_M = 1e-4   # bounding spheres are taken this much nearer than they are: covers GJK's tolerance


class Surface(NamedTuple):
    """A mesh's points for `Clearance.surface_gap`, in the mesh's frame."""

    fine: np.ndarray        # the lattice, at most SAMPLE_M apart on every triangle
    tree: cKDTree
    coarse: np.ndarray      # one fine point per VOXEL_M cube
    coarse_tree: cKDTree
    parent: np.ndarray      # each fine point's cube, as an index into `coarse`


_SURFACES: dict[bytes, Surface] = {}   # by mesh content: a mesh's lattice is built once per process, for every Clearance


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
        chains: dict[str, list[tuple[str, str]]] = {}

        def up(name: str) -> list[tuple[str, str]]:
            """(link, the joint that carries it) from `name` up to the root."""
            if name not in chains:
                chain, b = [], body[name]
                while b:
                    joint = m.joint(int(m.body_jntadr[b])).name if m.body_jntnum[b] else ""
                    chain.append((m.body(b).name, joint))
                    b = int(m.body_parentid[b])
                chains[name] = chain
            return chains[name]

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
        # Each geom's bounding sphere, in its own frame: around its mesh's vertices (whose hull MuJoCo measures), or
        # MuJoCo's own for a geom with no mesh.
        self.centre, self.radius = np.zeros((n, 3)), m.geom_rbound.astype(float)
        for g in range(n):
            if (mid := int(m.geom_dataid[g])) >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
                self.centre[g] = (v.min(axis=0) + v.max(axis=0)) / 2
                self.radius[g] = np.linalg.norm(v - self.centre[g], axis=1).max()
        self._pair_index = np.array(self.pairs, dtype=int).reshape(-1, 2)
        self.qadr = {j: m.joint(j).qposadr[0] for j in C.JOINTS + tuple(C.MIMIC)}
        slack_joints = [j for j in moving if j in C.DRIVEN] if slack_joints is None else list(slack_joints)
        self.slack = [(self.qadr[j], math.radians(slack_deg)) for j in slack_joints] if slack_deg else []
        self._surface: dict[int, Surface] = {}

    def surface(self, g: int) -> Surface:
        """Geom g's Surface. Built on first use, once per process: it depends on the mesh alone."""
        if g not in self._surface:
            m = self.model
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            key = hashlib.sha256(v.tobytes() + f.tobytes()).digest()
            if key not in _SURFACES:
                fine = _lattice(v, f, SAMPLE_M)
                _, first, parent = np.unique(np.floor(fine / VOXEL_M).astype(np.int64), axis=0, return_index=True,
                                             return_inverse=True)
                coarse = fine[first]
                _SURFACES[key] = Surface(fine, cKDTree(fine), coarse, cKDTree(coarse), parent.ravel())
            self._surface[g] = _SURFACES[key]
        return self._surface[g]

    def surface_gap(self, i: int, j: int) -> float:
        """Geoms i and j's gap measured on their surfaces as posed, less SURFACE_SHORT_M (so never longer than it
        is).

        j's coarse points first find where the two come closest: every fine point of j lies within c = CUBE_M (its
        cube's diagonal) of its cube's coarse point, which is itself a fine point, so the nearest fine pair has its j
        point in a cube whose coarse point is no more than c further from i than the nearest coarse point. Only the
        fine points of those cubes are compared.

        Three bounds only make that faster, and the result is the same to the bit. Measured to i's coarse points, a
        point reads at most c further than to i's fine points, and never nearer, so only j's coarse points within 2c
        of the nearest reading need measuring on i's fine points. The nearest fine pair is no further apart than the
        nearest coarse point is from i, so the fine search stops there."""
        d = self.data
        si, sj = self.surface(i), self.surface(j)
        Ri, Rj = d.geom_xmat[i].reshape(3, 3), d.geom_xmat[j].reshape(3, 3)

        def into_i(points: np.ndarray) -> np.ndarray:
            return (d.geom_xpos[j] + points @ Rj.T - d.geom_xpos[i]) @ Ri

        c = CUBE_M
        reach = REFINE_M + SURFACE_SHORT_M + c   # a coarse point of j further than this from i: not a candidate
        at = into_i(sj.coarse)
        rough, _ = si.coarse_tree.query(at, k=1, distance_upper_bound=reach + c + ROUNDING_M)
        if not np.isfinite(rough.min()):
            return REFINE_M
        near = rough <= rough.min() + 2 * c + ROUNDING_M
        coarse = np.full(len(at), np.inf)
        coarse[near], _ = si.tree.query(at[near], k=1, distance_upper_bound=reach)
        best = coarse.min()
        if not np.isfinite(best):
            return REFINE_M
        fine, _ = si.tree.query(into_i(sj.fine[coarse[sj.parent] <= best + c]), k=1,
                                distance_upper_bound=best + ROUNDING_M)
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
        # Two hulls are no nearer than their bounding spheres. The pairs go nearest spheres first, and once the spheres
        # lie further apart than the narrowest gap found, no pair left can be narrower: those are not measured. Of
        # equal gaps the first pair in self.pairs is kept, as measuring every pair in order keeps it.
        centre = d.geom_xpos + np.einsum("gij,gj->gi", d.geom_xmat.reshape(-1, 3, 3), self.centre)
        a, b = self._pair_index[:, 0], self._pair_index[:, 1]
        apart = np.linalg.norm(centre[a] - centre[b], axis=1) - self.radius[a] - self.radius[b] - BOUND_SLACK_M
        nearest = np.minimum(apart, HULL_REACH_M)   # mj_geomDistance reads HULL_REACH_M for anything further
        gap, best = math.inf, -1
        for k in np.argsort(nearest, kind="stable"):
            if nearest[k] > gap:
                break
            i, j = self.pairs[k]
            dist = mujoco.mj_geomDistance(m, d, i, j, HULL_REACH_M, None)
            if dist < REFINE_M:
                dist = max(dist, self.surface_gap(i, j))
            if dist < gap or (dist == gap and k < best):
                gap, best = dist, int(k)
        near = (self.link[self.pairs[best][0]], self.link[self.pairs[best][1]]) if best >= 0 else ("", "")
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


def _lattice(v: np.ndarray, f: np.ndarray, spacing: float) -> np.ndarray:
    """Points over a mesh (vertices v, faces f), at most `spacing` apart on every triangle, in the mesh's frame: the
    vertices, and on each triangle whose longest edge is over `spacing`, k steps along two of its edges. The triangles
    with the same k are laid out together, each in its own place, so the points and their order are as one triangle at
    a time would give them."""
    a, b, c = (v[f[:, n]] for n in range(3))
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)],
                     axis=0)
    k = np.ceil(longest / spacing).astype(np.int64)
    # A length a rounding off (float32, summed in another order) moves k only next to a whole number: there, as before.
    for t in np.flatnonzero(np.abs(longest / spacing - np.round(longest / spacing)) < 1e-3):
        k[t] = math.ceil(max(np.linalg.norm(b[t] - a[t]), np.linalg.norm(c[t] - a[t]), np.linalg.norm(c[t] - b[t]))
                         / spacing)
    count = np.where(k > 1, (k + 1) * (k + 2) // 2, 0)   # the grid points with i + j <= k
    start = len(v) + np.cumsum(count) - count
    pts = np.empty((len(v) + int(count.sum()), 3))
    pts[:len(v)] = v
    for n in np.unique(k[k > 1]):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        u, w = i[keep, None] / n, j[keep, None] / n
        t = np.flatnonzero(k == n)
        pts[start[t, None] + np.arange(len(u))] = a[t, None] + u * (b[t] - a[t])[:, None] + w * (c[t] - a[t])[:, None]
    return np.unique(np.round(pts, 6), axis=0)


def lowest(readings: Sequence[Reading]) -> Reading:
    """The worst of several readings: the lowest floor and the narrowest gap among them."""
    floor = min(readings, key=lambda r: r.floor_m)
    gap = min(readings, key=lambda r: r.gap_m)
    return Reading(floor.floor_m, floor.floor_link, gap.gap_m, gap.gap_links)
