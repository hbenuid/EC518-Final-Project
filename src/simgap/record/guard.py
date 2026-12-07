"""The live guard: while a run moves the arm, watch the arm as OptiTrack sees it and stop the run when it goes wrong.

The user's ask, Dec 7: "the optitracked arm should be able to catch itself when it is about to hit the floor or
itself". Every route is checked in sim before it moves (simgap.record.safety), but that check trusts the encoders, and
the encoders only know the motor shafts: a slipping drive, a lost homing or a board that lost power leaves them
describing an arm that isn't there (Dec 7: the shoulder's ground wire fell out; the upper arm fell 115 deg while the
window went on for 11 s). So, PERIOD_S apart during a run, `LiveGuard.check` takes the newest OptiTrack poses and:

- **drift**: each joint OptiTrack pins down (the two between each pair of tracked links) against its encoder; more
  than DRIFT_DEG apart stops the run. Looser than the start's 15 deg (simgap.mocap.view.AGREE_DEG), since the two
  streams lag each other a little in motion; a real failure blows past it (the fall: -7, -11, then -44 deg within
  0.5 s).
- **clearance**: the arm with OptiTrack's angles where it pins them down (the encoders' elsewhere), measured as the
  route check measures (simgap.sim.clearance, no slack): a part under FLOOR_TRIP_M above the table, or two parts
  under GAP_TRIP_M apart, stops the run. The route was checked to 5 cm and 1 cm with 10 deg of slack, so a trip means
  the arm has left its plan.

A frame with no base body is passed over: OptiTrack gaps (up to 1.5 s seen) do not stop runs; positive evidence does.
The window stops the run on a reason (the same 0xF7 to every board as STOP), and the recorder itself stops on a board
that goes silent (simgap.record.recorder.SILENT_S).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from simgap.mocap import register as R
from simgap.mocap import view as V
from simgap.sim.clearance import Clearance

PERIOD_S = 0.1       # how often the window runs the guard
DRIFT_DEG = 20.0     # encoder vs OptiTrack, during a run
FLOOR_TRIP_M = 0.03  # OptiTrack's arm this close to the table stops the run (the route keeps 5 cm)
GAP_TRIP_M = 0.005   # two parts this close stop the run (the route keeps 1 cm)


class LiveGuard:
    """Checks one OptiTrack frame at a time against the encoders and the arm's clearances."""

    def __init__(self, registration: Path, settings, urdf_map: dict[str, tuple[float, float]],
                 moving: Sequence[str] = R.ARM_JOINTS):
        self.tracker = V.Tracker(R.Registration.load(registration), R.ArmFK())
        self.settings = settings
        self.urdf_map = urdf_map
        self.clearance = Clearance(moving=tuple(moving), slack_deg=0.0)
        self.last = None   # the last frame's View, for the window and the tests

    def urdf(self, deg: Mapping[str, float]) -> dict[str, float]:
        return {j: math.radians(self.settings.joint(j).to_urdf(d)) for j, d in deg.items()}

    def check(self, bodies: Mapping, enc_deg: Mapping[str, float]) -> str | None:
        """The reason to stop the run now, or None. `bodies`: Motive's fresh poses (4x4, by body name); `enc_deg`:
        every arm joint's encoder angle (the arm's degrees)."""
        if "base" not in bodies or not enc_deg:
            return None
        q_enc = self.urdf(enc_deg)
        v = self.tracker.step(dict(bodies), q_enc)
        self.last = v
        if v is None:
            return None
        drift, unchecked = V.disagreements(v, dict(enc_deg), self.urdf_map, DRIFT_DEG)
        if drift:
            return "the encoders and OptiTrack drifted apart: " + "; ".join(drift)
        pinned = [j for j in R.ARM_JOINTS if j not in unchecked]
        q = q_enc | {j: v.q_mocap[j] for j in pinned}
        reading = self.clearance.measure(q)
        if (problem := reading.problem(FLOOR_TRIP_M, GAP_TRIP_M)) is not None:
            return f"OptiTrack sees the arm too close: {problem}"
        return None
