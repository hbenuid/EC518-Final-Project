"""OptiTrack poses from the RASTIC lab's MQTT broker, timestamped on the logging PC's clock (docs/mocap.md, docs/data.md).

Motive publishes each rigid body on its own topic (configs/mocap.toml) as JSON: pos [x, y, z] in metres, rot
[qx, qy, qz, qw], and a metadata block with at least motive_timestamp, as mpc-quadrotor-landing read it. Each message
is stamped with time.time_ns() as it arrives, the clock the encoders use, and kept whole (its raw payload too), so a
better clock correction or a metadata field found later can be re-derived from the trial's files.

    uv run python -m simgap.mocap.logger                 # at the lab: are the bodies streaming, at what rate?
    uv run python -m simgap.mocap.logger --seconds 30    # a longer look, e.g. the noise floor by eye

The MQTT bridge adds a latency the NatNet stream's camera timestamps would have measured. The sync move (docs/data.md)
measures the offset between q_mocap and q_enc per session instead.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Self

import numpy as np

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "mocap.toml"


def load(path: Path = CONFIG) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def parse(payload: bytes | str) -> tuple[list[float], list[float], float, dict]:
    """(pos, quat x y z w, motive_timestamp, metadata) from one message; ValueError if it is not a pose."""
    try:
        data = json.loads(payload)
        pos = [float(v) for v in data["pos"]]
        rot = [float(v) for v in data["rot"]]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"not a rigid-body pose: {payload[:80]!r}") from e
    if len(pos) != 3 or len(rot) != 4:
        raise ValueError(f"pos needs 3 values and rot 4: {payload[:80]!r}")
    metadata = data.get("metadata") or {}
    stamp = metadata.get("motive_timestamp")
    return pos, rot, math.nan if stamp is None else float(stamp), metadata


class Recorder:
    """Collects the poses that arrive between begin() and end(), from any thread. `clock` is for tests."""

    def __init__(self, bodies: dict[str, str], clock: Callable[[], int] = time.time_ns):
        self.topics = {topic: name for name, topic in bodies.items()}
        self.clock = clock
        self._lock = threading.Lock()
        self._rows: list | None = None
        self.seen: dict[str, int] = dict.fromkeys(bodies, 0)
        self.last: dict[str, tuple[int, list[float], list[float]]] = {}
        self.bad = 0

    def on_message(self, topic: str, payload: bytes) -> None:
        t_ns = self.clock()
        name = self.topics.get(topic)
        if name is None:
            return
        try:
            pos, rot, stamp, _ = parse(payload)
        except ValueError:
            self.bad += 1
            return
        with self._lock:
            self.seen[name] += 1
            self.last[name] = (t_ns, pos, rot)
            if self._rows is not None:
                self._rows.append((t_ns, name, pos, rot, stamp, payload.decode() if isinstance(payload, bytes)
                                   else payload))

    def latest(self) -> dict[str, tuple[int, list[float], list[float]]]:
        """Each body's last pose: (arrival t_ns, pos, quat x y z w)."""
        with self._lock:
            return dict(self.last)

    def begin(self) -> None:
        with self._lock:
            self._rows = []

    def end(self) -> dict[str, np.ndarray]:
        """The rows since begin(), as mocap.npz's arrays (docs/data.md, with MQTT's fields in place of NatNet's)."""
        with self._lock:
            rows, self._rows = self._rows or [], None
        return {
            "t_ns": np.array([r[0] for r in rows], np.int64),
            "body": np.array([r[1] for r in rows], dtype="U32"),
            "pos": np.array([r[2] for r in rows], np.float64).reshape(-1, 3),
            "quat": np.array([r[3] for r in rows], np.float64).reshape(-1, 4),   # x y z w
            "motive_timestamp": np.array([r[4] for r in rows], np.float64),
            "payload": np.array([r[5] for r in rows], dtype=str),
        }


class MocapLogger(Recorder):
    """A Recorder subscribed to the lab's broker; a context manager that connects and runs paho's loop thread."""

    def __init__(self, config: dict | None = None, client_id: str = "simgap-mocap"):
        config = load() if config is None else config
        super().__init__(config["bodies"])
        self.host, self.port = config["broker"]["host"], int(config["broker"]["port"])
        import paho.mqtt.client as mqtt

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, protocol=mqtt.MQTTv311)
        self.client.on_connect = self._on_connect
        self.client.on_message = lambda _c, _u, msg: self.on_message(msg.topic, bytes(msg.payload))
        self.connected = threading.Event()

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties) -> None:
        if not reason_code.is_failure:
            for topic in self.topics:
                client.subscribe(topic)
            self.connected.set()

    def __enter__(self) -> Self:
        try:
            self.client.connect(self.host, self.port)
        except OSError as e:   # the name not resolving, or nothing listening: off the lab network, usually
            raise ConnectionError(f"cannot reach the MQTT broker {self.host}:{self.port} ({e}): is this computer on "
                                  "the lab network? (configs/mocap.toml)") from e
        self.client.loop_start()
        if not self.connected.wait(5.0):
            self.client.loop_stop()
            raise ConnectionError(f"no MQTT connection to {self.host}:{self.port} in 5 s (on the lab network?)")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def info(self) -> dict:
        """What session.json keeps about the stream."""
        return {"broker": f"{self.host}:{self.port}", "bodies": {n: t for t, n in self.topics.items()},
                "transport": "MQTT JSON from Motive (configs/mocap.toml)"}

    def stale(self, max_age_s: float = 0.5) -> list[str]:
        """The bodies with no pose in the last max_age_s: hidden markers, a body not defined in Motive, or no stream."""
        now = time.time_ns()
        return [n for n in self.seen if n not in self.last or now - self.last[n][0] > max_age_s * 1e9]


def check(seconds: float) -> None:
    """Listen for `seconds` and say, per body, whether it streams, at what rate, and how still it holds."""
    with MocapLogger(client_id="simgap-mocap-check") as log:
        print(f"connected to {log.host}:{log.port}; listening {seconds:g} s for {list(log.topics)}")
        log.begin()
        time.sleep(seconds)
        rows = log.end()
    for name, topic in log.info()["bodies"].items():
        mine = rows["body"] == name
        n = int(mine.sum())
        if n == 0:
            print(f"  {name:10s} {topic:20s} NOTHING: is the body defined and named so in Motive, its markers seen?")
            continue
        t = rows["t_ns"][mine] / 1e9
        rate = (n - 1) / (t[-1] - t[0]) if n > 1 else 0.0
        gaps = np.diff(t).max() * 1e3 if n > 1 else math.nan
        sd = rows["pos"][mine].std(axis=0) * 1e3
        print(f"  {name:10s} {topic:20s} {n:6d} poses  {rate:6.1f} Hz  longest gap {gaps:5.1f} ms  "
              f"pos sd {sd[0]:.3f} {sd[1]:.3f} {sd[2]:.3f} mm  at {np.round(rows['pos'][mine][-1], 3)} m")
    if log.bad:
        print(f"  {log.bad} messages were not poses")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to listen (default 5)")
    check(parser.parse_args().seconds)


if __name__ == "__main__":
    main()
