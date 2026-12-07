"""Motive's NatNet, asked directly: its server info and each rigid body's ball layout (docs/mocap.md).

    uv run python -m simgap.mocap.natnet                  # the server, and our bodies' balls in their own frames

The lab's MQTT relay carries each body's pose only. Motive itself knows where each body's balls sit in the body's
frame; it sends that in its model definitions. This asks for them once over unicast (NAT_CONNECT, then
NAT_REQUEST_MODELDEF on the command port) and says goodbye (NAT_DISCONNECT). It never subscribes to frames.

The packet layout follows NatNet 4.x as OptiTrack's own NatNetClient.py reads it: a uint16 message id, a uint16
payload size, the payload. In a model definition each data set is an int32 type, then (NatNet >= 4.1) an int32 byte
size, so the types not read here are skipped by size. A rigid body (type 1) is its name, id, parent id, offset[3],
(NatNet >= 4.2) the offset's orientation as a quaternion[4], then its marker count, every marker's offset[3] (metres, the body's frame), every marker's active label, and
(NatNet >= 4.0) every marker's name.
"""

from __future__ import annotations

import argparse
import itertools
import socket
import struct
import time
from dataclasses import dataclass

import numpy as np

SERVER = "172.16.0.27"   # Motive's PC, as the relay's mocap/health/config reports it
COMMAND_PORT = 1510
NAT_CONNECT, NAT_SERVERINFO, NAT_REQUEST_MODELDEF, NAT_MODELDEF, NAT_DISCONNECT = 0, 1, 4, 5, 9
RIGID_BODY = 1
OUR_BODIES = ("arm_base", "arm_upper_arm", "arm_forearm", "arm_tip")
SKIPPED: list[str] = []   # rigid bodies in the last model definition that could not be read


@dataclass
class BodyDef:
    name: str
    id: int
    markers: np.ndarray        # (n, 3) metres, in the body's own frame
    labels: list[int]
    marker_names: list[str]


def packet(message_id: int, payload: bytes = b"") -> bytes:
    return struct.pack("<HH", message_id, len(payload) + 1) + payload + b"\0"


def connect_payload(version: tuple[int, int, int, int] = (4, 2, 0, 0)) -> bytes:
    """What NatNetClient.py sends with NAT_CONNECT: 'Ping' in a 270-byte block, the client's NatNet version at 264."""
    block = bytearray(270)
    block[0:4] = b"Ping"
    block[264:268] = bytes(version)
    return bytes(block)


def _cstr(data: bytes, offset: int) -> tuple[str, int]:
    end = data.index(b"\0", offset)
    return data[offset:end].decode("utf-8", "replace"), end + 1


def parse_server_info(payload: bytes) -> dict:
    name, _ = _cstr(payload[:256], 0)
    return {"application": name, "version": tuple(payload[256:260]), "natnet": tuple(payload[260:264])}


def parse_rigid_body(data: bytes, natnet: tuple[int, ...]) -> BodyDef:
    major, minor = natnet[0], natnet[1]
    name, off = _cstr(data, 0)
    body_id, _parent = struct.unpack_from("<ii", data, off)
    off += 8 + 12                       # ids, then the offset from its parent (zero for a free body)
    if (major, minor) >= (4, 2):
        off += 16                       # NatNet 4.2 (Motive 3.4): the offset's orientation, a quaternion, follows
    (n,) = struct.unpack_from("<i", data, off)
    off += 4
    markers = np.array(struct.unpack_from(f"<{3 * n}f", data, off), float).reshape(n, 3)
    off += 12 * n
    labels = list(struct.unpack_from(f"<{n}i", data, off))
    off += 4 * n
    names = []
    if major >= 4:
        for _ in range(n):
            s, off = _cstr(data, off)
            names.append(s)
    if off != len(data):
        raise ValueError(f"rigid body {name!r}: read {off} of its {len(data)} bytes; the layout is not NatNet "
                         f"{major}.{minor}'s as read here")
    return BodyDef(name, body_id, markers, labels, names)


def parse_modeldef(payload: bytes, natnet: tuple[int, ...]) -> dict[str, BodyDef]:
    major, minor = natnet[0], natnet[1]
    if (major, minor) < (4, 1):
        raise ValueError(f"NatNet {major}.{minor}: data sets carry no size before 4.1, so this reader cannot skip them")
    (count,) = struct.unpack_from("<i", payload, 0)
    off, out = 4, {}
    for _ in range(count):
        kind, size = struct.unpack_from("<ii", payload, off)
        off += 8
        if kind == RIGID_BODY:
            try:
                body = parse_rigid_body(payload[off:off + size], natnet)
                out[body.name] = body
            except (ValueError, struct.error) as e:   # another group's asset this reader does not follow: skip it
                name = payload[off:off + size].split(b"\0", 1)[0].decode("utf-8", "replace")
                SKIPPED.append(f"{name}: {e}")
        off += size
    return out


def query(server: str = SERVER, port: int = COMMAND_PORT, timeout_s: float = 10.0) -> tuple[dict, dict[str, BodyDef]]:
    """Motive's server info and its rigid bodies' definitions, over one unicast command exchange."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 21)
    sock.bind(("", 0))
    sock.settimeout(0.5)
    info, bodies = None, None
    try:
        sock.sendto(packet(NAT_CONNECT, connect_payload()), (server, port))
        deadline = time.monotonic() + timeout_s
        asked = False
        while time.monotonic() < deadline and bodies is None:
            try:
                data, _ = sock.recvfrom(1 << 20)
            except TimeoutError:
                continue
            (message_id,) = struct.unpack_from("<H", data, 0)
            if message_id == NAT_SERVERINFO and info is None:
                info = parse_server_info(data[4:])
            elif message_id == NAT_MODELDEF and info is not None:
                # Motive also sends model definitions laid out for other clients' NatNet versions (the relay's, with
                # no size per data set). One that does not read as ours is passed over, and asked for again.
                try:
                    bodies = parse_modeldef(data[4:], info["natnet"])
                except (ValueError, struct.error):
                    asked = False
            if info is not None and not asked:
                sock.sendto(packet(NAT_REQUEST_MODELDEF), (server, port))
                asked = True
    finally:
        try:
            sock.sendto(packet(NAT_DISCONNECT), (server, port))
        finally:
            sock.close()
    if info is None:
        raise ConnectionError(f"no answer from Motive at {server}:{port} in {timeout_s:g} s (NatNet streaming on?)")
    if bodies is None:
        raise ConnectionError(f"Motive answered ({info['application']}) but sent no model definitions in {timeout_s:g} s")
    return info, bodies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--server", default=SERVER)
    args = parser.parse_args()
    info, bodies = query(args.server)
    print(f"{info['application']} {'.'.join(map(str, info['version']))}, NatNet {'.'.join(map(str, info['natnet']))}: "
          f"{len(bodies)} rigid bodies defined")
    for name in OUR_BODIES:
        b = bodies.get(name)
        if b is None:
            print(f"  {name:14s} NOT DEFINED")
            continue
        d = sorted(np.linalg.norm(b.markers[i] - b.markers[j]) * 1e3
                   for i, j in itertools.combinations(range(len(b.markers)), 2))
        print(f"  {name:14s} id {b.id:3d}  {len(b.markers)} balls  distances " + " ".join(f"{x:.1f}" for x in d) + " mm")
        for k, m in enumerate(b.markers):
            label = b.marker_names[k] if b.marker_names else str(b.labels[k])
            print(f"      {label:12s} ({m[0] * 1e3:8.2f}, {m[1] * 1e3:8.2f}, {m[2] * 1e3:8.2f}) mm")


if __name__ == "__main__":
    main()
