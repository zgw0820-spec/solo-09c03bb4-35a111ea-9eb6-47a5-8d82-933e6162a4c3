"""Narrowband gradient-message wire format and budget packing.

Wire layout (all little-endian)
-------------------------------
Header, 8 bytes::

    offset  size  field
    0       1     format version (1)
    1       1     side code (0=A, 1=B)
    2       2     step / round index (uint16, 0-based)
    4       2     entry count k (uint16)
    6       1     flags (reserved, 0)
    7       1     reserved (0)

Then ``k`` entries of 6 bytes each::

    0       2     coordinate index (uint16, ``idx = feature*2 + target``)
    2       4     gradient value (float32)

Thus a message with k coordinates costs ``8 + 6*k`` bytes, and the caller's
byte cap counts *both* the coordinate index bytes and the value bytes (plus
the header).  Packing fills as many whole entries as the cap allows; leftover
coordinates stay in the worker's pending queue.

Selection priority is deterministic: largest absolute pending value first,
ties broken by ascending coordinate index.  This is a top-k compression
policy that keeps the most important gradient mass and naturally rotates
backlogged coordinates into the message as their accumulated mass grows.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

import numpy as np

from . import config as C


class CapTooSmall(ValueError):
    """Raised when the byte cap cannot hold header + one coordinate pair."""


@dataclass(frozen=True)
class WireMessage:
    """One encoded gradient message (identical bytes on every retransmission)."""

    message_id: str
    side: str
    step: int
    pairs: tuple[tuple[int, float], ...]
    wire_bytes: int
    wire_hex: str
    sha256: str

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "side": self.side,
            "step": self.step,
            "entry_count": len(self.pairs),
            "header_bytes": C.HEADER_BYTES,
            "entry_bytes": C.ENTRY_BYTES,
            "index_bytes": C.INDEX_BYTES,
            "value_bytes": C.VALUE_BYTES,
            "bytes": self.wire_bytes,
            "wire_hex": self.wire_hex,
            "sha256": self.sha256,
            "pairs": [[int(i), float(v)] for i, v in self.pairs],
        }


def encode_wire(side: str, step: int, pairs: list[tuple[int, float]] | tuple) -> bytes:
    """Encode ``(coordinate_index, value)`` pairs into the binary envelope."""
    side = side.upper()
    if side not in C.SIDE_CODES:
        raise ValueError(f"unknown side {side!r}")
    if not (0 <= step <= 0xFFFF):
        raise ValueError(f"step {step} out of uint16 range")
    if len(pairs) > 0xFFFF:
        raise ValueError("too many entries for uint16 count")
    out = bytearray(
        struct.pack(
            C.HEADER_STRUCT,
            C.WIRE_VERSION,
            C.SIDE_CODES[side],
            int(step),
            len(pairs),
            0,
            0,
        )
    )
    for idx, value in pairs:
        if not (0 <= int(idx) <= 0xFFFF):
            raise ValueError(f"coordinate index {idx} out of uint16 range")
        # The narrowband link carries float32 values.
        out += struct.pack("<Hf", int(idx), np.float32(value))
    return bytes(out)


def decode_wire(data: bytes) -> tuple[str, int, list[tuple[int, float]]]:
    """Decode a binary envelope; used by self-tests and the reference parser."""
    if len(data) < C.HEADER_BYTES:
        raise ValueError("message shorter than header")
    version, side_code, step, count, _flags, _reserved = struct.unpack_from(
        C.HEADER_STRUCT, data, 0
    )
    if version != C.WIRE_VERSION:
        raise ValueError(f"unsupported wire version {version}")
    if len(data) != C.HEADER_BYTES + count * C.ENTRY_BYTES:
        raise ValueError("message length does not match entry count")
    pairs: list[tuple[int, float]] = []
    offset = C.HEADER_BYTES
    for _ in range(count):
        idx, value = struct.unpack_from("<Hf", data, offset)
        pairs.append((int(idx), float(value)))
        offset += C.ENTRY_BYTES
    return C.SIDE_NAMES[side_code], int(step), pairs


def max_entries_for_cap(max_bytes: int) -> int:
    """How many full coordinate pairs fit under ``max_bytes``."""
    if max_bytes < C.MIN_MAX_BYTES_API:
        raise CapTooSmall(
            f"max_bytes={max_bytes} is below minimum {C.MIN_MAX_BYTES_API} "
            f"(header {C.HEADER_BYTES} + one entry {C.ENTRY_BYTES})"
        )
    return (int(max_bytes) - C.HEADER_BYTES) // C.ENTRY_BYTES


def select_coordinates(pending: np.ndarray, k_max: int) -> list[int]:
    """Deterministic top-``k_max`` coordinate selection.

    Priority: descending ``|pending|``; ties broken by ascending index.
    Only non-zero coordinates are candidates.
    """
    nonzero = np.nonzero(pending != 0)[0]
    if nonzero.size == 0:
        return []
    order = sorted(
        (int(i) for i in nonzero),
        key=lambda i: (-abs(float(pending[i])), i),
    )
    return order[: max(0, k_max)]


def pack_message(
    pending: np.ndarray,
    max_bytes: int,
    side: str,
    step: int,
    message_id: str | None = None,
) -> WireMessage:
    """Pack the next budget-limited message from a worker's pending queue.

    The pending vector is expected to be float32 (the link precision).  The
    selected coordinate's *full* accumulated value is encoded; coordinates
    not selected remain in the queue.
    """
    k_max = max_entries_for_cap(max_bytes)
    chosen = select_coordinates(pending, k_max)
    pairs = [(i, float(np.float32(pending[i]))) for i in chosen]
    raw = encode_wire(side, step, pairs)
    if len(raw) > int(max_bytes):
        # Defensive: should never happen because k_max is derived from the cap.
        raise RuntimeError(f"packed message {len(raw)} bytes exceeds cap {max_bytes}")
    mid = message_id or f"{side.upper()}-s{step}"
    return WireMessage(
        message_id=mid,
        side=side.upper(),
        step=int(step),
        pairs=tuple(pairs),
        wire_bytes=len(raw),
        wire_hex=raw.hex(),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def carryover_dict(pending: np.ndarray) -> dict:
    """JSON-serializable description of a worker's unsent gradient remainder."""
    idx = np.nonzero(pending != 0)[0]
    coords = [
        {"index": int(i), "value": float(np.float32(pending[i]))}
        for i in sorted(int(i) for i in idx)
    ]
    l1 = float(np.sum(np.abs(pending.astype(np.float64))))
    max_abs = float(np.max(np.abs(pending.astype(np.float64)))) if idx.size else 0.0
    return {
        "pending_coords": int(idx.size),
        "pending_wire_bytes": C.HEADER_BYTES + C.ENTRY_BYTES * int(idx.size),
        "pending_l1": l1,
        "pending_max_abs": max_abs,
        "coordinates": coords,
    }
