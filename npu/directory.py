"""Fixed-order Ghostdrake HTP v2 segment directory, little endian."""

import struct

NAMES = (
    tuple(
        f"L{i:02}.{k}{e}" for i in range(24) for k in ("gu", "dn") for e in range(128)
    )
    + tuple(map(str, range(24)))
    + ("embed.tail", "embed.q3_", "embed.q4_", "embed.t0_w", "tokenizer", "global")
)
HEADER = struct.Struct("<8sIIQ")
ENTRY = struct.Struct("<QI")
START = (HEADER.size + ENTRY.size * len(NAMES) + 4095) & ~4095


def encode(segments, size, draft):
    if set(segments) != set(NAMES):
        raise ValueError("incomplete segment table")
    return HEADER.pack(b"GHOSTHT2", len(NAMES), int(draft), size) + b"".join(
        ENTRY.pack(*segments[name]) for name in NAMES
    )


def decode(data):
    if len(data) < START:
        raise ValueError("truncated directory")
    magic, count, draft, size = HEADER.unpack_from(data)
    if magic != b"GHOSTHT2" or count != len(NAMES) or draft > 1 or size != len(data):
        raise ValueError("invalid HTP2 header")
    end = START
    segments = {}
    for i, name in enumerate(NAMES):
        off, n = ENTRY.unpack_from(data, HEADER.size + i * ENTRY.size)
        if off != (end + 127) & ~127 or not n or off + n > size:
            raise ValueError(name)
        segments[name] = (off, n)
        end = off + n
    if end != size:
        raise ValueError("trailing image data")
    return segments, bool(draft)
