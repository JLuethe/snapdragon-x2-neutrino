"""Independently read back every HTP segment, restoring row order for HMX."""

import json
import struct

import numpy as np
from image import Image, key, root


def audit(filename=None):
    src = np.memmap(root / "neutrino-x2-packed.x2", mode="r", dtype="u1")
    entries = json.loads(src[12 : 4 << 20].tobytes().rstrip(b"\0"))["entries"]
    h = Image(filename)
    checks = tiles = experts = 0
    chunks = {}
    for name, (offset, n, typ, shape) in entries.items():
        if h.version == 2 and name == "table.vocab":
            continue
        if name in h.segments:
            raw = h[name]
            experts += int(name.startswith("L"))
        else:
            part = "global"
            short = name
            if name.startswith("side.layers."):
                _, _, part, short = name.split(".", 3)
            elif name.startswith("L"):
                part = str(int(name[1:3]))
                short = name[4:]
            seg = h[part]
            if part not in chunks:
                count = struct.unpack_from("<I", seg)[0]
                chunks[part] = {
                    k: (b, size)
                    for k, b, size in struct.iter_unpack(
                        "<III", seg[4 : 4 + count * 12]
                    )
                }
            b, size = chunks[part].pop(key(short))
            raw = seg[b : b + size]
            if typ == "<f2":
                rows, cols = shape
                raw = (
                    raw.reshape(rows // 32, cols // 32, 16, 32, 2, 2)
                    .transpose(0, 3, 1, 2, 4, 5)
                    .reshape(-1)
                )
                tiles += 1
        if not np.array_equal(raw, src[offset : offset + n]):
            raise ValueError(name)
        checks += 1
    if any(chunks.values()) or experts != 6144:
        raise ValueError("incomplete audit")
    print(
        json.dumps(
            {
                "version": h.version,
                "entries": checks,
                "hmx_matrices": tiles,
                "packed_experts": experts,
                "size": len(h.data),
            }
        )
    )


if __name__ == "__main__":
    audit()
