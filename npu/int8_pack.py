"""Build an optional INT8 HMX sidecar without modifying the HTP image."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.getenv("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
TARGET = ROOT / "ghost-hmx-v1.bin"
MATRICES = (
    ("q", 3072, 2304),
    ("k", 1024, 2304),
    ("v", 1024, 2304),
    ("og", 3072, 2304),
    ("rel", 384, 2304),
    ("o", 2304, 3072),
)


def sections():
    for i in range(24):
        yield [(f"L{i:02}.attn.{name}", rows, n) for name, rows, n in MATRICES]
    yield [("head.t1", 32768, 2304), ("head.t2", 65536, 2304)]


def packed_size(rows, n):
    if n % 256 or rows % 32:
        raise ValueError("unaligned HMX matrix")
    return rows * (n + 4 + 4 * (n // 256))


def pack_rows(a):
    rows, n = a.shape
    packed_size(rows, n)
    if rows == 0 or not np.isfinite(a).all():
        raise ValueError("invalid source")
    x = a.astype("f")
    scale = np.max(abs(x), axis=1) / np.float32(127)
    scale[scale == 0] = 1
    q = np.clip(np.rint(x / scale[:, None]), -127, 127).astype("i1")
    sums = (
        q.reshape(rows // 32, 32, n // 256, 256).sum(-1, dtype="<i4").transpose(0, 2, 1)
    )
    w = q.reshape(rows // 32, 32, n // 4, 4).transpose(0, 2, 1, 3)
    tiles = np.concatenate(
        [
            scale.view("u1").reshape(-1, 128),
            sums.copy().view("u1").reshape(rows // 32, -1),
            w.copy().view("u1").reshape(rows // 32, -1),
        ],
        axis=1,
    )
    if np.any(abs(x - q * scale[:, None]) > 0.501 * scale[:, None]):
        raise ValueError("quantization exceeds rounding bound")
    return tiles


def convert():
    source = np.memmap(ROOT / "neutrino-x2-packed.x2", mode="r", dtype="u1")
    if source[:8].tobytes() != b"GHOSTX21":
        raise ValueError("expected packed image")
    entries = json.loads(source[12 : 4 << 20].tobytes().rstrip(b"\0"))["entries"]
    tmp = TARGET.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        for group in sections():
            for name, rows, n in group:
                off, size, typ, shape = entries[name]
                if (
                    tuple(shape) != (rows, n)
                    or np.dtype(typ) != np.float16
                    or size != rows * n * 2
                ):
                    raise ValueError(name)
                w = np.ndarray(shape, typ, source, off)
                for i in range(0, rows, 512):
                    stream.write(pack_rows(w[i : i + 512]))
    tmp.replace(TARGET)
    print(json.dumps({"bytes": TARGET.stat().st_size, "matrices": 146}))


def bind(g, flags):
    from session_htp import attach

    data = np.memmap(TARGET, mode="r", dtype="u1")
    sizes = [sum(packed_size(rows, n) for _, rows, n in group) for group in sections()]
    if sum(sizes) != len(data):
        raise ValueError("wrong sidecar size")
    offset = 0
    for i, size in enumerate(sizes):
        if flags & (16 if i == 24 else 8):
            bank = attach(g.s, (size + 4095) & ~4095)
            if bank is None:
                raise MemoryError(f"HMX mapping {i}")
            bank[:size] = data[offset : offset + size]
            g.ctl[1:3] = [g.bank_count, i]
            g.call(32, size)
            g.bank_count += 1
        offset += size


if __name__ == "__main__":
    convert()
