"""Build a private HTP image from the previously audited packed X2 layout."""

import json
import os
import struct
from pathlib import Path

import numpy as np

root = Path(os.getenv("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
path = root / "neutrino-x2-htp.x2"
M = 1 << 20


def key(name):
    v = 2166136261
    for b in name.encode():
        v = ((v ^ b) * 16777619) & 0xFFFFFFFF
    return v


def pack(a):
    return a.reshape(-1, 32, a.shape[1] // 32, 16, 2).transpose(0, 2, 3, 1, 4).copy()


def convert():
    src = np.memmap(root / "neutrino-x2-packed.x2", mode="r", dtype="u1")
    assert src[:8].tobytes() == b"GHOSTX21"
    meta = json.loads(src[12 : 4 * M].tobytes().rstrip(b"\0"))
    assert meta["size"] == len(src)
    entries = meta["entries"]
    tmp = path.with_suffix(".x2.tmp")
    segments = {}
    with tmp.open("wb") as f:
        f.seek(M)

        def write(name, data):
            off = (f.tell() + 127) & ~127
            f.seek(off)
            f.write(memoryview(data).cast("B"))
            segments[name] = [off, data.nbytes]

        def get(name):
            off, size, typ, shape = entries[name]
            a = np.ndarray(shape, typ, src, off)
            if a.nbytes != size:
                raise ValueError(name)
            return a

        def chunk(name, items):
            start = (f.tell() + 127) & ~127
            f.seek(start + 4096)
            hdr = []
            for k, v in items:
                a = get(v)
                if a.dtype == np.float16:
                    a = pack(a)
                    np.testing.assert_array_equal(
                        a.transpose(0, 3, 1, 2, 4).reshape(get(v).shape), get(v)
                    )
                pos = (f.tell() + 127) & ~127
                f.seek(pos)
                f.write(memoryview(a).cast("B"))
                hdr.append((key(k), pos - start, a.nbytes))
            if len(hdr) > 340 or len({x[0] for x in hdr}) != len(hdr):
                raise ValueError(name)
            end = f.tell()
            f.seek(start)
            f.write(struct.pack("<I", len(hdr)))
            f.write(np.array(hdr, "<u4").tobytes())
            f.seek(end)
            segments[name] = [start, end - start]

        rest = set(entries)
        for i in range(24):
            p = f"L{i:02}."
            for kind in ["gu", "dn"]:
                for j in range(128):
                    k = p + kind + str(j)
                    write(k, get(k))
                    rest.remove(k)
            pairs = []
            for prefix in [p, f"side.layers.{i}."]:
                for k in sorted(rest):
                    if k.startswith(prefix):
                        pairs.append((k[len(prefix) :], k))
                        rest.remove(k)
            chunk(str(i), pairs)
        for k in ["embed.tail", "embed.q3_", "embed.q4_", "embed.t0_w", "tokenizer"]:
            write(k, get(k))
            rest.remove(k)
        chunk("global", [(k, k) for k in sorted(rest)])
        end = f.tell()
        info = json.dumps(
            {"size": end, "segments": segments, "draft": "draft.fuse_ch_weight" in rest}
        ).encode()
        if len(info) > M - 12:
            raise ValueError("directory too large")
        f.seek(0)
        f.write(struct.pack("<8sI", b"GHOSTHT1", len(info)))
        f.write(info)
    os.replace(tmp, path)
    print(end, segments["global"], max(segments[str(i)][1] for i in range(24)))


class Image:
    def __init__(self, filename=None):
        from directory import START, decode

        self.data = np.memmap(
            filename or os.getenv("GHOSTDRAKE_HTP_IMAGE", path), mode="r", dtype="u1"
        )
        magic, n = struct.unpack("<8sI", self.data[:12])
        if magic == b"GHOSTHT2":
            self.version = 2
            self.start = START
            self.segments, self.draft = decode(self.data)
            return
        self.version = 1
        self.start = M
        if magic != b"GHOSTHT1" or n > M - 12:
            raise ValueError("bad HTP file")
        meta = json.loads(self.data[12 : 12 + n].tobytes())
        if meta["size"] != len(self.data):
            raise ValueError("truncated HTP file")
        self.segments = meta["segments"]
        self.draft = meta["draft"]

    def __getitem__(self, name):
        off, n = self.segments[name]
        if off % 128 or off < self.start or n <= 0 or off + n > len(self.data):
            raise ValueError(name)
        return self.data[off : off + n]


if __name__ == "__main__":
    convert()
