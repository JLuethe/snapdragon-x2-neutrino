"""Reorder a private audited HT1 image into dense/expert banks. Verify before rename."""

import os
import tempfile
from pathlib import Path

from audit_htp import audit
from directory import NAMES, START, encode
from image import Image, root


def convert():
    old = Image()
    if old.version != 1:
        raise ValueError("expected GHOSTHT1 input")
    dst = root / "neutrino-x2-resident.x2"
    segments = {}
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            f.seek(START)
            for name in NAMES:
                data = old[name]
                if name == "global":
                    data = remove_vocab_table(data)
                offset = (f.tell() + 127) & ~127
                f.seek(offset)
                f.write(memoryview(data))
                segments[name] = (offset, len(data))
            info = encode(segments, f.tell(), old.draft)
            f.seek(0)
            f.write(info)
        audit(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def remove_vocab_table(data):
    # Vocabulary rows are already expanded in head.tail and embed.tail.
    import struct

    import numpy as np
    from image import key

    count = struct.unpack_from("<I", data)[0]
    if count > 340:
        raise ValueError("global directory")
    hdr = list(struct.iter_unpack("<III", data[4 : 4 + count * 12]))
    [(off, n)] = [(o, s) for tag, o, s in hdr if tag == key("table.vocab")]
    if off < 4096 or off + n > len(data) or n % 128:
        raise ValueError("vocabulary table")
    out = np.concatenate([data[:off], data[off + n :]])
    out[:4096] = 0
    struct.pack_into("<I", out, 0, count - 1)
    j = 4
    for tag, o, s in hdr:
        if tag != key("table.vocab"):
            struct.pack_into("<III", out, j, tag, o - n if o > off else o, s)
            j += 12
    return out


if __name__ == "__main__":
    convert()
