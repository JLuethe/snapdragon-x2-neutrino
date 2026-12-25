"""Offline, bounded-memory validation against the original server expert streams."""

import hashlib
import json
import struct

from convert import ThermalGuard, lookup, np, symbols
from native import root


def audit(path):
    guard = ThermalGuard()
    with path.open("rb") as f:
        magic, n = struct.unpack("<8sI", f.read(12))
        if magic != b"GHOSTX21" or n > 4194292:
            raise ValueError("bad header")
        directory = json.loads(f.read(n))
    if path.stat().st_size != directory["size"]:
        raise ValueError("bad size")
    buf = np.memmap(path, mode="r", dtype="u1")
    entries = directory["entries"]

    def view(k):
        offset, size, dtype, shape = entries[k]
        v = np.ndarray(shape, dtype, buf, offset)
        if offset % 128 or size != v.nbytes:
            raise ValueError(k)
        return v

    lut = view("table.exp")
    digest = hashlib.sha256()
    common = hashlib.sha256()
    count = 0
    names = set()
    from ghostdrake import inventory

    src = root / "neutrino-2-server.weights"
    with src.open("rb") as f:
        _, rows = inventory(f)
    wire = np.memmap(src, mode="r", dtype="u1")
    byname = {name: (o, z) for o, z, name in rows}
    for i in range(24):
        for col, key in enumerate(("gu", "dn")):
            guard.check()
            p = f"L{i:02}." + key
            rates = view(p + ".rates")
            cols = 1152 if col else 2304
            for j, rate in enumerate(rates):
                name = p + str(j)
                names.add(name)
                x = view(name)
                if not col:
                    x = x.reshape(1152, 2, -1).transpose(1, 0, 2).reshape(2304, -1)
                r = int(rate)
                stride = 2304 * cols * r // 32
                start, _size = byname[p + "::p_r" + str(r)]
                start += stride * np.count_nonzero(rates[:j] == r)
                original = wire[start : start + stride].reshape(2304, -1)
                if x.dtype == np.uint8:
                    if not np.array_equal(x, original):
                        raise ValueError(name)
                    decoded = lookup(symbols(x, r), lut)
                elif x.dtype == np.uint16:
                    if not np.array_equal(x, symbols(original, r)):
                        raise ValueError(name)
                    decoded = lookup(x, lut)
                else:
                    if not np.array_equal(x, lookup(symbols(original, r), lut)):
                        raise ValueError(name)
                    decoded = x
                digest.update(decoded)
                count += 1
    for key in sorted(set(entries) - names):
        common.update(view(key))
    return {
        "layout": path.stem,
        "projections": count,
        "decoded": digest.hexdigest(),
        "common": common.hexdigest(),
    }


if __name__ == "__main__":
    results = []
    for layout in ("int8", "packed", "index16"):
        rec = audit(root / f"neutrino-x2-{layout}.x2")
        print(json.dumps(rec), flush=True)
        results.append((rec["decoded"], rec["common"]))
    if len(set(results)) != 1:
        raise ValueError("converted files disagree")
