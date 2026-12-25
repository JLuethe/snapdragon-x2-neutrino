"""Compare complete signed integer expert products against the expanded X2 file."""

import json
import os
from pathlib import Path

import numpy as np
from session_htp import HTP

root = Path(os.getenv("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))


class File:
    def __init__(self, fmt):
        path = root / f"neutrino-x2-{fmt}.x2"
        self.data = np.memmap(path, mode="r", dtype="u1")
        self.d = json.loads(self.data[12 : 4 << 20].tobytes().rstrip(b"\0"))["entries"]

    def __getitem__(self, k):
        off, _size, dtype, shape = self.d[k]
        return np.ndarray(shape, dtype, self.data, off)


if __name__ == "__main__":
    p = File("packed")
    q = File("int8")
    with HTP() as s:
        print(json.dumps({"open_ms": s.open_ms, "vtcm": s.vtcm}), flush=True)
        seen = set()
        for l in range(24):
            for proj, n in [("gu", 2304), ("dn", 1152)]:
                pre = f"L{l:02}.{proj}"
                for i, rate in enumerate(p[pre + ".rates"]):
                    r = int(rate)
                    if (proj, r) in seen:
                        continue
                    seen.add((proj, r))
                    k = pre + str(i)
                    w = p[k]
                    x = np.random.default_rng(r).integers(-127, 128, n, dtype="i1")
                    b = s.buf
                    b[:12].view("i4")[:] = [r, n, len(w)]
                    at = 16384
                    for item in [p["table.exp"], x, w]:
                        b[at : at + item.nbytes] = item.view("u1").reshape(-1)
                        at += item.nbytes
                    ref = q[k].astype("i4") @ x.astype("i4")
                    samples = []
                    for j in range(3):
                        s.check()
                        samples.append(s.run(1, at))
                        np.testing.assert_array_equal(
                            b[10240 : 10240 + n].view("i1"), q[k][-1]
                        )
                        np.testing.assert_array_equal(
                            b[128 : 128 + 4 * len(w)].view("i4"), ref
                        )
                    tile_time = s.run(11, at)
                    result = b[128:256].view("f4").copy()
                    err = float(
                        np.linalg.norm(result - ref[:32]) / np.linalg.norm(ref[:32])
                    )
                    if not err < 0.002:
                        raise ValueError((err, result[:4], ref[:4]))
                    print(
                        json.dumps(
                            {
                                "hmx_error": err,
                                "hmx_us": tile_time,
                                "key": k,
                                "rate": r,
                                "cols": n,
                                "rows": len(w),
                                "max_error": 0,
                                "dsp_wall_us": samples,
                                "peak": s.peak,
                            }
                        ),
                        flush=True,
                    )
