"""Validate signed INT8 tiles against exact CPU integer products on a fresh CDSP."""

import json
import os

import numpy as np

os.environ["GHOSTDRAKE_HMX_TEST"] = "1"
from session_htp import HTP


def tile(session, x, w):
    if x.dtype != np.int8 or w.dtype != np.int8 or x.ndim != 2 or x.shape[0] != 64:
        raise ValueError("expected signed activation and weight tiles")
    k = x.shape[1]
    if k not in range(32, 257, 32) or w.shape != (32, k):
        raise ValueError("unsupported matrix shape")
    session.check()
    session.buf[:4].view("I")[0] = k
    session.buf[128 : 128 + x.size] = x.ravel().view("u1")
    session.buf[128 + x.size : 128 + x.size + w.size] = w.ravel().view("u1")
    us, _ = session.run(30, 128 + x.size + w.size)
    return session.buf[:8192].view("i4").reshape(64, 32).copy(), us


def run():
    rng = np.random.default_rng(12)
    with HTP() as session:
        for k in (32, 64, 128, 256, 1152, 2304):
            x = rng.integers(-128, 128, (64, k), dtype="i1")
            w = rng.integers(-128, 128, (32, k), dtype="i1")
            x[:3] = np.array([-128, 0, 127], dtype="i1")[:, None]
            w[:3] = np.array([-128, 0, 127], dtype="i1")[:, None]
            y = np.zeros((64, 32), dtype="i4")
            elapsed = 0
            for i in range(0, k, 256):
                sub, us = tile(session, x[:, i : i + 256], w[:, i : i + 256])
                y += sub
                elapsed += us
            ref = x.astype("i4") @ w.astype("i4").T
            print(
                json.dumps(
                    {
                        "k": k,
                        "exact": int((y == ref).sum()),
                        "max_error": int(abs(y - ref).max()),
                        "us": elapsed,
                        "peak": session.peak,
                    }
                ),
                flush=True,
            )
            np.testing.assert_array_equal(y, ref)


if __name__ == "__main__":
    run()
