"""Seeded single-head attention and codec tests on Hexagon. No model required."""

import json

import numpy as np
from image import M
from session_htp import HTP


def quantize(x, bits):
    if bits == 32:
        return x
    if bits == 16:
        return x.astype("f2").astype("f")
    limit = (1 << (bits - 1)) - 1
    scale = np.max(abs(x), axis=-1, keepdims=True) / np.float32(limit)
    scale[scale <= 1e-25] = 1
    return np.rint(x * (1 / scale)) * scale


def reference(data, pos, full, q, rel, bias, sink):
    count = pos + 1 if full else min(1024, pos + 1)
    rows = data[pos - count + 1 : pos + 1][::-1].astype("d")
    scores = (rows[:, 0] * q).sum(1) / np.sqrt(128)
    n = min(1024, count)
    scores[:n] += rel.astype("d") @ bias[:, :n]
    if full:
        scores *= 1 + 0.1 * np.log(max(1, (pos + 1) / 8192))
    prob = np.exp(scores - max(scores.max(), sink))
    return prob @ rows[:, 1] / (prob.sum() + np.exp(sink - max(scores.max(), sink)))


def compare(s, n, full, k, v, rollback=0):
    rng = np.random.default_rng(442 + n)
    x = rng.normal(size=(n, 2, 128)).astype("f")
    x[-4] = 0
    q = rng.normal(size=128).astype("f")
    rel = rng.normal(size=16).astype("f")
    bias = rng.normal(0, 0.1, size=(16, 1024)).astype("f")
    sink = 1.25
    t = n - 1 - rollback
    b = s.buf
    ctl = b[:128].view("i4")
    ctl[:6] = [n, k, v, full, t, 7]
    b[4096 : 4096 + 128 * 4].view("f")[:] = q
    b[4608 : 4608 + 17 * 4].view("f")[:] = [*rel, sink]
    b[8192 : 8192 + bias.nbytes].view("f")[:] = bias.ravel()
    b[M : M + x.nbytes] = x.ravel().view("u1")
    s.check()
    s.run(12, M + n * 1024)
    actual = b[768:1280].view("f").copy()
    y = b[M + x.nbytes : M + 2 * x.nbytes].view("f").reshape(x.shape)
    m = n if full else min(n, 1040)
    # Quantization can differ by one bin exactly at a half-way point.
    z = np.stack([quantize(x[:, 0], k), quantize(x[:, 1], v)], 1)
    err = abs(y[-m:] - z[-m:])
    for j, bits in enumerate((k, v)):
        delta = err[:, j]
        if bits >= 16:
            np.testing.assert_allclose(y[-m:, j], z[-m:, j], atol=6.11e-5, rtol=0)
        else:
            peak = abs(x[-m:, j]).max(-1, keepdims=True)
            step = peak / ((1 << (bits - 1)) - 1)
            if np.any(abs(y[-m:, j] - x[-m:, j]) > step * 0.5001 + 1e-6):
                raise ValueError((bits, delta.max(), y[-1, j, :5], z[-1, j, :5]))
    ref = reference(y, t, full, q, rel, bias, sink)
    original = reference(x, t, full, q, rel, bias, sink)
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=3e-6)
    scores = (y[t - 31 : t + 1, 0][::-1] * q).sum(1)
    hmx = b[1536:1664].view("f").copy()
    hvx = b[1792:1920].view("f").copy()
    np.testing.assert_allclose(hvx, scores, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hmx, scores, atol=0.02, rtol=0.002)
    used, write, read, attn, hmxt, hvxt = map(int, ctl[6:12])
    payload = (k + v) * 16 + 4 * ((k < 16) + (v < 16))
    return {
        "context": n,
        "full": full,
        "k": k,
        "v": v,
        "rollback": rollback,
        "bytes_per_visit": used,
        "write_us": write,
        "read_us": read,
        "attend_us": attn / 4,
        "read_MB_s": m * payload / max(1, read),
        "write_MB_s": n * payload / max(1, write),
        "codec_max_diff": float(err.max()),
        "kernel_max_diff": float(abs(actual - ref).max()),
        "attention_relative_l2": float(
            np.linalg.norm(actual - original) / np.linalg.norm(original)
        ),
        "hmx_qk_us": hmxt,
        "hvx_qk_us": hvxt,
        "hmx_max_diff": float(abs(hmx - scores).max()),
        "peak": s.peak,
    }


if __name__ == "__main__":
    with HTP(88) as s:
        for n in [1024, 2048, 4096, 8192]:
            for k, v in [(32, 32), (16, 16), (8, 8), (8, 4), (4, 8), (4, 4)]:
                for full, rollback in [(True, 0), (False, 0), (False, 16)]:
                    print(json.dumps(compare(s, n, full, k, v, rollback)), flush=True)
