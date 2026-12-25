"""Storage and numerical trials. No candidate changes the inference image."""

import json

import numpy as np
from probe import File


def emit(**row):
    print(json.dumps(row), flush=True)


def quantize(x, bits, group, outlier=False):
    # Reserve a single exception per group, with a byte index and FP16 value.
    a = x.reshape(-1, group).copy()
    if outlier:
        idx = np.argmax(np.abs(a), axis=1)
        rows = np.arange(len(idx))
        peak = a[rows, idx].astype("f2")
        a[rows, idx] = 0
    limit = (1 << (bits - 1)) - 1
    scale = (np.max(np.abs(a), axis=1, keepdims=True) / limit).astype("f2").astype("f")
    scale[scale == 0] = 1
    q = np.clip(np.rint(a / scale), -limit, limit).astype("i1")
    if bits == 4:
        packed = (q[:, ::2] & 15) | ((q[:, 1::2] & 15) << 4)
        unpacked = np.stack([(packed & 15), ((packed >> 4) & 15)], axis=2).reshape(
            q.shape
        )
        q2 = ((unpacked ^ 8) - 8).astype("i1")
        np.testing.assert_array_equal(q, q2)
    y = q * scale
    if outlier:
        y[rows, idx] = peak
    return y.reshape(x.shape), a.size * bits // 8 + len(a) * (5 if outlier else 2)


def weights():
    source = File("packed")
    for table in ("table.exp", "table.vocab"):
        x = source[table]
        emit(
            table=table,
            minimum=int(x.min()),
            maximum=int(x.max()),
            unique=len(np.unique(x, axis=0)),
            bytes=x.nbytes,
        )
    for family, names, bits in [
        (
            "dense",
            [
                f"L{i:02}.attn.{part}"
                for i in range(24)
                for part in ("q", "k", "v", "og", "rel", "o")
            ],
            8,
        ),
        ("vocab", ["head.t1", "head.t2", "head.tail"], 4),
    ]:
        for group in (32, 64, 128):
            rng = np.random.default_rng(184)
            err = ref = 0.0
            size = base = rows = 0
            for name in names:
                w = source[name]
                # Evenly spaced rows sample every matrix and vocabulary tier.
                x = w[np.linspace(0, len(w) - 1, 128, dtype=int)].astype("f")
                if name == "head.tail":
                    x *= (
                        source["head.t3_al"][
                            np.linspace(0, len(w) - 1, 128, dtype=int), None
                        ]
                        / 32
                    )
                y, n = quantize(x, bits, group)
                inp = rng.normal(size=(x.shape[1], 8)).astype("f")
                z = np.einsum("ik,kj->ij", x, inp, dtype="d")
                err += float(
                    np.square(z - np.einsum("ik,kj->ij", y, inp, dtype="d")).sum()
                )
                ref += float(np.square(z).sum())
                base += w.nbytes
                size += n * len(w) // len(x)
                rows += len(x)
            emit(
                family=family,
                bits=bits,
                group=group,
                matrices=len(names),
                sampled_rows=rows,
                original_bytes=base,
                candidate_bytes=size,
                relative_l2=(err / ref) ** 0.5,
            )


def kv():
    rng = np.random.default_rng(285)
    x = rng.normal(size=(4096, 128)).astype("f")
    for heavy in (False, True):
        if heavy:
            x[np.arange(len(x)), rng.integers(128, size=len(x))] *= 16
        for group in [32, 64, 128]:
            for outlier in (False, True):
                y, size = quantize(x, 4, group, outlier)
                emit(
                    synthetic_outliers=heavy,
                    group=group,
                    exceptions=outlier,
                    bytes_per_head=size / len(x),
                    relative_l2=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
                )


if __name__ == "__main__":
    weights()
    kv()
