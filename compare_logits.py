"""Compare first-token distributions, requiring the original device capture."""

import json

import numpy as np

from evaluation_guard import PacedGuard
from native import Native, root


def compare(a, b):
    a, b = a.astype("d"), b.astype("d")
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError("invalid logits")
    p, q = [np.exp(x - np.logaddexp.reduce(x)) for x in (a, b)]
    return {
        "top1_match": bool(a.argmax() == b.argmax()),
        "top5_overlap": len(set(a.argsort()[-5:]) & set(b.argsort()[-5:])),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
        "total_variation": float(abs(p - q).sum() / 2),
    }


if __name__ == "__main__":
    saved = np.load(root / "reference.npz")
    npu = np.load(root / "npu-logits.npy")
    ref = saved["logits"][0]
    if not np.isclose(compare(npu, ref)["rmse"], 0.09919944):
        raise ValueError("unrecognized NPU capture")
    m = Native("int8", 6)
    try:
        m.guard = PacedGuard()
        cpu = m.head(m.forward(saved["prompt"])[-1])
        print(
            json.dumps(
                {
                    "cpu_npu": compare(cpu, npu),
                    "cpu_python": compare(cpu, ref),
                    "npu_python": compare(npu, ref),
                }
            )
        )
    finally:
        m.close()
