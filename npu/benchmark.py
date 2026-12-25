"""Fixed reference exercise. Requires reference.npz and the draft HTP image."""

import json
import time

import numpy as np
from image import root
from run import HTP, Ghost


def emit(**kw):
    print(json.dumps(kw), flush=True)


if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    ids = ref["prompt"].tolist()
    expected = ref["ids"].tolist()
    with HTP(1760) as s:
        start = time.perf_counter()
        m = Ghost(s)
        emit(
            load_s=time.perf_counter() - start,
            open_ms=s.open_ms,
            vtcm=s.vtcm,
            arena_mib=1760,
        )
        for depth in [0, 2]:
            out, stats, logits = m.generate(ids, len(expected), depth)
            target = ref["logits"][0]
            emit(
                ids=out,
                match=out == expected,
                rmse=float(np.sqrt(np.mean((logits - target) ** 2))),
                top5=logits.argsort()[-5:][::-1].tolist(),
                **stats,
            )
            if out != expected or not np.isfinite(logits).all():
                raise ValueError("HTP reference mismatch")
            if depth == 0:
                baseline = out
            if out != baseline:
                raise ValueError("speculation changed greedy output")
