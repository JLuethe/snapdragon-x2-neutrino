"""Measure actual bytes copied for identical, independently reset prompts."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

os.environ["GHOSTDRAKE_LAB"] = "1"
from adaptive import PackedCache
from image import root
from run import HTP, Ghost, Layout


def bench():
    layout = Layout(128, "fp32", False)
    with np.load(root / "reference.npz") as ref:
        ids = ref["prompt"].tolist()
        expected = ref["ids"][:4].tolist()
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=1500, dma=True)
        if g.packed or len(g.dense) != 24:
            raise RuntimeError("expected dense-only residency")
        _, _, base = g.generate(ids, 4)
    with HTP(layout.mib) as s, ThreadPoolExecutor(max_workers=1) as executor:
        g = Ghost(s, layout=layout, resident=1500, dma=True)
        cache = PackedCache(g, executor=executor)
        for run in range(2):
            tokens = []
            for i in range(4):
                start = time.monotonic()
                before = cache.loaded
                policy = cache.policy
                counts = policy.selected, policy.hits, policy.predicted
                g.forward(ids if i == 0 else tokens[-1:], None if i else 0)
                token, logits = g.head(g.pos - 1)
                if not i:
                    np.testing.assert_array_equal(base, logits)
                tokens.append(token)
                if tokens != expected[: i + 1]:
                    raise ValueError("cache parity failure")
                print(
                    json.dumps(
                        {
                            "run": run,
                            "step": i,
                            "token": token,
                            "slots": policy.capacity,
                            "prefetched": cache.prefetched,
                            "used": cache.useful,
                            "selected": policy.selected - counts[0],
                            "hits": policy.hits - counts[1],
                            "predicted": policy.predicted - counts[2],
                            "expert_bytes": cache.loaded - before,
                            "seconds": time.monotonic() - start,
                            "peak": s.peak,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    bench()
