"""Paired staged and resident comparison. All times in microseconds unless indicated."""

import json
import time

import numpy as np
from image import root
from run import HTP, Ghost, Layout

FIELDS = [
    "position",
    "batch",
    "visit",
    "layer",
    "dense_bytes",
    "expert_bytes",
    "selected",
    "dense_invalidate",
    "attention",
    "expert_invalidate",
    "experts",
    "host_interval",
    "attention_cycles",
    "expert_cycles",
]


def emit(**row):
    print(json.dumps(row), flush=True)


def compare():
    ref = np.load(root / "reference.npz")
    layout = Layout(128, "fp32", False)
    baseline = None
    for budget in (0, 2200):
        with HTP(layout.mib) as s:
            start = time.perf_counter()
            g = Ghost(s, layout=layout, resident=budget)
            setup = time.perf_counter() - start
            ids, stats, logits = g.generate(ref["prompt"].tolist(), 3)
            if ids != ref["ids"][:3].tolist():
                raise ValueError(ids)
            if baseline is None:
                baseline = logits
            np.testing.assert_array_equal(baseline, logits)
            for visit in g.visits:
                emit(**dict(zip(FIELDS, visit, strict=True)), budget=budget)
            by_op = stats["profile"]
            rpc = sum(r["rpc_us"] for r in by_op.values())
            dsp = sum(r["dsp_us"] for r in by_op.values())
            emit(
                budget=budget,
                ids=ids,
                setup_s=setup,
                dsp_us=dsp,
                rpc_extra_us=rpc - dsp,
                host_us=stats["seconds"] * 1e6 - rpc,
                **stats,
            )


if __name__ == "__main__":
    compare()
