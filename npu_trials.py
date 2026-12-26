"""Compare an opt-in DSP kernel with saved Python and CPU first-token logits."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from parity import compare, prompts, root, route_metrics


def run(flags, cases, dma):
    os.environ["GHOSTDRAKE_LAB"] = "1"
    sys.path.insert(0, str(Path(__file__).parent / "npu"))
    from run import HTP, Ghost, Layout

    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as session:
        g = Ghost(
            session, layout=layout, resident=1050 if flags & 24 else 2100, dma=dma
        )
        if flags & 24:
            from int8_pack import bind

            bind(g, flags)
        g.ctl[1] = flags
        g.call(31, 0)
        for case in cases:
            category, text = prompts()[case]
            with np.load(root / "parity-eora" / f"{case:03}.npz") as ref:
                ids = g.tok.encode(text, add_special_tokens=False).ids
                np.testing.assert_array_equal(ids, ref["ids"])
                routes = []
                g.route_probe = routes.append
                g.visits.clear()
                g.trace.clear()
                start = time.monotonic()
                g.forward(ids, 0)
                token, logits = g.head(len(ids) - 1)
                if not np.isfinite(logits).all():
                    raise ValueError("non-finite logits")
                metrics = route_metrics(ref["routes"], np.stack(routes, axis=1))
                metrics.pop("per_visit")
                print(
                    json.dumps(
                        {
                            "case": case,
                            "category": category,
                            "flags": flags,
                            "dma": dma,
                            "token": int(token),
                            "seconds": time.monotonic() - start,
                            "npu_python": compare(logits, ref["reference"]),
                            "npu_cpu": compare(logits, ref["cpu"]),
                            "routing": metrics,
                            "peak": session.peak,
                            "expert_us": sum(v[10] for v in g.visits),
                            "attention_us": sum(v[8] for v in g.visits),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("flags", type=int)
    ap.add_argument("cases", nargs="*", type=int, choices=range(100))
    ap.add_argument("--dma", action="store_true")
    args = ap.parse_args()
    run(args.flags, args.cases or range(100), args.dma)
