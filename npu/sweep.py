"""Sequential full-model prefill and draft-depth validation on one CDSP."""

import argparse
import json
import time

from native_v81 import Native
from run import HTP, Ghost, Layout


def emit(**row):
    print(json.dumps(row), flush=True)


def depths():
    layout = Layout(256, "balanced", True, True)
    with HTP(layout.mib) as s:
        model = Ghost(s, layout=layout, resident=2200)
        for category, text in [
            ("fact", "The capital of France is"),
            ("code", "def fibonacci(n):\n    "),
            ("math", "The square root of 144 is"),
            (
                "translation",
                "Translate into French: The weather is nice today.\nFrench:",
            ),
        ]:
            prompt = model.tok.encode(text, add_special_tokens=False).ids
            baseline = None
            for depth in [*range(17), -1]:
                # Recreate the host checkpoint so early EOS cannot turn a trial into a cache hit.
                with Native(model) as fresh:
                    ids, stats = fresh.generate(
                        prompt, 18, 16 if depth < 0 else depth, adaptive=depth < 0
                    )
                if baseline is None:
                    baseline = ids
                attempts = stats["attempted"]
                emit(
                    category=category,
                    depth=depth,
                    tokens=len(ids),
                    match=baseline == ids,
                    acceptance=stats["accepted"] / attempts if attempts else None,
                    **stats,
                )


def prefill():
    layout = Layout(256, "balanced", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2200)
        text = "The ferry leaves the harbour in the morning and returns just before sunset. "
        ids = g.tok.encode(text * 12, add_special_tokens=False).ids[:128]
        for size in (8, 16, 32, 64, 128):
            # One logical chunk can take multiple passes through the 17-frame graph.
            g.pos = 0
            start = time.monotonic()
            for i in range(0, len(ids), size):
                for j in range(i, i + size, 17):
                    g.forward(ids[j : min(j + 17, i + size)])
            elapsed = time.monotonic() - start
            token, _ = g.head(127)
            emit(
                chunk=size,
                physical_max=min(size, 17),
                tokens=len(ids),
                seconds=elapsed,
                tps=len(ids) / elapsed,
                token=token,
                peak=s.peak,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=("prefill", "depths"))
    args = ap.parse_args()
    (prefill if args.suite == "prefill" else depths)()
