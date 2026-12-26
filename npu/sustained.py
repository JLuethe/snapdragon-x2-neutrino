"""Measure greedy decoding and speculation on identical prompts without prefix reuse."""

import argparse
import json

from native_v81 import Native
from run import HTP, Ghost, Layout


def run(count):
    prompt = "Write a numbered list of 25 different animals and their habitats.\n1."
    layout = Layout(1024, "balanced", True, True)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2100, dma=True)
        ids = g.tok.encode(prompt, add_special_tokens=False).ids
        reference = None
        for depth, adaptive, tree in [
            (0, False, False),
            (2, False, False),
            (16, True, False),
            (1, False, True),
        ]:
            with Native(g) as engine:
                tokens, stats = engine.generate(
                    ids, count, depth, adaptive=adaptive, tree=tree
                )
            if reference is None:
                reference = tokens
            if len(tokens) < 2:
                raise ValueError("insufficient tokens")
            print(
                json.dumps(
                    dict(
                        depth=depth,
                        adaptive=adaptive,
                        tree=tree,
                        match=tokens == reference,
                        tokens=len(tokens),
                        decode_tps=(len(tokens) - 1)
                        / (stats["seconds"] - stats["ttft"]),
                        **stats,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=64)
    run(ap.parse_args().tokens)
