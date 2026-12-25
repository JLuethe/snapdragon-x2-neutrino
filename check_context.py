"""Independent FP32 KV reference for the cumulative X2 retrieval task."""

import argparse
import json
import time

from tokenizers import Tokenizer

from evaluation_guard import PacedGuard
from native import Native, root
from npu.retrieval import checkpoints


def probe(single_query=False):
    tok = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
    (expected,) = tok.encode(" Paris", add_special_tokens=False).ids
    m = Native("int8", threads=6)
    m.guard = PacedGuard()
    try:
        start = time.monotonic()
        for ids in checkpoints(tok, 2048, cumulative=not single_query):
            if single_query and len(ids) < 2048:
                continue
            while m.pos < len(ids):
                out = m.forward(ids[m.pos : m.pos + 8])
            logits = m.head(out[-1])
            print(
                json.dumps(
                    {
                        "length": m.pos,
                        "kv": "fp32",
                        "backend": "cpu",
                        "single_query": single_query,
                        "token": int(logits.argmax()),
                        "expected": expected,
                        "rank": 1 + int((logits > logits[expected]).sum()),
                        "seconds": time.monotonic() - start,
                        "peak": m.guard.peak,
                    }
                ),
                flush=True,
            )
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-query", action="store_true")
    probe(parser.parse_args().single_query)
