"""Causal, real-weight retrieval and thermal run. Output only aggregate metrics."""

import argparse
import json
import time

from run import HTP, Ghost, Layout


def checkpoints(tok, limit):
    prefix = tok.encode(
        "The lighthouse access word is Paris. Remember the lighthouse access word.\n",
        add_special_tokens=False,
    ).ids
    query = tok.encode("\nThe lighthouse access word is", add_special_tokens=False).ids
    filler = tok.encode(
        "At dusk, the fishing boats returned to the harbour. The tide was rising. A keeper checked the lantern and wrote the weather report.\n",
        add_special_tokens=False,
    ).ids
    ids = prefix.copy()
    for n in [1024, 2048, 4096, 8192]:
        if n > limit:
            break
        need = n - len(ids) - len(query)
        ids.extend((filler * (1 + need // len(filler)))[:need])
        ids.extend(query)
        assert len(ids) == n
        yield ids.copy()


def emit(**row):
    print(json.dumps(row), flush=True)


def run(limit, mode):
    layout = Layout(limit, mode, False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2200)
        answer = g.tok.encode(" Paris", add_special_tokens=False).ids
        if len(answer) != 1:
            raise ValueError("expected a single retrieval token")
        emit(context=limit, kv=mode, pinned=g.pinned, expected=answer[0])
        start = time.monotonic()
        for ids in checkpoints(g.tok, limit):
            while g.pos < len(ids):
                t = time.monotonic()
                batch = ids[g.pos : g.pos + 17]
                g.forward(batch)
                elapsed = time.monotonic() - start
                emit(
                    tokens=g.pos,
                    seconds=elapsed,
                    chunk=len(batch),
                    chunk_s=time.monotonic() - t,
                    tps=g.pos / elapsed,
                    peak=s.peak,
                    temperature=max(int(p.read_text()) for p in s.sensors) / 1000,
                )
                g.visits.clear()
                g.trace.clear()
            token, logits = g.head(g.pos - 1)
            emit(
                length=g.pos,
                token=token,
                match=token == answer[0],
                rank=1 + int((logits > logits[answer[0]]).sum()),
                seconds=time.monotonic() - start,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, choices=(1024, 2048, 4096, 8192), default=8192)
    ap.add_argument("--kv", default="balanced")
    args = ap.parse_args()
    run(args.limit, args.kv)
