"""Causal, real-weight retrieval and thermal run. Output only aggregate metrics."""

import argparse
import json
import time

from retrieval import PROBES, checkpoints, next_cut
from run import HTP, Ghost, Layout


def emit(**row):
    print(json.dumps(row), flush=True)


def run(limit, mode, legacy=False, probe="lighthouse"):
    _, query, expected, _ = PROBES[probe]
    paged = limit > 8192
    layout = Layout(limit, mode, False, paged=paged)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=0 if paged else 2200)
        answer = g.tok.encode(expected, add_special_tokens=False).ids
        if len(answer) != 1:
            raise ValueError("expected a single retrieval token")
        qlen = len(g.tok.encode(query, add_special_tokens=False).ids)
        emit(
            probe=probe,
            legacy=legacy,
            context=limit,
            kv=mode,
            pinned=g.pinned,
            expected=answer[0],
        )
        start = time.monotonic()
        for ids in checkpoints(g.tok, limit, cumulative=legacy, probe=probe):
            while g.pos < len(ids):
                t = time.monotonic()
                end = g.pos + 17 if legacy else next_cut(g.pos, len(ids), qlen)
                batch = ids[g.pos : end]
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
            if not legacy and g.pos < limit:
                # Keep the first token of the last batch. Rewrite only the
                # question before extending to avoid injecting a false answer.
                keep = g.pos - qlen
                g.ctl[1] = keep
                g.call(13, 0)
                g.pos = keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--limit",
        type=int,
        choices=(1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072),
        default=8192,
    )
    ap.add_argument("--kv", default="balanced")
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--probe", choices=PROBES, default="lighthouse")
    args = ap.parse_args()
    try:
        run(args.limit, args.kv, args.legacy, args.probe)
    except ValueError as e:
        ap.error(str(e))
