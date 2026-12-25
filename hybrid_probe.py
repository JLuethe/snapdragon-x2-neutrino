"""Overlap speculative CPU lookahead with one-token Hexagon target verification."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evaluation_guard import PacedGuard
from session import Session, root


def predict(cpu, prefix):
    cpu.prefill(prefix)
    seed = int(cpu.m.head(cpu.taps[len(prefix) - 1]).argmax())
    return seed, cpu.propose(seed, 1)[0]


def trial(g, cpu, ids, count, parallel, executor):
    start = time.monotonic()
    g.forward(ids, 0)
    seed = g.head(len(ids) - 1)[0]
    first = time.monotonic()
    tokens = [seed]
    cpu.prefill(ids, False)
    guess = cpu.propose(seed, 1)[0]
    accepted = reused = attempts = 0
    prefix = list(ids)
    while len(tokens) < count and seed not in (200006, 200010):
        remaining = count - len(tokens)
        if remaining == 1:
            g.forward([seed])
            tokens.append(g.head(g.pos - 1)[0])
            break
        attempts += 1
        pending_prefix = prefix + [seed, guess]
        job = executor.submit(predict, cpu, pending_prefix) if parallel else None
        pos = g.pos
        g.forward([seed, guess])
        actual = g.head(pos)[0]
        tokens.append(actual)
        if actual == guess and actual not in (200006, 200010):
            accepted += 1
            prefix = pending_prefix
            seed = g.head(pos + 1)[0]
            tokens.append(seed)
        else:
            g.ctl[1] = pos + 1
            g.call(13, 0)
            g.pos = pos + 1
            prefix = prefix + [seed]
            seed = actual
        prediction = job.result() if job else predict(cpu, pending_prefix)
        if len(tokens) + 1 >= count or seed in (200006, 200010):
            continue
        if prefix == pending_prefix and prediction[0] == seed:
            reused += 1
            guess = prediction[1]
        else:
            cpu.prefill(prefix)
            guess = cpu.propose(seed, 1)[0]
    return tokens, {
        "parallel": parallel,
        "ttft": first - start,
        "seconds": time.monotonic() - start,
        "attempts": attempts,
        "accepted": accepted,
        "reused": reused,
    }


def run():
    sys.path.insert(0, str(Path(__file__).parent / "npu"))
    from run import HTP, Ghost, Layout
    from selection import build_id, select_flags

    flags = select_flags(
        list(map(json.loads, Path("results/v81-wide.jsonl").read_text().splitlines())),
        build_id(),
    )
    with np.load(root / "reference.npz") as fixture:
        ids = fixture["prompt"].tolist()
        expected = fixture["ids"].tolist()
    layout = Layout(128, "fp32", False)
    cpu = Session(threads=3, batch=8)
    cpu.m.guard = PacedGuard()
    try:
        with HTP(layout.mib) as s, ThreadPoolExecutor(max_workers=1) as executor:
            g = Ghost(s, layout=layout, resident=2100)
            g.ctl[1] = flags
            g.call(28, 0)
            for parallel in (False, True, True, False):
                tokens, stats = trial(g, cpu, ids, len(expected), parallel, executor)
                if tokens != expected:
                    raise RuntimeError("hybrid parity failure")
                print(
                    json.dumps(
                        {"ids": tokens, "tuning": flags, "peak": s.peak, **stats}
                    ),
                    flush=True,
                )
    finally:
        cpu.close()


if __name__ == "__main__":
    run()
