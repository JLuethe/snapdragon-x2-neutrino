"""One prompt with and without an earlier unanswered query. Use the same batch cuts."""

import json

import numpy as np
from retrieval import checkpoints
from run import HTP, Ghost, Layout


def controls():
    for mode in ["fp16", "balanced", "int4"]:
        layout = Layout(2048, mode, False)
        with HTP(layout.mib) as session:
            g = Ghost(session, layout=layout, resident=1800)
            (expected,) = g.tok.encode(" Paris", add_special_tokens=False).ids
            for cumulative in [True, False]:
                ids = list(checkpoints(g.tok, 2048, cumulative=cumulative))[-1]
                g.pos = 0
                for cutoff in (1024, 2048):
                    while g.pos < cutoff:
                        g.forward(ids[g.pos : min(g.pos + 17, cutoff)])
                        g.visits.clear()
                        g.trace.clear()
                token, logits = g.head(2047)
                print(
                    json.dumps(
                        {
                            "kv": mode,
                            "cumulative": cumulative,
                            "token": token,
                            "expected": expected,
                            "rank": 1
                            + int(np.count_nonzero(logits > logits[expected])),
                            "peak": session.peak,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    controls()
