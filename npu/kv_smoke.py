"""Check short real generations at several arena capacities."""

import json

import numpy as np
from image import root
from rollback import RejectFirst
from run import HTP, Ghost, Layout

if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    for n, mode, depth in [
        (1024, "fp16", 0),
        (2048, "int4", 0),
        (4096, "balanced", 0),
        (8192, "fp16", 0),
        (8192, "compact", 2),
    ]:
        layout = Layout(n, mode, bool(depth))
        with HTP(layout.mib) as session:
            model = (RejectFirst if depth else Ghost)(session, layout=layout)
            ids, stats, _ = model.generate(
                ref["prompt"].tolist(), 5 if depth else 2, depth
            )
            match = ids == ref["ids"][: len(ids)].tolist()
            print(
                json.dumps(
                    dict(
                        ids=ids,
                        match=match,
                        arena_mib=layout.mib,
                        forced_rejection=bool(depth),
                        **stats,
                    )
                ),
                flush=True,
            )
            if (depth and not stats["rejected_rounds"]) or (
                mode == "fp16" and not match
            ):
                raise RuntimeError("KV smoke failure")

    # Two prompt batches cross both the 17-frame and 20-state boundaries.
    layout = Layout(8192, "balanced", True)
    with HTP(layout.mib) as session:
        model = RejectFirst(session, layout=layout)
        prompt = ref["prompt"].tolist() * 5
        baseline, plain, first = model.generate(prompt, 4)
        ids, stats, logits = model.generate(prompt, 4, 2)
        np.testing.assert_allclose(first, logits, atol=1e-5, rtol=1e-5)
        if ids != baseline or not stats["rejected_rounds"]:
            raise RuntimeError(f"multi-batch mismatch {ids} vs {baseline}")
        print(
            json.dumps(
                dict(
                    ids=ids,
                    plain_ids=baseline,
                    plain_seconds=plain["seconds"],
                    match=True,
                    forced_rejection=True,
                    arena_mib=layout.mib,
                    **stats,
                )
            ),
            flush=True,
        )
