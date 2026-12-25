"""Run exact parity checks before interpreting serialized queue timings."""

import json

import numpy as np
from image import root
from run import HTP, Ghost, Layout
from session_htp import lib


def run():
    ref = np.load(root / "reference.npz")
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as session:
        model = Ghost(session, layout=layout, resident=2100)
        prompt = ref["prompt"].tolist()
        expected = ref["ids"][:3].tolist()
        ids, direct, baseline = model.generate(prompt, 3)
        if ids != expected:
            raise RuntimeError("direct reference mismatch")
        rc = lib.start_queue()
        if rc:
            raise RuntimeError(f"queue startup failed {rc:#x}")
        try:
            ids, queued, logits = model.generate(prompt, 3)
            np.testing.assert_array_equal(baseline, logits)
            if ids != expected:
                raise RuntimeError("queue reference mismatch")
        finally:
            closed = lib.stop_queue()
        if closed:
            raise RuntimeError(f"queue shutdown failed {closed:#x}")
        print(json.dumps({"ids": ids, "direct": direct, "queued": queued}))


if __name__ == "__main__":
    run()
