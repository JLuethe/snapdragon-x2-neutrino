"""Same-prompt upper-bound trial for a route-selected expanded expert cache."""

import json
import time

import numpy as np
from image import root
from resident import expand_hot
from run import HTP, Ghost, Layout

if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=1500)
        prompt = ref["prompt"].tolist()
        ids, cold, logits = g.generate(prompt, 3)
        start = time.monotonic()
        count = expand_hot(g, 48)
        if not count:
            raise RuntimeError("no expanded bank available")
        setup = time.monotonic() - start
        out, warm, actual = g.generate(prompt, 3)
        np.testing.assert_array_equal(logits, actual)
        if out != ids or out != ref["ids"][:3].tolist():
            raise RuntimeError("expanded expert mismatch")
        print(
            json.dumps(
                {"hot": count, "seconds": setup, "cold": cold, "warm": warm, "ids": out}
            )
        )
