"""Exercise an actual rejected suffix in the HTP target and draft caches."""

import json

import numpy as np
from image import root
from run import HTP, Ghost


class RejectFirst(Ghost):
    forced = False

    def propose(self, token, n):
        out = super().propose(token, n)
        if not self.forced:
            self.forced = True
            out[0] = 0
        return out


if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    with HTP(1760) as s:
        m = RejectFirst(s)
        out, stats, _ = m.generate(ref["prompt"].tolist(), 5, 2)
        if stats["rejected_rounds"] < 1 or out != ref["ids"][:5].tolist():
            raise RuntimeError(f"rollback mismatch {out}")
        print(json.dumps(dict(ids=out, forced_rejection=True, **stats)))
