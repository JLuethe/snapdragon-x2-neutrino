"""Compare each optional optimization and their combination on identical inputs."""

import json

import numpy as np
from image import root
from run import HTP, Ghost, Layout


def compare():
    data = np.load(root / "reference.npz")
    ids = data["prompt"].tolist()
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2100)
        ref = None
        for flags in (0, 1, 2, 3, 3, 2, 1, 0):
            g.ctl[1] = flags
            g.call(28, 0)
            tokens, stats, first = g.generate(ids, 3)
            if tokens != data["ids"][:3].tolist():
                raise ValueError("token mismatch")
            if ref is None:
                ref = first
            np.testing.assert_array_equal(first, ref)
            print(
                json.dumps(
                    {
                        "tuning": flags,
                        "ids": tokens,
                        "visits": len(g.visits),
                        "attention_us": sum(v[8] for v in g.visits),
                        "expert_us": sum(v[10] for v in g.visits),
                        **stats,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    compare()
