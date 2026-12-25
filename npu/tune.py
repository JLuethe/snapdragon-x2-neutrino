"""Compare each optional optimization and their combination on identical inputs."""

import argparse
import json

import numpy as np
from image import root
from run import HTP, Ghost, Layout
from selection import build_id


def compare(wide=False):
    identity = build_id()
    data = np.load(root / "reference.npz")
    ids = data["prompt"].tolist()
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2100)
        ref = None
        order = range(8 if wide else 4)
        for flags in [*order, *reversed(order)]:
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
                        "checked": True,
                        "build": identity,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--wide", action="store_true")
    compare(parser.parse_args().wide)
