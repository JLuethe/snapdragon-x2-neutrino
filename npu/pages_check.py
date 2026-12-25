"""Cross-check real HTP2 short generation and incremental bank registration."""

import json
import os

import numpy as np
from image import root
from run import HTP, Ghost, Layout


def run():
    ref = np.load(root / "reference.npz")
    prompt = ref["prompt"].tolist()
    layout = Layout(131072, "int4", False, paged=True, global_mode="compact", recent=32)
    os.environ["GHOSTDRAKE_HTP_IMAGE"] = str(root / "neutrino-x2-resident.x2")
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout)
        for n in [4096, 16384, 32768, 65536, 131072]:
            g.grow(n)
            ids, stats, first = g.generate(prompt, 2)
            if n == 4096:
                original = first
            np.testing.assert_array_equal(first, original)
            if ids != ref["ids"][:2].tolist() or g.capacity != n:
                raise RuntimeError("page mismatch")
            print(json.dumps(dict(ids=ids, capacity=n, **stats)), flush=True)


if __name__ == "__main__":
    run()
