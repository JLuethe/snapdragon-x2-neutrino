"""ABBA comparison of host staging with a single native runtime and no banks."""

import json

import numpy as np
from image import root
from native_v81 import Native
from run import HTP, Ghost, Layout

if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as session:
        model = Ghost(session, layout=layout)
        for overlap in (False, True, True, False):
            with Native(model) as engine:
                ids, stats = engine.generate(ref["prompt"].tolist(), 3, overlap=overlap)
            if stats["cached"] or ids != ref["ids"][:3].tolist():
                raise RuntimeError("overlap parity failure")
            print(json.dumps({"overlap": overlap, "ids": ids, **stats}), flush=True)
