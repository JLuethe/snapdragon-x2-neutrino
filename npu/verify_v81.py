"""Full-model parity gates for the optional paths. Use an idle CDSP."""

import json

import numpy as np
from image import root
from native_v81 import Native
from run import HTP, Ghost, Layout


def record(name, ids, expected, stats):
    match = ids == expected
    print(json.dumps(dict(case=name, ids=ids, match=match, **stats)), flush=True)
    if not match:
        raise RuntimeError(name)


def validate():
    ref = np.load(root / "reference.npz")
    prompt = ref["prompt"].tolist()
    expected = ref["ids"][:5].tolist()
    layout = Layout(1024, "balanced", True, True)
    with HTP(layout.mib) as s:
        model = Ghost(s, layout=layout, resident=2100)
        with Native(model) as engine:
            for name, depth, tree in [
                ("ordinary", 0, False),
                ("linear", 2, False),
                ("siblings", 1, True),
            ]:
                ids, stats = engine.generate(prompt, 5, depth, tree=tree)
                record(name, ids, expected, stats)
            for j in range(2):
                ids, stats = engine.generate(prompt, 5, 2, prefix=3)
                record("checkpoint", ids, expected, stats)
                if j and stats["cached"] != 3:
                    raise RuntimeError("prefix miss")
        # Compare identical tasks in a fresh session. DMA is opt-in and self-tests
        # its banks before processing any matrix.
    with HTP(layout.mib) as s:
        model = Ghost(s, layout=layout, resident=2100, dma=True)
        with Native(model) as engine:
            ids, stats = engine.generate(prompt, 5, 2)
            record("dma", ids, expected, stats)


if __name__ == "__main__":
    validate()
