"""Exercise all loop correction matrices and seven teacher-forced predictions."""

import json

import numpy as np

from decode import Model
from evaluation_guard import PacedGuard
from native import Native, root


def check(layout, model, reference):
    engine = Native(layout, 3)
    try:
        engine.guard = PacedGuard()
        image = np.memmap(engine.path, mode="r", dtype="u1")
        entries = json.loads(image[12 : 4 << 20].tobytes().rstrip(b"\0"))["entries"]
        checked = 0
        for layer in range(6, 18):
            for proj, kind in (("q", ".attn_in"), ("o", ".o_in")):
                name = f"L{layer:02}.attn.{proj}.eora_B"
                offset, _, dtype, shape = entries[name]
                actual = np.ndarray(shape, dtype, image, offset)
                expected = model.rotate(model.t[name].astype("f"), name[:4], kind)
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
                checked += 1
        ids = reference["ids"]
        taps = engine.forward(reference["prompt"])[-1]
        out = [engine.head(taps)]
        for token in ids[:-1]:
            out.append(engine.head(engine.forward([token])[0]))
        np.testing.assert_array_equal(np.argmax(out, axis=1), ids)
        rmse = float(np.sqrt(np.mean((np.stack(out) - reference["logits"]) ** 2)))
        if not 0 <= rmse < 0.002:
            raise ValueError(f"reference RMSE {rmse}")
        print(
            json.dumps(
                {
                    "layout": layout,
                    "matrices": checked,
                    "matched": len(ids),
                    "rmse": rmse,
                }
            ),
            flush=True,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    m = Model(root, 1)
    with np.load(root / "reference.npz") as ref:
        for name in ("int8", "packed", "index16"):
            check(name, m, ref)
