"""Check native projections against explicit decoding of real Mac expert rows."""

import argparse
from pathlib import Path

from decode import Model, ThermalGuard, np, reference
from layout import server_order


def verify(model, guard):
    rng = np.random.default_rng(51)
    peak = 0.0
    tested = 0
    for layer in range(24):
        prefix = f"L{layer:02}."
        meta = model.t[prefix + "moe.meta"]
        for col, key in enumerate(("gu", "dn")):
            guard.check()
            cols = 1152 if col else 2304
            rates, ids = np.unique(meta[:, col], return_index=True)
            x = rng.standard_normal((len(ids), cols), dtype="f")
            actual = model.experts(prefix, key, ids, x)
            data = model.t[prefix + "moe." + key + "_pay"]
            for r, i, v, y in zip(rates, ids, x, actual):
                start = int(meta[i, col + 2])
                n = cols * int(r)
                # Sample the first 32 rows of one expert at each rate.
                raw = server_order(data[start : start + n].tobytes(), 32, cols, int(r))
                block = np.frombuffer(raw, "u1").reshape(32, -1)
                weights = reference(block, int(r), model.tables["exp"])
                alpha = model.t[prefix + "moe." + key + "_al"][i, :32]
                expected = (weights @ v) * alpha
                np.testing.assert_allclose(y[:32], expected, rtol=2e-5, atol=2e-5)
                peak = max(peak, float(np.max(np.abs(expected - y[:32]))))
                tested += 32
    print(f"{tested} rows passed across 24 layers. Max absolute difference {peak:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path.home() / "local-ai/neutrino-x2"
    )
    args = parser.parse_args()
    verify(Model(args.root, 4), ThermalGuard())
