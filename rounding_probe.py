"""Change attention weight storage precision in isolation, keeping Python arithmetic."""

import json

import numpy as np

from parity import PacedGuard, Trace, prompts, root, route_metrics
from visit_probe import D, cpu


class Rounded(Trace):
    def linear(self, prefix, name, x):
        key = prefix + "attn." + name + "."
        if key not in self.cache:
            # Use the same decoder and correction cache as the reference.
            super().linear(prefix, name, x)
            self.cache[key] = self.cache[key].astype("f2").astype("f")
        return super().linear(prefix, name, x)


def metrics(ref, observed, expected, actual):
    rel = np.linalg.norm(ref - observed, axis=2) / np.maximum(
        1e-10, np.linalg.norm(ref, axis=2)
    )
    if not np.isfinite(rel).all():
        raise ValueError("nonfinite trace")
    routes = route_metrics(expected, actual)
    return {
        "exact": routes["exact"],
        "mean_l2": float(rel.mean()),
        "last_l2": float(rel[-1, -1]),
    }


def run(cases):
    guard = PacedGuard()
    m = Rounded(root, 3)
    for case in cases:
        with np.load(root / f"visit-v1/{case}.npz") as data:
            ids = data["ids"]
            np.testing.assert_array_equal(
                m.tokenizer.encode(prompts()[case][1], add_special_tokens=False).ids,
                ids,
            )
            m.history.clear()
            m.kv.clear()
            m.routes, m.states = [], []
            for token in ids:
                guard.check()
                m.step(int(token))
            guard.check()
            states, observed = cpu(ids, False)
            native = states[:, :, :D]
            original = data["states"][:, :, :D]
            rounded = np.stack(m.states).reshape(original.shape)
            routes = np.array(m.routes).reshape(observed.shape)
            expected = data["routes"]
            print(
                json.dumps(
                    {
                        "case": case,
                        "visits": len(ids) * 48,
                        "original_cpu": metrics(original, native, expected, observed),
                        "original_rounded": metrics(
                            original, rounded, expected, routes
                        ),
                        "rounded_cpu": metrics(rounded, native, routes, observed),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run([0, 8, 20, 40, 60])
