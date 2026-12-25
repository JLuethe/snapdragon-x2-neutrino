"""Ablate expert selection drift on the same CPU inputs and weights."""

import json

import numpy as np

from visit_probe import D, PacedGuard, cpu, root, route_metrics


def run(cases):
    guard = PacedGuard()
    for case in cases:
        with np.load(root / f"visit-v1/{case}.npz") as data:
            expected = data["routes"]
            ref = data["states"][:, :, :D].astype("d")
            norm = np.linalg.norm(ref, axis=-1)
            for approx in (False, True):
                errors = []
                for fixed in (None, expected):
                    guard.check()
                    states, ids = cpu(data["ids"], approx, fixed)
                    metrics = route_metrics(expected, ids)
                    if fixed is not None:
                        np.testing.assert_array_equal(expected, ids)
                    else:
                        matches = metrics["exact"]
                    error = np.linalg.norm(
                        states[:, :, :D] - ref, axis=-1
                    ) / np.maximum(norm, 1e-10)
                    if not np.isfinite(error).all():
                        raise ValueError("invalid hidden states")
                    errors.append(
                        {
                            "mean": float(error.mean()),
                            "peak": float(error.max()),
                            "last": float(error[-1, -1]),
                        }
                    )
                print(
                    json.dumps(
                        {
                            "case": case,
                            "approx": approx,
                            "exact_sets": matches,
                            "visits": int(norm.size),
                            "ordinary": errors[0],
                            "fixed": errors[1],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run([0, 8, 20, 40, 60])
