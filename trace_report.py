"""Summarize the earliest measured drift in execution order, excluding tensor data."""

import argparse
import json
from pathlib import Path

import numpy as np

from parity import root, route_metrics
from visit_probe import FIELDS, WIDTH


def first_change(ref, actual, expected, observed, threshold=0.01):
    if ref.shape != actual.shape or ref.shape != (len(ref), 48, WIDTH):
        raise ValueError("bad visit trace")
    if expected.shape != (len(ref), 48, 8):
        raise ValueError("bad routing trace")
    routes = route_metrics(expected, observed)
    routes.pop("per_visit")
    bad = np.any(np.sort(expected, axis=2) != np.sort(observed, axis=2), axis=2)
    names = ("messages", "key", "value", "attention", "routing", "mlp", "hidden")
    mask = {"routing": bad}
    peaks = {}
    start = 0
    for name, n in FIELDS.items():
        x = ref[:, :, start : start + n].astype("d")
        y = actual[:, :, start : start + n].astype("d")
        start += n
        delta = np.linalg.norm(x - y, axis=2) / np.maximum(
            np.linalg.norm(x, axis=2), 1e-10
        )
        if not np.isfinite(delta).all():
            raise ValueError("non-finite trace")
        mask[name] = delta > threshold
        peaks[name] = float(delta.max())
    # A batched forward processes all tokens at a visit before the next visit.
    first = {}
    for name in names:
        hits = np.argwhere(mask[name].T)
        if len(hits):
            first[name] = hits[0].tolist()
    return {
        "threshold": threshold,
        "first": min(first, key=first.get, default=None),
        "visit_token": first,
        "max_relative_l2": peaks,
        "routes": routes,
    }


def report(folder, rows):
    for r in rows:
        if r["npu_python"]["top1_match"]:
            continue
        case = r["case"]
        with (
            np.load(folder / f"{case}.npz") as a,
            np.load(folder / f"device-{case}.npz") as b,
        ):
            np.testing.assert_array_equal(a["ids"], b["ids"])
            np.testing.assert_array_equal(b["routes"], r["routes"])
            yield {
                "case": case,
                "category": r["category"],
                **first_change(a["states"], b["states"], a["routes"], b["routes"]),
            }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parity", type=Path)
    args = ap.parse_args()
    for result in report(
        root / "visit-v1", map(json.loads, args.parity.read_text().splitlines())
    ):
        print(json.dumps(result), flush=True)
