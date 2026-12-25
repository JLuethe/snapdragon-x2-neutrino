"""Analyze every token and visit of a short probe without recording prompt text."""

import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

from parity import PacedGuard, Trace, prompts, root, route_metrics

D = 2304
FIELDS = {
    "hidden": D,
    "key": 1024,
    "value": 1024,
    "attention": D,
    "mlp": D,
    "messages": 4 * D,
}
WIDTH = sum(FIELDS.values())


def divergence(ref, actual, threshold=0.01):
    if ref.shape != actual.shape or ref.ndim != 3 or ref.shape[1:] != (48, WIDTH):
        raise ValueError("invalid trace shape")
    if not np.isfinite(ref).all() or not np.isfinite(actual).all():
        raise ValueError("nonfinite trace")
    report = {}
    start = 0
    for field, n in FIELDS.items():
        x = ref[:, :, start : start + n].astype("d")
        y = actual[:, :, start : start + n].astype("d")
        start += n
        err = np.linalg.norm(x - y, axis=2) / np.maximum(
            np.linalg.norm(x, axis=2), 1e-10
        )
        hit = np.argwhere(err > threshold)
        report[field] = {
            "first_token_visit": hit[0].tolist() if len(hit) else None,
            "max_relative_l2": float(err.max()),
            "per_visit_max": err.max(0).tolist(),
        }
    return report


class Detailed(Trace):
    def layer(self, i, visit, cur, blocks, messages=None):
        y = super().layer(i, visit, cur, blocks, messages)
        self.snapshots.append(
            np.concatenate(
                [
                    y,
                    *[
                        self.history[visit, k][0]
                        for k in ("k", "v", "attention", "mlp")
                    ],
                    np.zeros(4 * D, "f") if messages is None else messages.ravel(),
                ]
            )
        )
        return y


def cpu(ids, approx, fixed=None):
    lib = ct.CDLL(str(Path(__file__).with_name("trace_engine.so")))
    p = ct.c_void_p
    lib.create.argtypes = [ct.c_char_p, ct.c_int, ct.c_int]
    lib.create.restype = p
    lib.capture_visits.argtypes = [p, p, ct.c_int, p, p, p, p]
    lib.destroy.argtypes = [p]
    lib.destroy.restype = None
    ids = np.ascontiguousarray(ids, dtype="i4")
    if ids.ndim != 1 or not 1 <= len(ids) <= 64 or ids.min() < 0 or ids.max() >= 200058:
        raise ValueError("invalid token batch")
    if fixed is not None:
        fixed = np.ascontiguousarray(fixed, dtype="i4")
        if fixed.shape != (len(ids), 48, 8):
            raise ValueError("invalid fixed routes")
    states = np.empty((len(ids), 48, WIDTH), "f")
    routes = np.empty((len(ids), 48, 8), "i4")
    taps = np.empty((len(ids), 4, D), "f")
    engine = lib.create(bytes(root / "neutrino-x2-int8.x2"), 3, approx)
    if not engine:
        raise RuntimeError("engine creation failed")
    try:
        if lib.capture_visits(
            engine,
            ids.ctypes.data,
            len(ids),
            states.ctypes.data,
            routes.ctypes.data,
            taps.ctypes.data,
            None if fixed is None else fixed.ctypes.data,
        ):
            raise RuntimeError("capture failed")
        return states, routes
    finally:
        lib.destroy(engine)


def compare_states(case, backend, ref, expected, actual, ids):
    print(
        json.dumps(
            {
                "case": case,
                "backend": backend,
                "threshold": 0.01,
                "states": divergence(ref, actual),
                "routes": route_metrics(expected, ids),
            }
        ),
        flush=True,
    )


def reference(folder, cases):
    guard = PacedGuard()
    model = Detailed(root, 3)
    for case in cases:
        ids = model.tokenizer.encode(prompts()[case][1], add_special_tokens=False).ids
        model.routes, model.states, model.snapshots = [], [], []
        model.kv.clear()
        model.history.clear()
        for token in ids:
            guard.check()
            model.step(token)
        ref = np.stack(model.snapshots).reshape(len(ids), 48, WIDTH)
        routes = np.array(model.routes).reshape(len(ids), 48, 8)
        for approx in (False, True):
            guard.check()
            actual, observed = cpu(ids, approx)
            compare_states(
                case, "cpu_sdot" if approx else "cpu", ref, routes, actual, observed
            )
        tmp = folder / f"{case}.tmp.npz"
        np.savez(tmp, ids=ids, states=ref, routes=routes)
        tmp.replace(folder / f"{case}.npz")


def device(folder, cases):
    sys.path.insert(0, str(Path(__file__).parent / "npu"))
    from run import HTP, Ghost, Layout

    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=2100)
        for case in cases:
            with np.load(folder / f"{case}.npz") as row:
                states, routes = [], []
                g.route_probe = routes.append
                g.state_probe = states.append
                ids = row["ids"].tolist()
                np.testing.assert_array_equal(
                    ids, g.tok.encode(prompts()[case][1], add_special_tokens=False).ids
                )
                g.forward(ids, 0)
                _, traced = g.head(len(ids) - 1)
                compare_states(
                    case,
                    "htp",
                    row["states"],
                    row["routes"],
                    np.stack(states, axis=1),
                    np.stack(routes, axis=1),
                )
                g.state_probe = g.route_probe = None
                g.forward(ids, 0)
                np.testing.assert_array_equal(g.head(len(ids) - 1)[1], traced)
                # Keep tensors private. Compare with the corrected native CPU
                # in another process to avoid interference with device timing.
                tmp = folder / f"device-{case}.tmp.npz"
                np.savez(
                    tmp,
                    ids=ids,
                    states=np.stack(states, axis=1),
                    routes=np.stack(routes, axis=1),
                    logits=traced,
                )
                tmp.replace(folder / f"device-{case}.npz")


def paired(folder, cases):
    guard = PacedGuard()
    for case in cases:
        with (
            np.load(folder / f"device-{case}.npz") as device_row,
            np.load(folder / f"{case}.npz") as ref,
        ):
            np.testing.assert_array_equal(device_row["ids"], ref["ids"])
            for quantized in (False, True):
                guard.check()
                states, routes = cpu(ref["ids"], quantized)
                compare_states(
                    case,
                    "htp_vs_sdot" if quantized else "htp_vs_cpu",
                    states,
                    routes,
                    device_row["states"],
                    device_row["routes"],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "device", "paired"])
    parser.add_argument("cases", type=int, nargs="+", choices=range(100))
    args = parser.parse_args()
    folder = root / "visit-v1"
    folder.mkdir(exist_ok=True, mode=0o700)
    {"capture": reference, "device": device, "paired": paired}[args.mode](
        folder, args.cases
    )
