"""Paired prefill probes. Capture CPU and Python independently of the busy CDSP."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from compare_logits import compare
from decode import Model
from evaluation_guard import PacedGuard
from native import Native, root


def prompts():
    groups = [
        (
            "capital",
            "The capital of {} is",
            "France Japan Spain Germany Italy Canada Brazil Egypt Greece India",
        ),
        ("math", "The square root of {} is", "4 9 16 25 36 49 64 81 100 144"),
        (
            "code",
            "def {}(x):\n    ",
            "square cube double reverse negate absolute normalize sort increment length",
        ),
        (
            "translation",
            "Translate 'water' into {}:",
            "Spanish French German Polish Italian Japanese Arabic Chinese Greek Russian",
        ),
        (
            "symbol",
            "The chemical symbol for {} is",
            "gold iron silver copper lead oxygen nitrogen hydrogen helium sodium",
        ),
        (
            "color",
            "A common color of {} is",
            "snow grass charcoal lemons oranges strawberries blueberries milk coal bananas",
        ),
        ("sequence", "Count up by ones: {},", "1 3 5 7 10 11 19 31 57 99"),
        (
            "unit",
            "The SI unit of {} is",
            "mass length time force pressure energy power frequency temperature current",
        ),
        (
            "language",
            "A language spoken in {} is",
            "Mexico Portugal Argentina Korea Chile Peru Colombia Austria Sweden Norway",
        ),
        (
            "syntax",
            "SELECT {} FROM",
            "name email id date price quantity address status amount title",
        ),
    ]
    return [
        (category, pattern.format(item))
        for category, pattern, items in groups
        for item in items.split()
    ]


class Trace(Model):
    def experts(self, prefix, key, ids, x):
        if key == "gu":
            self.routes.append(ids.tolist())
        return super().experts(prefix, key, ids, x)

    def layer(self, *args, **kwargs):
        y = super().layer(*args, **kwargs)
        self.states.append(y.copy())
        return y


def capture(directory, count):
    guard = PacedGuard()
    model = Trace(root, 3)
    cpu = Native("int8", 3)
    cpu.guard = guard
    try:
        for i, (category, text) in enumerate(prompts()[:count]):
            path = directory / f"{i:03}.npz"
            ids = model.tokenizer.encode(text, add_special_tokens=False).ids
            if path.exists():
                with np.load(path) as row:
                    np.testing.assert_array_equal(row["ids"], ids)
                continue
            previous = root / "parity-v1" / path.name
            if previous.exists():
                # Preserve the original Python computation for a paired comparison.
                # Never reuse CPU logits from the pre-correction engine.
                with np.load(previous) as row:
                    np.testing.assert_array_equal(row["ids"], ids)
                    ref, routes, states = row["reference"], row["routes"], row["states"]
            else:
                model.history.clear()
                model.kv.clear()
                model.routes = []
                model.states = []
                for token in ids:
                    guard.check()
                    final = model.step(token)
                ref = model.head(final)
                routes = np.array(model.routes, dtype=np.int16).reshape(len(ids), 48, 8)
                states = np.array(model.states).reshape(len(ids), 48, -1)
            if states.shape != (len(ids), 48, 2304) or not np.isfinite(states).all():
                raise ValueError("invalid reference states")
            route_metrics(routes, routes)
            native = cpu.head(cpu.forward(ids, 0)[-1])
            metrics = compare(native, ref)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                ids=ids,
                reference=ref,
                cpu=native,
                routes=routes,
                states=states,
            )
            tmp.replace(path)
            print(
                json.dumps(
                    {
                        "case": i,
                        "category": category,
                        "cpu_python": metrics,
                        "peak": guard.peak,
                    }
                ),
                flush=True,
            )
    finally:
        cpu.close()


def route_metrics(left, right):
    if left.shape != right.shape or left.ndim != 3 or left.shape[1:] != (48, 8):
        raise ValueError("expected token by visit by eight routes")
    if any(
        np.any(np.diff(np.sort(a, axis=-1), axis=-1) == 0)
        or a.min() < 0
        or a.max() > 127
        for a in (left, right)
    ):
        raise ValueError("invalid experts")
    common = (left[..., None] == right[..., None, :]).any(-1).sum(-1)
    return {
        "mean_overlap": float(common.mean()),
        "exact": int((common == 8).sum()),
        "visits": int(common.size),
        "per_visit": common.mean(0).tolist(),
    }


def device(directory, count):
    sys.path.insert(0, str(Path(__file__).parent / "npu"))
    from run import HTP, Ghost, Layout

    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as session:
        g = Ghost(session, layout=layout, resident=2100)
        for i, (category, text) in enumerate(prompts()[:count]):
            with np.load(directory / f"{i:03}.npz") as row:
                ids = g.tok.encode(text, add_special_tokens=False).ids
                np.testing.assert_array_equal(row["ids"], ids)
                visits = []
                g.route_probe = visits.append
                g.visits.clear()
                g.trace.clear()
                g.forward(ids, 0)
                _, npu = g.head(len(ids) - 1)
                routes = np.stack(visits, axis=1)
                stats = route_metrics(row["routes"], routes)
                print(
                    json.dumps(
                        {
                            "case": i,
                            "category": category,
                            "npu_python": compare(npu, row["reference"]),
                            "npu_cpu": compare(npu, row["cpu"]),
                            "routing": stats,
                            "routes": routes.tolist(),
                            "staged_bytes": sum(v[4] + v[5] for v in g.visits),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "device"])
    parser.add_argument("--count", type=int, default=100, choices=range(1, 101))
    args = parser.parse_args()
    folder = root / "parity-eora"
    folder.mkdir(exist_ok=True, mode=0o700)
    (capture if args.mode == "capture" else device)(folder, args.count)
