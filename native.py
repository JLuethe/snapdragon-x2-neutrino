import json

from decode import Path, ThermalGuard, ct, np, os, time

root = Path(os.environ.get("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
lib = ct.CDLL(str(Path(__file__).with_name("engine.so")))
p, i = ct.c_void_p, ct.c_int
lib.create.argtypes = [ct.c_char_p, i, i]
lib.create.restype = p
lib.batch_forward.argtypes = [p, i, p, i, p]
lib.project_head.argtypes = [p, p, p]
lib.project_head.restype = None
lib.destroy.argtypes = [p]
lib.destroy.restype = None


class Native:
    def __init__(self, layout="int8", threads=12, approx=False):
        if not 1 <= threads <= 18 or layout not in ("int8", "packed", "index16"):
            raise ValueError("invalid thread count or layout")
        self.guard = ThermalGuard()
        self.path = root / f"neutrino-x2-{layout}.x2"
        self.ptr = lib.create(bytes(self.path), threads, approx)
        if not self.ptr:
            raise ValueError(self.path)
        self.pos = 0

    def close(self):
        if self.ptr:
            lib.destroy(self.ptr)
            self.ptr = None

    def forward(self, tokens, pos=None):
        self.guard.check()
        if pos is None:
            pos = self.pos
        if not 1 <= len(tokens) <= 64 or not 0 <= pos <= self.pos:
            raise ValueError("invalid batch or position")
        ids = np.ascontiguousarray(tokens, dtype="i4")
        out = np.empty((len(ids), 4, 2304), "f")
        if (
            not self.ptr
            or ids.ndim != 1
            or lib.batch_forward(
                self.ptr, pos, ids.ctypes.data, len(ids), out.ctypes.data
            )
        ):
            raise ValueError("invalid batch")
        self.pos = pos + len(ids)
        return out

    def head(self, taps):
        x = np.ascontiguousarray(taps[-1], dtype="f")
        if not self.ptr or x.shape != (2304,):
            raise ValueError("invalid head input")
        y = np.empty(200058, "f")
        lib.project_head(self.ptr, x.ctypes.data, y.ctypes.data)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite logits")
        return y


def check(layout, approx=False, threads=12):
    m = Native(layout, threads, approx)
    ref = np.load(root / "reference.npz")
    prompt = ref["prompt"]
    ids = ref["ids"]
    logs = ref["logits"]
    for trial in range(2):
        start = time.perf_counter()
        x = m.forward(prompt, 0)[-1]
        pre = time.perf_counter() - start
        out = [m.head(x)]
        start = time.perf_counter()
        for token in ids[:-1]:
            out.append(m.head(m.forward([token])[0]))
        dt = time.perf_counter() - start
        print(
            json.dumps(
                {
                    "layout": layout,
                    "approx": approx,
                    "threads": threads,
                    "trial": trial,
                    "bytes": m.path.stat().st_size,
                    "prefill": len(prompt) / pre,
                    "decode": (len(ids) - 1) / dt,
                    "ids": np.argmax(out, 1).tolist(),
                    "rmse": float(np.mean((out - logs) ** 2) ** 0.5),
                    "peak": m.guard.peak,
                }
            ),
            flush=True,
        )
    m.close()
    if not np.array_equal(np.argmax(out, 1), ids):
        raise RuntimeError(f"reference token mismatch in {layout}")


if __name__ == "__main__":
    for layout in ["int8", "index16", "packed"]:
        check(layout)
    check("int8", True)
