"""Lifetime and tokenizer bridge for the native Hexagon inference loop."""

import ctypes as ct
import json

import numpy as np
from image import root
from run import HTP, Ghost, Layout
from session_htp import build

runtime = ct.CDLL(str(build / "runtime.so"))
ptr = ct.c_void_p
event = ct.CFUNCTYPE(ct.c_int, ct.c_int)
runtime.make_runtime.argtypes = [ptr, ptr, ptr, ptr, event, ct.c_int, ct.c_int]
runtime.make_runtime.restype = ptr
runtime.generate_runtime.argtypes = [ptr, ptr, *([ct.c_int] * 5), ptr]
runtime.free_runtime.argtypes = [ptr]
runtime.free_runtime.restype = None
FIELDS = [
    "cached",
    "ttft",
    "seconds",
    "attempted",
    "accepted",
    "rounds",
    "calls",
    "staged_bytes",
    "dsp_us",
    "final_depth",
]


class Native:
    def __init__(self, model):
        if model.layout.paged:
            raise ValueError("paged mode requires the raw launcher")
        self.model = model
        self.callback = event(self.receive)
        self.table = np.zeros((24 * 257 + 4, 2), dtype=np.uint64)

        def register(k, name):
            data = model.file[name]
            self.table[k] = data.ctypes.data, len(data)

        for i in range(24):
            if i not in model.dense:
                register(i * 257, str(i))
            if i not in model.packed:
                for j in range(256):
                    if (i, j % 128) in model.hot:
                        continue
                    register(
                        i * 257 + j + 1,
                        f"L{i:02}.{'dn' if j >= 128 else 'gu'}{j % 128}",
                    )
        for j, name in enumerate(["q4_", "q3_", "tail", "t0_w"]):
            register(24 * 257 + j, "embed." + name)
        self.handle = runtime.make_runtime(
            model.s.addr,
            self.table.ctypes.data,
            model.tier.ctypes.data,
            model.row.ctypes.data,
            self.callback,
            model.layout.context,
            model.layout.draft and model.file.draft,
        )
        self.busy = False

    def receive(self, token):
        try:
            if token < 0:
                self.model.s.check()
            else:
                self.tokens.append(token)
                if self.emit:
                    self.emit(token)
            return 0
        except BaseException as e:  # noqa: BLE001 - never unwind through the C ABI
            self.error = e
            return 1

    def generate(
        self,
        ids,
        count,
        depth=0,
        batch=17,
        adaptive=False,
        emit=None,
        prefix=0,
        tree=False,
        overlap=True,
    ):
        if self.busy or not self.handle or not self.model.s.addr:
            raise RuntimeError("runtime unavailable")
        if (
            not 1 <= count <= self.model.layout.context - len(ids)
            or not ids
            or not 1 <= batch <= 17
            or not 0 <= depth <= 16
            or any(not 0 <= x < 200058 for x in ids)
        ):
            raise ValueError("invalid request")
        if not 0 <= prefix < min(1025, len(ids)) or (
            prefix and self.model.layout.recent
        ):
            raise ValueError("invalid prefix checkpoint")
        if tree and depth != 1:
            raise ValueError("two-child verification requires depth one")
        self.model.ctl[55] = tree
        self.model.ctl[59] = not overlap
        self.model.ctl[51] = prefix
        self.tokens = []
        self.emit = emit
        self.error = None
        data = np.asarray(ids, dtype="i4", order="C")
        stats = np.zeros(len(FIELDS))
        self.busy = True
        try:
            rc = runtime.generate_runtime(
                self.handle,
                data.ctypes.data,
                len(ids),
                count,
                depth,
                batch,
                adaptive,
                stats.ctypes.data,
            )
            if self.error:
                raise self.error
            if rc:
                raise RuntimeError(f"native generation failed at operation {rc}")
            return self.tokens, dict(
                zip(FIELDS, stats.tolist(), strict=True), peak=self.model.s.peak
            )
        finally:
            self.busy = False
            self.emit = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        runtime.free_runtime(self.handle)
        self.handle = None


if __name__ == "__main__":
    ref = np.load(root / "reference.npz")
    layout = Layout(1024, "balanced", True)
    with HTP(layout.mib) as s, Native(Ghost(s, layout=layout, resident=2200)) as g:
        prompt = ref["prompt"].tolist()
        for depth, count in [(2, 5), (0, 2)]:
            ids, stats = g.generate(prompt, count, depth)
            print(json.dumps(dict(ids=ids, depth=depth, **stats)), flush=True)
            if ids != ref["ids"][:count].tolist():
                raise RuntimeError("reference mismatch")
        ids, stats = g.generate(prompt + ids, 2)
        print(json.dumps(dict(ids=ids, **stats)), flush=True)
        if ids != ref["ids"][2:4].tolist() or not stats["cached"]:
            raise RuntimeError("prefix mismatch")
