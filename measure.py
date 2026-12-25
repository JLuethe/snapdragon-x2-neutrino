"""Paired prefill and decode tests. Use bench-run to bind and clamp."""

import argparse
import json
import os
import statistics
import time

from decode import Model, ThermalGuard, Tokenizer
from native import Native, Path, root

p = argparse.ArgumentParser()
p.add_argument(
    "--layout", default="int8", choices=("int8", "packed", "index16", "reference")
)
p.add_argument("--sdot", action="store_true")
p.add_argument("--duration", type=int, default=60)
p.add_argument("--batches", action="store_true")
p.add_argument("--prefill-batch", type=int, default=8, choices=(1, 4, 8, 16, 32, 64))
a = p.parse_args()
threads = int(os.environ.get("THREADS", "12"))


class Reference:
    def __init__(self):
        self.model = Model(root, threads)
        self.guard = ThermalGuard()
        self.head = self.model.head

    def forward(self, ids, pos=None):
        if pos == 0:
            self.model.history.clear()
            self.model.kv.clear()
        out = []
        for token in ids:
            self.guard.check()
            out.append(self.model.step(token))
        return out


if a.layout == "reference" and (a.batches or a.sdot):
    p.error("reference uses sequential FP32 inference")
m = Reference() if a.layout == "reference" else Native(a.layout, threads, a.sdot)
t = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
prompt = t.encode(
    "Write a Python function that finds the longest substring without repeating characters. Include tests and an explanation of its time complexity. "
    * 4,
    add_special_tokens=False,
).ids[:64]
bat = Path("/sys/class/power_supply/qcom-battmgr-bat/power_now")


def report(**data):
    print(
        json.dumps(
            dict(
                threads=threads,
                cap=os.environ.get("CAP", "560"),
                layout=a.layout,
                sdot=a.sdot,
                peak=m.guard.peak,
                **data,
            )
        ),
        flush=True,
    )


def prefill(n):
    start = time.perf_counter()
    for j in range(0, 64, n):
        x = m.forward(prompt[j : j + n], j)
    return x[-1], 64 / (time.perf_counter() - start)


first, speed = prefill(4)
report(cold_prefill=speed)
if a.batches:
    for n in (1, 4, 8, 16, 32, 64):
        x, speed = prefill(n)
        report(batch=n, prefill=speed, max_error=float(abs(first - x).max()))
start = time.perf_counter()
while time.perf_counter() - start < a.duration:
    x, speed = prefill(a.prefill_batch)
    tok = int(m.head(x).argmax())
    ids = []
    power = []
    begin = time.perf_counter()
    for j in range(32):
        if bat.exists():
            power.append(int(bat.read_text()))
        ids.append(tok)
        tok = int(m.head(m.forward([tok])[0]).argmax())
    elapsed = time.perf_counter() - begin
    report(
        prefill=speed,
        decode=32 / elapsed,
        wall=time.perf_counter() - start,
        ids=ids,
        battery_uW=statistics.mean(power) if power else None,
    )
