"""Run with the reference engine and an otherwise idle machine."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from decode import Model, ThermalGuard, np

root = Path(os.environ.get("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
if len(sys.argv) == 1:
    for n, mask in [
        (12, "6-17"),
        (4, "6-9"),
        (6, "6-11"),
        (8, "6-13"),
        (10, "6-15"),
        (16, "2-17"),
        (18, "0-17"),
        (6, "0-5"),
        (12, "0-11"),
    ]:
        subprocess.run(
            [
                "taskset",
                "-c",
                mask,
                "uclampset",
                "-m",
                "0",
                "-M",
                "560",
                sys.executable,
                __file__,
                str(n),
                mask,
            ],
            check=True,
            env=dict(
                os.environ,
                OMP_WAIT_POLICY="ACTIVE",
                OMP_PROC_BIND="close",
                OMP_PLACES="cores",
            ),
        )
    sys.exit()
n, mask = int(sys.argv[1]), sys.argv[2]
guard = ThermalGuard()
m = Model(root, n)
prompt = m.tokenizer.encode("The capital of France is", add_special_tokens=False).ids
m.head(m.step(prompt[0]))
for cap in (560, 480, 640):
    subprocess.run(
        ["uclampset", "-a", "-p", str(os.getpid()), "-M", str(cap)],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    m.history.clear()
    m.kv.clear()
    guard = ThermalGuard()
    start = time.perf_counter()
    for tok in prompt:
        guard.check()
        x = m.step(tok)
    pre = time.perf_counter() - start
    logs = [m.head(x)]
    ids = [int(logs[0].argmax())]
    start = time.perf_counter()
    for j in range(6):
        guard.check()
        logs.append(m.head(m.step(ids[-1])))
        ids.append(int(logs[-1].argmax()))
    elapsed = time.perf_counter() - start
    if mask == "6-17" and cap == 560:
        np.savez(root / "reference.npz", prompt=prompt, ids=ids, logits=logs)
    bat = Path("/sys/class/power_supply/qcom-battmgr-bat/power_now")
    print(
        json.dumps(
            {
                "threads": n,
                "mask": mask,
                "cap": cap,
                "prefill": len(prompt) / pre,
                "decode": 6 / elapsed,
                "peak": guard.peak,
                "ids": ids,
                "battery_uW": int(bat.read_text()) if bat.exists() else None,
            }
        ),
        flush=True,
    )
