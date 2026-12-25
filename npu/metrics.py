"""V81 staging, RPC, mapping and compute measurements."""

import json
import time

import numpy as np
from image import M
from session_htp import HTP, attach


def emit(**row):
    print(json.dumps(row), flush=True)


def mappings():
    for arena in [2032, 1760, 64]:
        with HTP(arena) as s:
            banks = []
            for size in [256, 128, 64, 32, 16, 8, 4, 2, 1]:
                while len(banks) < 48 and sum(banks) + arena + size <= 4096:
                    s.check()
                    p = attach(s, size * M)
                    if p is None:
                        break
                    i = len(banks)
                    p.view("I")[0] = i + 1
                    p.view("I")[-1] = 100 + i
                    banks.append(size)
            ctl = s.buf[:512].view("I")
            for _ in range(3):
                s.run(16, 512)
                assert ctl[1] == len(banks)
                for i in range(len(banks)):
                    assert list(ctl[2 + i * 2 : 4 + i * 2]) == [i + 1, 100 + i]
            emit(
                arena=arena,
                pointer_bits=int(ctl[0]),
                banks=banks,
                total_mib=arena + sum(banks),
                passes=3,
            )


def bench():
    with HTP(32) as s:
        rpc = np.array([s.run(0) for _ in range(101)])[1:]
        emit(
            rpc_us=float(np.median(rpc[:, 1])),
            rpc_extra_us=float(np.median(rpc[:, 1] - rpc[:, 0])),
            vtcm=s.vtcm,
        )
        x = np.arange(16 * M, dtype="u1")
        for _ in range(5):
            s.check()
            start = time.perf_counter_ns()
            s.buf[M : 17 * M] = x
            copy = (time.perf_counter_ns() - start) / 1000
            s.run(15)
            t = s.buf[:52].view("I").astype(float)
            emit(
                host_GBs=16 * M / copy / 1000,
                invalidate_us=t[0],
                read_GBs=16 * M / t[1] / 1000,
                write_GBs=16 * M / t[2] / 1000,
                flush_us=t[3],
                vtcm_write_GBs=32 * M / t[4] / 1000,
                vtcm_read_GBs=32 * M / t[5] / 1000,
                worker_us=t[6] / 100,
                hmx_fp16_gflops={
                    n: 256 * 2048 * n / t[8 + i] / 1000
                    for i, n in enumerate([32, 128, 1152, 2304, 3072])
                },
                peak=s.peak,
            )


if __name__ == "__main__":
    bench()
    mappings()
