import ctypes as ct
import os
import time
from pathlib import Path

import numpy as np

build = Path(__file__).resolve().parent / "build"
if os.getenv("GHOSTDRAKE_LAB") == "1":
    build = build / "lab"
if os.getenv("GHOSTDRAKE_HMX_TEST") == "1":
    build = build / "int8"
if os.getenv("GHOSTDRAKE_QUEUE_TEST") == "1":
    build = build / "queue"
os.environ["ADSP_LIBRARY_PATH"] = str(build) + ";" + os.getenv("ADSP_LIBRARY_PATH", "")
lib = ct.CDLL(str(build / "host.so"))
u = ct.c_uint32
lib.start_htp.argtypes = [u, ct.POINTER(u)]
lib.start_htp.restype = ct.c_void_p
lib.run_htp.argtypes = [u, u, ct.POINTER(u)]
lib.shutdown_htp.restype = None


class HTP:
    def __init__(self, mib=8):
        self.sensors = [
            z / "temp"
            for z in Path("/sys/class/thermal").glob("thermal_zone*")
            if (z / "type").read_text().startswith("nsp")
        ]
        if not self.sensors:
            raise RuntimeError("NPU thermal sensors unavailable")
        if not 4 <= mib <= 2032:
            raise ValueError("arena size")
        self.peak = 0
        self.check()
        v = u()
        start = time.perf_counter()
        self.addr = lib.start_htp(mib << 20, ct.byref(v))
        if not self.addr:
            raise RuntimeError("HTP session failed")
        self.open_ms = (time.perf_counter() - start) * 1000
        self.vtcm = v.value
        self.buf = np.ctypeslib.as_array(
            (ct.c_uint8 * (mib << 20)).from_address(self.addr)
        )

    def check(self):
        self.peak = max(self.peak, max(int(p.read_text()) for p in self.sensors) / 1000)
        if self.peak >= 85:
            raise RuntimeError("NPU thermal stop")

    def run(self, op, n=128):
        if not self.addr:
            raise RuntimeError("session closed")
        us = u()
        start = time.perf_counter_ns()
        rc = lib.run_htp(op, n, ct.byref(us))
        if rc:
            raise RuntimeError(f"HTP op {op} error {rc:#x}")
        return us.value, (time.perf_counter_ns() - start) / 1000

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.addr:
            lib.shutdown_htp()
            self.addr = None
            self.buf = None


if __name__ == "__main__":
    with HTP() as s:
        print(s.vtcm, s.open_ms)
        x = s.buf[:128].view("i4")
        x[:] = np.arange(32)
        for i in range(10):
            print(s.run(0), x[:3])
            np.testing.assert_array_equal(x, np.arange(32) + i + 1)


def attach(session, size):
    """Map a bank for the lifetime of the arena. Discard views before close."""
    if not session.addr or size % 4096 or not 4096 <= size < 2**31:
        raise ValueError("invalid bank")
    lib.attach_htp.argtypes = [u]
    lib.attach_htp.restype = ct.c_void_p
    addr = lib.attach_htp(size)
    if not addr:
        return None
    return np.ctypeslib.as_array((ct.c_uint8 * size).from_address(addr))
