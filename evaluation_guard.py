"""Pace the reference evaluations while the CDSP is busy."""

import time

from decode import ThermalGuard


class PacedGuard(ThermalGuard):
    def check(self):
        super().check()
        if max(int(p.read_text()) for p in self.paths) >= 71000:
            until = time.monotonic() + 90
            while max(int(p.read_text()) for p in self.paths) > 62000:
                if time.monotonic() > until:
                    raise SystemExit("Thermal cooldown timed out")
                time.sleep(0.5)
                super().check()
