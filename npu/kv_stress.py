"""Fill all target visits on v81 before reading back every retained head."""

import json

from cache_layout import Layout, M
from session_htp import HTP

if __name__ == "__main__":
    for n in (1024, 2048, 4096, 8192):
        layout = Layout(n, "compact", False)
        with HTP(32 + (layout.target + M - 1) // M) as s:
            ctl = s.buf[:128].view("i4")
            for check in (0, 1):
                slots = 0
                for visit in range(48):
                    s.check()
                    ctl[:3] = [n, visit, check]
                    s.run(14)
                    slots += int(ctl[3])
                if slots != 8 * n + 40 * min(n, 1040):
                    raise RuntimeError("incorrect capacity")
            print(
                json.dumps(
                    {
                        "context": n,
                        "kv": layout.mode,
                        "bytes": layout.target,
                        "written_heads": 48 * 8 * n,
                        "verified_heads": 8 * slots,
                        "rollback": 16,
                        "conv_lags": 3,
                        "peak": s.peak,
                    }
                ),
                flush=True,
            )
