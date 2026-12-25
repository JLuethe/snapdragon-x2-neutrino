"""Independent workloads on HVX and HMX. Peak instruction issue only."""

import json

from session_htp import HTP

if __name__ == "__main__":
    with HTP(8) as s:
        for _ in range(7):
            s.check()
            s.run(26)
            vector, matrix, both, integer = map(int, s.buf[:16].view("I"))
            print(
                json.dumps(
                    {
                        "hvx_us": vector,
                        "hmx_us": matrix,
                        "both_us": both,
                        "overlap_ratio": (matrix + vector) / both,
                        "hmx_u8s8_issue_us": integer,
                        "issue_tops": 4096 * 2 * 64 * 32 * 1024 / integer / 1e6,
                        "peak": s.peak,
                    }
                ),
                flush=True,
            )
