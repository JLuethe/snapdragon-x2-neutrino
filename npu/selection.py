"""Restrict kernel selection to paired, repeatable measurements on this build."""

from hashlib import sha256
from math import isfinite
from pathlib import Path


def build_id():
    return sha256(
        (Path(__file__).parent / "build/libghosthtp_skel.so").read_bytes()
    ).hexdigest()


def select_flags(rows, identity):
    if [r["tuning"] for r in rows] != [*range(8), *reversed(range(8))]:
        raise ValueError("need a complete forward and reverse wide sweep")
    for row in rows:
        if row.get("build") != identity or row.get("checked") is not True:
            raise ValueError("unverified or stale kernel timings")
        if row["ids"] != rows[0]["ids"] or len(row["ids"]) != 3 or row["visits"] != 144:
            raise ValueError("inconsistent tuning workload")
        if not isfinite(row["decode_tps"]) or row["decode_tps"] <= 0:
            raise ValueError("invalid throughput")
    # Both paired trials must beat baseline. Pool seconds for equal work.
    candidates = [0]
    for i in range(1, 8):
        if all(
            rows[j]["decode_tps"] > rows[b]["decode_tps"]
            for j, b in [(i, 0), (-1 - i, -1)]
        ):
            candidates.append(i)
    return min(
        candidates,
        key=lambda i: 1 / rows[i]["decode_tps"] + 1 / rows[-1 - i]["decode_tps"],
    )
