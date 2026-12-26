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


def select_strategy(rows):
    """Choose the fastest verified setting across the same four prompts."""
    if __package__:
        from .progress import CATEGORIES, DEPTHS, rank_depths
    else:
        from progress import CATEGORIES, DEPTHS, rank_depths

    expected = {(c, d) for c in CATEGORIES for d in DEPTHS}
    if (
        len(rows) != len(expected)
        or {(r["category"], r["depth"]) for r in rows} != expected
    ):
        raise ValueError("expected one complete depth sweep")
    lengths = {r["category"]: r["tokens"] for r in rows if r["depth"] == 0}
    if any(
        not isfinite(r["seconds"])
        or not 0 <= r["ttft"] < r["seconds"]
        or r["tokens"] != lengths[r["category"]]
        or r["tokens"] < 2
        for r in rows
    ):
        raise ValueError("invalid or unequal workloads")
    if any(r["match"] is not True for r in rows if r["depth"] == 0):
        raise ValueError("unverified baseline")
    pick = rank_depths(rows)[0]["depth"]
    return (16, True) if pick == -1 else (pick, False)


def validated_precision(folder, binary):
    """Only use the measured arithmetic after a complete same-build sweep."""
    import json

    folder = Path(folder)
    builds = {
        path: digest
        for digest, path in (
            line.split() for line in (folder / "builds").read_text().splitlines()
        )
    }
    if (
        builds.get("npu/build/lab/libghosthtp_skel.so")
        != sha256(Path(binary).read_bytes()).hexdigest()
    ):
        raise ValueError("lab DSP build changed since precision validation")
    status = [
        row
        for row in (folder / "status").read_text().splitlines()
        if row.split()[1:2] == ["parity"]
    ]
    if len(status) != 1 or status[0].split()[2:] != ["0"]:
        raise ValueError("precision sweep unfinished or failed")
    rows = list(map(json.loads, (folder / "parity.jsonl").read_text().splitlines()))
    if sorted(r["case"] for r in rows) != list(range(100)):
        raise ValueError("expected one comparison per prompt")
    for row in rows:
        if (
            row["flags"] != 3
            or row["dma"] is not False
            or not isfinite(row["seconds"])
            or row["seconds"] <= 0
        ):
            raise ValueError("mixed or invalid precision workload")
        comparison = row["npu_python"]
        if (
            type(comparison["top1_match"]) is not bool
            or not isfinite(comparison["rmse"])
            or comparison["rmse"] < 0
        ):
            raise ValueError("invalid comparison")
    if sum(r["npu_python"]["top1_match"] for r in rows) < 98:
        raise ValueError("precision path missed the 98/100 gate")
    return 3
