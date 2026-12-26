"""Read live phase 35 results without interpreting unfinished runs as passes."""

import argparse
import json
from pathlib import Path


def rows(p):
    if not p.exists():
        return []
    data = p.read_bytes().splitlines(keepends=True)
    return [json.loads(r) for r in data if r.endswith(b"\n")]


def cache_summary(data):
    if [(r["run"], r["step"]) for r in data] != [
        (run, step) for run in range(2) for step in range(4)
    ]:
        raise ValueError("expected two complete cache runs")
    if [r["token"] for r in data[:4]] != [r["token"] for r in data[4:]]:
        raise ValueError("cache trial token disagreement")
    decode = [r for r in data if r["step"]]
    if any(r["seconds"] <= 0 or r["expert_bytes"] < 0 for r in decode):
        raise ValueError("invalid cache measurement")
    mean = sum(r["expert_bytes"] for r in decode) / len(decode)
    return {
        "mean_expert_bytes": mean,
        "steps": len(decode),
        "peak_expert_bytes": max(r["expert_bytes"] for r in decode),
        "decode_tps": len(decode) / sum(r["seconds"] for r in decode),
        "mean_below_250_MB": mean < 250_000_000,
    }


def progress(folder):
    result = {}
    transport = rows(folder / "transport.jsonl")
    if transport:
        item = transport[-1]
        result["transport"] = {
            "name": item["transport"],
            "direct_s": item["direct"]["seconds"],
            "queued_s": item["queued"]["seconds"],
        }
    verification = rows(folder / "verification.jsonl")
    result["verification"] = {
        "completed": len(verification),
        "failed": [x["case"] for x in verification if not x["match"]],
    }
    cache = rows(folder / "cache.jsonl")
    if len(cache) >= 8:
        result["cache"] = cache_summary(cache)
    parity = rows(folder / "parity.jsonl")
    seen = {r["case"] for r in parity}
    if len(seen) != len(parity) or not seen <= set(range(100)):
        raise ValueError("invalid comparison set")
    correct = sum(r["npu_python"]["top1_match"] for r in parity)
    result["parity"] = {
        "completed": len(seen),
        "matches": correct,
        "target_met": correct >= 98 if len(seen) == 100 else None,
        "misses": [r["case"] for r in parity if not r["npu_python"]["top1_match"]],
    }
    for name in ("archive", "garden"):
        data = rows(folder / f"{name}.jsonl")
        steps = [r for r in data if "tokens" in r]
        result[name] = {
            "processed": steps[-1]["tokens"] if steps else 0,
            "rank_by_length": {r["length"]: r["rank"] for r in data if "rank" in r},
        }
    result["sustained"] = [
        {
            k: r[k]
            for k in ("depth", "tree", "adaptive", "tokens", "match", "decode_tps")
        }
        for r in rows(folder / "sustained.jsonl")
    ]
    status = folder / "status"
    if status.exists():
        result["exit_codes"] = {
            name: int(code)
            for _, name, code in (
                line.split()
                for line in status.read_text().splitlines(keepends=True)
                if line.endswith("\n")
            )
        }
    if result.get("exit_codes", {}).get("parity") != 0:
        result["parity"]["target_met"] = None
    return result


def quality_progress(path):
    results = {}
    for row in rows(path):
        if "case" in row:
            suite = results.setdefault(row["suite"], {"completed": 0})
            suite["completed"] += 1
        if "evaluated" in row:
            results[row["suite"]] = {
                key: row[key] for key in ("evaluated", "skipped", "correct", "score")
            }
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--quality", type=Path)
    args = ap.parse_args()
    report = progress(args.directory)
    if args.quality:
        report["cpu_quality"] = quality_progress(args.quality)
    print(json.dumps(report, indent=2))
