"""Read live phase 35 results without interpreting unfinished runs as passes."""

import argparse
import json
from pathlib import Path


def rows(p):
    if not p.exists():
        return []
    data = p.read_bytes().splitlines(keepends=True)
    return [json.loads(r) for r in data if r.endswith(b"\n")]


def progress(folder):
    result = {}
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
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    print(json.dumps(progress(ap.parse_args().directory), indent=2))
