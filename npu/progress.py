"""Read a live or completed validation run without opening another HTP session."""

import json
import os
import sys
from pathlib import Path


def load(path):
    if not path.is_file():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b"\n")]


def progress(folder):
    rows = load(folder / "long.jsonl")
    steps = [r for r in rows if "tokens" in r]
    probes = [r for r in rows if "length" in r]
    result = {"run": folder.name, "retrieval": probes}
    if steps:
        last = steps[-1]
        result.update(last)
        result["thermal_samples"] = len(steps)
        result["sustained_30_min"] = last["seconds"] >= 1800
        if last["seconds"] >= 1800:
            section = next(r for r in steps if r["seconds"] >= 1800)
            result["first_30min_tps"] = section["tps"]
    result["prefill"] = load(folder / "prefill.jsonl")
    depths = load(folder / "depths.jsonl")
    result["draft_cases"] = len(depths)
    result["mismatches"] = [
        (r["category"], r["depth"]) for r in depths if not r["match"]
    ]
    result["followup"] = {
        suite: len(load(folder / f"{suite}.jsonl"))
        for suite in ["kv", "profile", "concurrent", "pages", "hot", "verify"]
    }
    result["soak_complete"] = (
        len(probes) == 4 and len(result["prefill"]) == 5 and len(depths) == 72
    )
    result["complete"] = result["soak_complete"] and result["followup"] == {
        "kv": 72,
        "profile": 290,
        "concurrent": 7,
        "pages": 5,
        "hot": 1,
        "verify": 6,
    }
    return result


if __name__ == "__main__":
    root = Path(os.getenv("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
    folder = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else max(root.glob("validation-*"), default=None)
    )
    if folder is None:
        sys.exit("No validation runs found")
    print(json.dumps(progress(folder), indent=2))
