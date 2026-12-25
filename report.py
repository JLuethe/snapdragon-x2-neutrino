"""Check published measurements and summarize future runs. Standard library only."""

import argparse
import json
from pathlib import Path
from statistics import median


def read(directory, name):
    with (directory / (name + ".jsonl")).open() as f:
        return [json.loads(row) for row in f if row.strip()]


def summarize(directory):
    baseline = read(directory, "baseline")
    if len({(r["mask"], r["cap"]) for r in baseline}) != 27:
        raise ValueError("incomplete baseline grid")
    if any(
        x["ids"] != baseline[0]["ids"] for x in baseline + read(directory, "layouts")
    ):
        raise ValueError("short greedy token mismatch")
    audits = read(directory, "audit")
    if len({(r["decoded"], r["common"]) for r in audits}) != 1 or {
        r["layout"] for r in audits if r["projections"] == 6144
    } != {"neutrino-x2-" + k for k in ["int8", "index16", "packed"]}:
        raise ValueError("layout mismatch")
    print("run          cycles  seconds  prefill   decode   peak_C")
    reference = read(directory, "reference")[-1]
    for name in ("reference", "cap480", "cap560", "threads16", "final"):
        rows = read(directory, name)
        if any(r.get("max_error", 0) != 0 for r in rows):
            raise ValueError(f"{name} batch mismatch")
        samples = [r for r in rows if "decode" in r]
        if any(r["ids"] != reference["ids"] for r in samples):
            raise ValueError(f"{name} greedy token mismatch")
        p, d = (median(r[k] for r in samples) for k in ("prefill", "decode"))
        print(
            f"{name:12} {len(samples):6} {samples[-1]['wall']:8.1f} {p:8.2f} {d:8.2f} {samples[-1]['peak']:8.1f}"
        )
        if name == "final":
            print(
                f"Final speed ratios vs reference   {p / reference['prefill']:.2f}x prefill   {d / reference['decode']:.2f}x decode"
            )
    targets = {}
    depths = {}
    for name in ("spec", "spec-odd"):
        for row in read(directory, name):
            key, depth = row["prompt"], row["depth"]
            if depth == 0:
                targets.setdefault(key, row["ids"])
            if row["ids"] != targets[key] or not row["match"]:
                raise ValueError(f"speculative mismatch at depth {depth}")
            depths.setdefault(key, set()).add(depth)
    if len(targets) != 2 or any(
        d != {0, "auto", *range(2, 17)} for d in depths.values()
    ):
        raise ValueError("incomplete speculation grid")
    print("All recorded layout, batch and token comparisons passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    summarize(parser.parse_args().directory)
