"""Offline variable-size packed expert cache replay. One unique load per batch and visit."""

import argparse
import json
from collections import Counter
from pathlib import Path

LAYERS = (*range(6), *range(6, 18), *range(6, 18), *range(6, 18), *range(18, 24))


def demands(routes):
    if not routes or any(len(token) != 48 for token in routes):
        raise ValueError("incomplete trace")
    for layer, groups in zip(LAYERS, zip(*routes, strict=True), strict=True):
        if any(
            len(set(g)) != 8 or len(g) != 8 or min(g) < 0 or max(g) > 127
            for g in groups
        ):
            raise ValueError("invalid routes")
        yield [(layer, e) for e in sorted(set().union(*groups))]


def replay(batches, sizes, budget, policy):
    if budget < 0 or policy not in ("lru", "lfu", "adaptive"):
        raise ValueError("unknown policy or budget")
    cache = {}
    frequency = Counter()
    used = hits = total = avoided = demand = 0
    for step, keys in enumerate(batches):
        if policy == "adaptive" and step and step % 48 == 0:
            frequency = Counter({k: n // 2 for k, n in frequency.items() if n >= 2})
        # Account for a whole visit before any allocations can evict a hit.
        for k in keys:
            demand += sizes[k]
            total += 1
            if k in cache:
                hits += 1
                avoided += sizes[k]
        frequency.update(keys)
        for k in keys:
            if sizes[k] > budget:
                continue
            if k not in cache:
                used += sizes[k]
            cache[k] = step
        if used > budget:

            def score(k, frequency=frequency):
                if policy == "lru":
                    return (cache[k], k)
                return (frequency[k], cache[k], k)

            for victim in sorted(cache, key=score):
                used -= sizes[victim]
                del cache[victim]
                if used <= budget:
                    break
    return {
        "policy": policy,
        "budget_bytes": budget,
        "visits": len(batches),
        "hits": hits,
        "requests": total,
        "cold_bytes": demand,
        "avoided_bytes": avoided,
        "final_bytes": used,
    }


def run(paths, source):
    import numpy as np
    from image import Image

    image = Image()
    sizes = {
        (i, e): sum(image.segments[f"L{i:02}.{kind}{e}"][1] for kind in ("gu", "dn"))
        for i in range(24)
        for e in range(128)
    }
    batches = []
    for path in paths:
        if source == "reference":
            with np.load(path) as row:
                batches.extend(demands(row["routes"].tolist()))
        else:
            for line in path.read_text().splitlines():
                batches.extend(demands(json.loads(line)["routes"]))
    for mib in [64, 256, 512]:
        for policy in ("lru", "lfu", "adaptive"):
            print(
                json.dumps(
                    {"source": source, **replay(batches, sizes, mib << 20, policy)}
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["reference", "htp"])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.paths, args.source)
