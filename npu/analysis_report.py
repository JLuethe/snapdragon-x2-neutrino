"""Separate staged payloads from physical DDR traffic and avoid nested timing sums."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path


def bottlenecks(rows):
    reports = []
    for total in rows:
        if "profile" not in total:
            continue
        visits = [v for v in rows if "visit" in v and v["budget"] == total["budget"]]
        if len(visits) != 48 * total["tokens"]:
            raise ValueError("incomplete visit trace")
        decode = [v for v in visits if v["position"] > 0]
        costs = {
            key: sum(v[key] for v in visits)
            for key in ("attention", "experts", "expert_invalidate", "dense_invalidate")
        }
        costs["embedding"] = total["profile"]["4"]["dsp_us"]
        costs["head"] = total["profile"]["7"]["dsp_us"]
        costs["other_dsp"] = total["dsp_us"] - sum(costs.values())
        costs["rpc_extra"] = total["rpc_extra_us"]
        costs["host"] = total["host_us"]
        elapsed = total["seconds"] * 1e6
        if min(costs.values()) < 0 or abs(sum(costs.values()) - elapsed) > 10:
            raise ValueError("timing totals disagree")
        reports.append(
            {
                "budget": total["budget"],
                "percent": {
                    k: round(100 * v / elapsed, 3)
                    for k, v in sorted(costs.items(), key=lambda item: -item[1])
                },
                "decode_stage_bytes_per_token": sum(
                    v["dense_bytes"] + v["expert_bytes"] for v in decode
                )
                / (len(decode) // 48)
                if decode
                else None,
                "decode_tps": total["decode_tps"],
            }
        )
    return reports


def popularity(rows):
    singles = Counter()
    pairs = Counter()
    repeat = visits = 0
    layers = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
    for row in rows:
        for token in row["routes"]:
            for v, (layer, ids) in enumerate(zip(layers, token, strict=True)):
                if (
                    len(set(ids)) != 8
                    or len(ids) != 8
                    or min(ids) < 0
                    or max(ids) > 127
                ):
                    raise ValueError("invalid route")
                singles.update((layer, e) for e in ids)
                pairs.update((layer, a, b) for a, b in combinations(sorted(ids), 2))
                if 18 <= v < 42:
                    repeat += len(set(ids).intersection(token[v - 12]))
                    visits += 8
    return {
        "expert_counts": singles.most_common(),
        "frequent_pairs": pairs.most_common(100),
        "loop_reuse": repeat / visits if visits else None,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["profile", "routes"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    data = list(map(json.loads, args.path.read_text().splitlines()))
    print(
        json.dumps(
            (bottlenecks if args.kind == "profile" else popularity)(data), indent=2
        )
    )
