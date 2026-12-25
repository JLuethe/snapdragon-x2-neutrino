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


CATEGORIES = {"fact", "code", "math", "translation"}
DEPTHS = set(range(-1, 17))


def rank_depths(rows):
    # Pool elapsed time over identical workloads. Never average per-case rates.
    grouped = {}
    for row in rows:
        grouped.setdefault(row["depth"], []).append(row)
    ranking = []
    for depth, cases in grouped.items():
        if (
            depth not in DEPTHS
            or len(cases) != len(CATEGORIES)
            or {c["category"] for c in cases} != CATEGORIES
            or not all(c["match"] for c in cases)
        ):
            continue
        seconds = sum(c["seconds"] - c["ttft"] for c in cases)
        tokens = sum(c["tokens"] - 1 for c in cases)
        attempted = sum(c["attempted"] for c in cases)
        accepted = sum(c["accepted"] for c in cases)
        if tokens > 0 and seconds > 0:
            ranking.append(
                {
                    "depth": depth,
                    "decode_tps": tokens / seconds,
                    "acceptance": accepted / attempted if attempted else None,
                }
            )
    return sorted(ranking, key=lambda r: -r["decode_tps"])


def quality_counts(records):
    """Keep completion budgets separate, including while a suite is running."""
    counts = {}
    for row in records:
        if "case" not in row:
            continue
        group = counts.setdefault(row["suite"], {}).setdefault(
            str(row["budget"]), {"cases": 0, "correct": 0, "without_eos": 0}
        )
        group["cases"] += 1
        group["correct"] += int(row["correct"])
        group["without_eos"] += int(not row["eos"])
    return counts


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
    result["matched_depths"] = rank_depths(depths)
    result["retrieval_misses"] = [p["length"] for p in probes if not p["match"]]
    prefill = result["prefill"]
    result["prefill_agrees"] = (
        len({r["token"] for r in prefill}) == 1 if len(prefill) > 1 else None
    )
    result["followup"] = {
        suite: len(load(folder / f"{suite}.jsonl"))
        for suite in [
            "kv",
            "profile",
            "overlap",
            "tune",
            "controls",
            "concurrent",
            "pages",
            "hot",
            "verify",
        ]
    }
    result["soak_complete"] = (
        [r["length"] for r in probes] == [1024, 2048, 4096, 8192]
        and [r["chunk"] for r in prefill] == [8, 16, 32, 64, 128]
        and len(depths) == 72
        and {(r["category"], r["depth"]) for r in depths}
        == {(c, d) for c in CATEGORIES for d in DEPTHS}
    )
    result["complete"] = result["soak_complete"] and result["followup"] == {
        "kv": 72,
        "profile": 290,
        "overlap": 4,
        "tune": 8,
        "controls": 6,
        "concurrent": 7,
        "pages": 5,
        "hot": 1,
        "verify": 6,
    }
    result["retrieval_controls"] = load(folder / "controls.jsonl")
    tuning = load(folder / "tune.jsonl")
    if [r["tuning"] for r in tuning] == [0, 1, 2, 3, 3, 2, 1, 0]:
        result["tuned_decode_tps"] = {
            str(i): sum(r["decode_tps"] for r in tuning if r["tuning"] == i) / 2
            for i in range(4)
        }
    overlap = load(folder / "overlap.jsonl")
    if [r["overlap"] for r in overlap] == [False, True, True, False]:
        result["overlap_speedup"] = sum(
            r["seconds"] for r in overlap if not r["overlap"]
        ) / sum(r["seconds"] for r in overlap if r["overlap"])
    queue = load(folder / "queue.jsonl")
    if queue:
        result["queue_speedup"] = (
            queue[0]["direct"]["seconds"] / queue[0]["queued"]["seconds"]
        )
    result["output_checks_passed"] = (
        (
            not result["retrieval_misses"]
            and result["prefill_agrees"]
            and not result["mismatches"]
            and all(r["rank"] == 1 for r in result["retrieval_controls"])
            and all(r["match"] for r in load(folder / "verify.jsonl"))
        )
        if result["complete"]
        else None
    )
    extended = load(folder / "extended.jsonl")
    if extended:
        result["extended"] = {
            "last": extended[-1],
            "retrieval": [r for r in extended if "rank" in r],
        }
    result["quality"] = {}
    for name in ("quality", "full-quality"):
        records = load(folder.parent / f"{name}.jsonl")
        if records:
            result["quality"][name] = {
                "cases": sum("case" in r for r in records),
                "by_suite_and_budget": quality_counts(records),
                "completed_suites": [r for r in records if "evaluated" in r],
                "last": records[-1],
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
