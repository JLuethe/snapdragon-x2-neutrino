"""Validate and summarize committed HTP evidence without SDK or model files."""

import json
import statistics
from pathlib import Path


def rows(name):
    path = Path(__file__).resolve().parents[1] / "results" / f"htp-{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def report():
    (audit,) = rows("audit")
    require(
        (audit["entries"], audit["packed_experts"], audit["hmx_matrices"])
        == (7183, 6144, 173),
        "weight audit",
    )
    session, *probes = rows("experts")
    require(session["vtcm"] >= 2097152, "VTCM budget")
    require(
        {(r["cols"], r["rate"]) for r in probes}
        == {(n, r) for n in (1152, 2304) for r in range(4, 9)},
        "rate coverage",
    )
    require(
        all(
            r["rows"] == 2304 and r["max_error"] == 0 and r["hmx_error"] < 0.002
            for r in probes
        ),
        "expert probes",
    )
    print("Median HVX probe times in microseconds")
    for r in probes:
        print(r["key"], r["rate"], statistics.median(x[0] for x in r["dsp_wall_us"]))
    _, base, draft = rows("target")
    require(
        base["depth"] == 0 and draft["depth"] == 2 and draft["attempted"] > 0,
        "draft coverage",
    )
    require(
        base["ids"] == draft["ids"] and base["match"] and draft["match"],
        "token mismatch",
    )
    for r in (base, draft):
        p = r["profile"]
        require(
            p["5"]["calls"] == p["6"]["calls"] == 48 * p["4"]["calls"], "layer counts"
        )
        print(
            f"Depth {r['depth']}   first token {r['ttft']:.2f} s   decode {r['decode_tps']:.3f} tok/s   RMSE {r['rmse']:.4f}"
        )
    (rollback,) = rows("rollback")
    require(
        rollback["forced_rejection"]
        and rollback["rejected_rounds"] >= 1
        and rollback["ids"] == base["ids"][:5],
        "rollback",
    )
    require([r["text"].strip() for r in rows("smoke")] == ["Tokyo", "Paris"], "reload")
    print(f"Short draft decode ratio {draft['decode_tps'] / base['decode_tps']:.2f}x")
    print("HTP evidence checks passed")


if __name__ == "__main__":
    report()
