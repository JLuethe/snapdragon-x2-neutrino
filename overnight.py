"""Local read-only dashboard. Does not open an inference session or listen on a port."""

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

from npu.progress import load, progress


def capture_rows(path):
    if not path.exists():
        return []
    # Some systemd units combine Python runtime diagnostics and stdout.
    return [
        json.loads(line)
        for line in path.read_bytes().splitlines(keepends=True)
        if line.startswith(b"{") and line.endswith(b"\n")
    ]


def summary(folder):
    p = progress(folder)
    root = folder.parent
    values = [
        ("Original prompt tokens", p.get("tokens", 0)),
        ("Original prefill tok/s", round(p.get("tps", 0), 3)),
        ("Peak °C", p.get("peak", "pending")),
        ("Draft trials", f"{p['draft_cases']} / 72"),
        (
            "Draft token mismatches",
            len(p["mismatches"]) if p["draft_cases"] else "pending",
        ),
    ]
    for label, records in [
        ("Original", p["retrieval"]),
        ("Corrected", load(folder / "corrected.jsonl")),
        ("INT4 extended", load(folder / "extended.jsonl")),
    ]:
        for item in records:
            if "length" in item:
                values.append(
                    (f"{label} • {item['length']} tokens", f"rank {item['rank']}")
                )
        if records and "tokens" in records[-1]:
            values.append((f"{label} • in progress", records[-1]["tokens"]))
    for key in ["wide", "controls", "profile", "verify", "native-server"]:
        values.append((key + " records", len(load(folder / f"{key}.jsonl"))))
    for name, rows, field in [
        ("CPU", capture_rows(root / "parity.jsonl"), "cpu_python"),
        ("NPU", load(folder / "parity.jsonl"), "npu_python"),
    ]:
        values.append(
            (
                f"{name} vs Python • top token",
                f"{sum(r[field]['top1_match'] for r in rows)} / {len(rows)}"
                if rows
                else "pending",
            )
        )
        if rows:
            values.append(
                (
                    f"{name} • mean total variation",
                    round(
                        sum(r[field]["total_variation"] for r in rows) / len(rows), 4
                    ),
                )
            )
    for label, file in [
        ("Original CPU", "route-control.jsonl"),
        ("Corrected CPU", "route-corrected.jsonl"),
    ]:
        rows = [r for r in load(root / file) if not r["approx"]]
        if rows:
            values.append(
                (
                    label + " • exact expert sets",
                    f"{sum(r['exact_sets'] for r in rows)} / {sum(r['visits'] for r in rows)}",
                )
            )
    for row in load(root / "eora-layouts.jsonl"):
        values.append(
            (row["layout"] + " • seven-position logit RMSE", round(row["rmse"], 7))
        )
    for row in load(folder / "visits.jsonl"):
        values.append(
            (
                f"{row['backend']} • probe {row['case']} • first hidden Δ > 1% (token, visit)",
                row["states"]["hidden"]["first_token_visit"] or "none",
            )
        )
    for suite, group in (
        p["quality"].get("full-quality", {}).get("by_suite_and_budget", {}).items()
    ):
        for budget, g in group.items():
            values.append(
                (
                    f"{suite} • {budget} token limit",
                    f"{g['correct']} / {g['cases']} correct · {g['without_eos']} without EOS",
                )
            )
    counts = Counter(
        (r["effort"], r["budget"], r["verdict"]) for r in load(root / "reasoning.jsonl")
    )
    for (effort, budget, verdict), n in sorted(counts.items()):
        values.append((f"{effort} • {budget} tokens • {verdict}", n))
    return values


def update(folder):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    values = summary(folder)
    rows = "".join(
        f"<tr><th>{escape(k)}</th><td>{escape(str(v))}</td></tr>" for k, v in values
    )
    html = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="60">
<title>Ghostdrake · Overnight results</title><style>
body{{font:16px system-ui;color:#d8e2ee;background:#0e1722;margin:5% auto;padding:0 1rem;max-width:52rem}}
h1,td{{color:#66e4ce}}table{{width:100%;border-collapse:collapse}}th,td{{padding:.65rem;text-align:left;border-bottom:1px solid #344556}}th{{font-weight:400}}td{{text-align:right;font-variant-numeric:tabular-nums}}p{{color:#aabfd6}}</style>
<h1>Ghostdrake / X2</h1><p>{now} · {escape(folder.name)}</p>
<p>Partial results. The original retrieval sequence repeats an unanswered question. Corrected runs replace earlier questions with filler.</p><table>{rows}</table>"""
    for name, data in [
        ("overnight.html", html),
        (
            "overnight.md",
            f"# Ghostdrake · {now}\n\n" + "".join(f"- {k} — {v}\n" for k, v in values),
        ),
    ]:
        tmp = folder / (name + ".tmp")
        tmp.write_text(data)
        tmp.replace(folder / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=lambda t: datetime.fromisoformat(t).timestamp())
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    root = Path(os.getenv("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
    folder = args.folder or max(root.glob("validation-*"))
    while True:
        update(folder)
        if not args.until or time.time() >= args.until:
            break
        time.sleep(min(60, max(0, args.until - time.time())))
