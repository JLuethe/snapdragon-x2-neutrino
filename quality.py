"""Reproducible greedy diagnostics. Never execute completions outside the sandbox."""

import argparse
import json
import re
import subprocess
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

ENGINE_VERSION = "rotated-eora-v1"

SETS = {
    "gsm": ("openai/gsm8k", "main", "test"),
    "math": ("HuggingFaceH4/MATH-500", "default", "test"),
    "human": ("openai/openai_humaneval", "openai_humaneval", "test"),
    "mgsm": ("juletxara/mgsm", "es", "test"),
    "ifeval": ("google/IFEval", "default", "train"),
}


def dataset(name, root, count):
    ds, cfg, split = SETS[name]
    for offset in range(0, count, 50):
        path = root / f"{name}-{offset}.json"
        if not path.exists():
            query = urlencode(
                {
                    "dataset": ds,
                    "config": cfg,
                    "split": split,
                    "offset": offset,
                    "length": 50,
                }
            )
            with urllib.request.urlopen(
                "https://datasets-server.huggingface.co/rows?" + query, timeout=60
            ) as response:
                data = response.read()
            json.loads(data)
            path.write_bytes(data)
        page = json.loads(path.read_bytes())
        for row in page["rows"]:
            if row["row_idx"] < count:
                if row["truncated_cells"]:
                    raise ValueError("truncated dataset")
                yield row["row_idx"], row["row"]
        if offset + 50 >= page["num_rows_total"]:
            break


def sandbox(source):
    # No model files, user home, network or host writable paths in this namespace.
    cmd = [
        "prlimit",
        "--cpu=3",
        "--as=268435456",
        "--fsize=0",
        "--",
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
        "--cap-drop",
        "ALL",
        "--",
        "/usr/bin/prlimit",
        "--nproc=12",
        "--",
        "/usr/bin/python",
        "-I",
        "-S",
        "-",
    ]
    try:
        return (
            subprocess.run(
                cmd,
                input=source.encode(),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
            ).returncode
            == 0
        )
    except subprocess.TimeoutExpired:
        return False


def grade(name, row, text):
    if name == "human":
        body = text.split("\n\n\n")[0].split("```")[0]
        return sandbox(
            row["prompt"]
            + body
            + "\n"
            + row["test"]
            + "\ncheck("
            + row["entry_point"]
            + ")\n"
        )
    if name == "ifeval":
        if not text.strip():
            return False
        return (
            "," not in text
            if row["instruction_id_list"] == ["punctuation:no_comma"]
            else text.islower()
        )
    if name == "math":
        return re.sub(r"\s", "", text.strip().strip("$")) == re.sub(
            r"\s", "", row["answer"]
        )
    expected = (
        row["answer"].split("####")[-1].strip()
        if name == "gsm"
        else str(row["answer_number"])
    )
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return bool(nums) and float(nums[-1]) == float(expected.replace(",", ""))


def run(args):
    import numpy as np

    from decode import chat
    from evaluation_guard import PacedGuard
    from session import Session, root

    cache = root / "evaluation"
    cache.mkdir(exist_ok=True)
    if not sandbox("assert 1") or sandbox("assert False"):
        raise RuntimeError("sandbox unavailable")
    previous = {}
    if args.resume:
        for line in args.resume.read_text().splitlines():
            row = json.loads(line)
            if "case" in row:
                if row.get("engine") != ENGINE_VERSION:
                    raise ValueError("incompatible evaluation engine")
                if row.get("budget") != args.tokens:
                    raise ValueError("mismatched completion budget")
                previous[(row["suite"], row["case"])] = row
    model = Session(threads=6, batch=8)
    model.m.guard = PacedGuard()
    try:
        ids = model.encode(
            "The quick brown fox jumps over the lazy dog. The fox runs into the forest."
        )
        taps = model.m.forward(ids[:-1], 0)
        losses = []
        for tap, target in zip(taps, ids[1:], strict=True):
            logits = model.m.head(tap).astype("d")
            losses.append(np.logaddexp.reduce(logits) - logits[target])
        print(
            json.dumps(
                {
                    "suite": "text_probe",
                    "tokens": len(losses),
                    "perplexity": float(np.exp(np.mean(losses))),
                }
            ),
            flush=True,
        )
        for name in args.suites:
            passed = total = skips = 0
            for i, row in dataset(name, cache, args.limit):
                if name == "ifeval" and row["instruction_id_list"] not in (
                    ["punctuation:no_comma"],
                    ["change_case:english_lowercase"],
                ):
                    skips += 1
                    continue
                if (name, i) in previous:
                    saved = previous[(name, i)]
                    total += 1
                    passed += int(saved["correct"])
                    print(json.dumps(saved), flush=True)
                    continue
                if name == "human":
                    prompt = row["prompt"]
                else:
                    question = row.get(
                        "problem", row.get("question", row.get("prompt"))
                    )
                    suffix = {
                        "gsm": "\nGive only the final number.",
                        "math": "\nReturn only the final LaTeX answer without delimiters.",
                        "mgsm": "\nResponde solo con el número final.",
                        "ifeval": "",
                    }[name]
                    prompt = chat(root, question + suffix)
                tokens = model.encode(prompt)
                if len(tokens) >= 2048:
                    skips += 1
                    continue
                out, _ = model.generate(
                    tokens, min(args.tokens, 2048 - len(tokens)), reuse=False
                )
                text = model.tok.decode(out, skip_special_tokens=True)
                result = grade(name, row, text)
                total += 1
                passed += int(result)
                print(
                    json.dumps(
                        {
                            "suite": name,
                            "case": i,
                            "engine": ENGINE_VERSION,
                            "budget": args.tokens,
                            "correct": result,
                            "tokens": len(out),
                            "eos": out[-1] in [200006, 200010],
                        }
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    {
                        "suite": name,
                        "evaluated": total,
                        "skipped": skips,
                        "correct": passed,
                        "score": passed / total if total else None,
                    }
                ),
                flush=True,
            )
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--suites", nargs="+", choices=SETS, default=list(SETS))
    run(parser.parse_args())
