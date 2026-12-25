"""Compare reasoning settings and greedy prefixes without changing pilot scoring."""

import argparse
import json
import re
from decimal import Decimal

from quality import dataset

BUDGETS = (160, 512, 1024, 2048)
MODEL, TEXT, EOS, THINK, END = 200001, 200004, 200006, 200008, 200010


def boxed(text):
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    start += len(marker)
    depth = 1
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start:i]
    return None


def number(text):
    final = boxed(text)
    if final is None:
        if r"\boxed{" in text:
            return None
        final = text.rsplit("####", 1)[-1].strip().splitlines()
        if not final:
            return None
        final = final[-1]
    match = re.search(
        r"(?<![\d/.,-])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*[%$]*[.\s]*)$",
        final,
    )
    return Decimal(match[1].replace(",", "")) if match else None


def final_ids(ids, thinking):
    # Never grade numbers from a reasoning span.
    start = None if thinking else 0
    for i, t in enumerate(ids):
        if t == THINK:
            start = None
        elif t == TEXT:
            start = i + 1
        elif t == EOS or (t == END and start is not None):
            return ([] if start is None else ids[start:i]), True
    return ([] if start is None else ids[start:]), False


def evaluate(model, prompt, effort, answer, case, max_budget):
    ids = model.encode(prompt)
    cap = min(max_budget, len(model.taps) - len(ids))
    if cap <= 0:
        raise ValueError("prompt too long")
    model.prefill(ids, False)
    state = model.taps[len(ids) - 1]
    generated = []
    in_text = effort == "none"
    for j in range(cap):
        tok = int(model.m.head(state).argmax())
        generated.append(tok)
        if tok == TEXT:
            in_text = True
        if tok == THINK:
            in_text = False
        if tok == EOS or (tok == END and in_text) or j + 1 == cap:
            break
        state = model.m.forward([tok], len(ids) + j)[0]
    for budget in BUDGETS:
        if budget > max_budget:
            break
        current = generated[:budget]
        final, ended = final_ids(current, effort != "none")
        parsed = number(model.tok.decode(final, skip_special_tokens=True))
        verdict = (
            "truncated"
            if not ended
            else "malformed"
            if parsed is None
            else "correct"
            if parsed == answer
            else "incorrect"
        )
        yield {
            "case": case,
            "effort": effort,
            "budget": budget,
            "available": min(cap, budget),
            "tokens": len(current),
            "stop": current[-1] if ended else None,
            "verdict": verdict,
        }


def run(limit, max_budget):
    from decode import chat
    from evaluation_guard import PacedGuard
    from session import Session, root

    model = Session(threads=3, batch=8)
    model.m.guard = PacedGuard()
    try:
        config = json.loads((root / "config.json").read_text())
        if config["eos_token_id"] != EOS:
            raise ValueError("unexpected EOS")
        markers = "<|message_model|><|content_text|><|content_model_end_sampling|><|content_thinking|><|end_message|>"
        if model.encode(markers) != [MODEL, TEXT, EOS, THINK, END]:
            raise ValueError("unexpected special token mapping")
        for case, row in dataset("gsm", root / "evaluation", limit):
            for effort in ("none", "medium"):
                prompt = chat(
                    root, row["question"] + "\nGive only the final number.", effort
                )
                if (
                    model.encode(prompt)
                    != model.tok.encode(prompt, add_special_tokens=True).ids
                ):
                    raise ValueError("automatic special tokens differ")
                answer = Decimal(
                    row["answer"].split("####")[-1].strip().replace(",", "")
                )
                for result in evaluate(model, prompt, effort, answer, case, max_budget):
                    print(json.dumps(result), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=2048)
    args = parser.parse_args()
    run(args.limit, args.budget)
