"""Measure expanded expert reuse with frozen selection and held-out prompts."""

import json
import time

import numpy as np
from image import root
from resident import expand_hot
from run import HTP, Ghost, Layout


def evaluate(g, prompt):
    g.routes.clear()
    ids, stats, logits = g.generate(prompt, 3)
    return ids, stats, logits, g.routes.copy()


def run():
    ref = np.load(root / "reference.npz")
    layout = Layout(128, "fp32", False)
    with HTP(layout.mib) as s:
        g = Ghost(s, layout=layout, resident=1500)
        prompts = {"selection": ref["prompt"].tolist()}
        for name, text in [
            ("geography", "The capital of Japan is"),
            ("math", "The square root of 144 is"),
            ("code", "def fibonacci(n):\n    "),
        ]:
            prompts[name] = g.tok.encode(text, add_special_tokens=False).ids
        baseline = {name: evaluate(g, prompt) for name, prompt in prompts.items()}
        if baseline["selection"][0] != ref["ids"][:3].tolist():
            raise RuntimeError("reference mismatch")
        # Discard all held-out route counts before choosing any weights.
        g.routes = baseline["selection"][3].copy()
        start = time.monotonic()
        count = expand_hot(g, 48)
        if not count:
            raise RuntimeError("no expanded bank available")
        setup = time.monotonic() - start
        results = {}
        for name, prompt in prompts.items():
            ids, cold, logits, routes = baseline[name]
            out, warm, actual, observed = evaluate(g, prompt)
            np.testing.assert_array_equal(logits, actual)
            if out != ids or routes != observed:
                raise RuntimeError(f"expanded expert mismatch on {name}")
            results[name] = {
                "cold": cold,
                "warm": warm,
                "ids": ids,
                "hits": sum(routes[k] for k in g.hot),
                "selections": routes.total(),
                "speedup": cold["seconds"] / warm["seconds"],
            }
        print(json.dumps({"hot": count, "seconds": setup, "cases": results}))


if __name__ == "__main__":
    run()
