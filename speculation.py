import argparse
import json

from decode import chat
from session import Session, root

parser = argparse.ArgumentParser()
parser.add_argument("--odd", action="store_true")
depths = range(3 if parser.parse_args().odd else 2, 17, 2)
s = Session()
for prompt in [
    "The capital of France is",
    chat(root, "Write a Python function to add two numbers. Return only the code."),
]:
    ids = s.encode(prompt)
    for depth in [0, 0, *depths, "auto"]:
        got, stats = s.generate(
            ids, 20, 4 if depth == "auto" else depth, adaptive=depth == "auto"
        )
        if depth == 0:
            base = got
        print(
            json.dumps(
                dict(prompt=len(ids), depth=depth, match=got == base, ids=got, **stats)
            ),
            flush=True,
        )
        if got != base:
            raise RuntimeError("speculation changed output")
s.close()
