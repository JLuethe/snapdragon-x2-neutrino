import argparse
import sys

from decode import chat
from session import Session, root

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--layout", choices=["int8", "index16", "packed"], default="int8")
ap.add_argument("--chat", action="store_true")
ap.add_argument("--sdot", action="store_true", help="approximate 8-bit activations")
ap.add_argument("--draft", type=int, choices=range(17), default=0)
ap.add_argument("-n", type=int, default=32)
args = ap.parse_args()
s = Session(args.layout, approx=args.sdot)
try:
    prompt = chat(root, args.prompt) if args.chat else args.prompt
    text, n, m, stats = s.complete(prompt, args.n, args.draft)
    print(text)
    print(
        f"{n} prompt, {m} generated, first token {stats['ttft']:.3f}s, {stats['tps']:.2f} tok/s, accepted {stats['accepted']}/{stats['attempted']}, peak {s.m.guard.peak:.1f} C",
        file=sys.stderr,
    )
finally:
    s.close()
