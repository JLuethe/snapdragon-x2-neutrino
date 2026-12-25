"""Compare next-token text to a separately loaded llama.cpp base GGUF."""

import argparse
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from tokenizers import Tokenizer

from parity import prompts, root


def run(port):
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            with urlopen(base + "/health", timeout=3) as response:
                if response.status == 200:
                    break
        except URLError:
            time.sleep(1)
    else:
        raise TimeoutError("llama-server unavailable")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
    for i, (category, text) in enumerate(prompts()):
        if i % 10 and i not in (35, 53):
            continue
        with np.load(root / "parity-eora" / f"{i:03}.npz") as data:
            np.testing.assert_array_equal(
                tokenizer.encode(text, add_special_tokens=False).ids, data["ids"]
            )
            top = int(data["cpu"].argmax())
            decoded = tokenizer.decode([top], skip_special_tokens=False)
        request = Request(
            base + "/completion",
            data=json.dumps(
                {
                    "prompt": text,
                    "n_predict": 1,
                    "temperature": 0,
                    "cache_prompt": False,
                    "return_tokens": True,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            out = json.load(response)
        if out["tokens_predicted"] != 1:
            raise ValueError("unexpected completion length")
        print(
            json.dumps(
                {
                    "case": i,
                    "category": category,
                    "same_text": out["content"] == decoded,
                    "base_tokens": out.get("tokens"),
                    "cpu_token": top,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18236)
    run(parser.parse_args().port)
