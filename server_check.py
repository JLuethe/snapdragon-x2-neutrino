"""Smoke test a local native server on an unused loopback port."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen


def check(htp=False):
    root = Path(os.environ.get("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
    proc = subprocess.Popen(
        ["./htp", "native-serve", "18100"]
        if htp
        else ["./ghostd", str(root / "neutrino-x2-int8.x2"), "18100", "3"]
    )
    url = "http://127.0.0.1:18100/v1/"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("server failed")
            try:
                with urlopen(url + "models", timeout=5) as res:
                    assert json.load(res)["data"][0]["id"] == "Jpluethe/Neutrino-2-X2"
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError()
        for i in range(3):
            data = {"max_tokens": 2, "temperature": 0}
            if i == 1 and htp:
                data["prompt"] = "The capital of France is Paris"
                data["max_tokens"] = 1
            elif i == 2:
                data["messages"] = [
                    {"role": "user", "content": "What is the capital of France?"}
                ]
            else:
                data["prompt"] = "The capital of France is"
            with urlopen(
                Request(
                    url + ("chat/" if i == 2 else "") + "completions",
                    data=json.dumps(data).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=120,
            ) as res:
                result = json.load(res)
                c = result["choices"][0]
                cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
                if i == 1 and htp:
                    assert c["text"] == "." and cached == 6
                elif i < 2:
                    assert c["text"] == " Paris." and cached == 4 * i
                else:
                    assert c["message"]["content"]
                print(
                    json.dumps({"chat": i == 2, "cached": cached, "choice": c}),
                    flush=True,
                )
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--htp", action="store_true")
    check(ap.parse_args().htp)
