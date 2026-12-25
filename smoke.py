"""Local integration test. Requires the converted INT8 file and original tokenizer."""

import json
import subprocess
import time
import urllib.request as http
from contextlib import closing
from socket import socket


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    with http.urlopen(
        f"http://127.0.0.1:{port}/v1/{path}", data=data, timeout=120
    ) as r:
        return json.load(r)


with closing(socket()) as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
process = subprocess.Popen(["./fast", "serve", "--port", str(port)])
try:
    for attempt in range(100):
        if process.poll() is not None:
            raise RuntimeError("server stopped")
        try:
            request("models")
            break
        except OSError:
            time.sleep(0.1)
    else:
        raise TimeoutError
    tests = [
        "The capital of France is",
        "The capital of Japan is",
        "The capital of France is",
    ]
    for i, prompt in enumerate(tests):
        reply = request("completions", {"prompt": prompt, "max_tokens": 4})
        print(reply, flush=True)
        word = "Tokyo" if i == 1 else "Paris"
        assert word in reply["choices"][0]["text"]
        if i:
            assert reply["metrics"]["cached"] >= 2
    for i in range(2):
        reply = request(
            "chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "What is 7 times 8? Answer with only the number.",
                    }
                ],
                "max_tokens": 6,
            },
        )
        print(reply, flush=True)
        assert "56" in reply["choices"][0]["message"]["content"]
        if i:
            assert reply["metrics"]["cached"] == reply["usage"]["prompt_tokens"]
finally:
    process.terminate()
    process.wait(timeout=10)
