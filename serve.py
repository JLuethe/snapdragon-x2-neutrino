"""Loopback, serialized, greedy OpenAI-compatible subset."""

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from jinja2.sandbox import ImmutableSandboxedEnvironment

from session import Session, root

MODEL_ID = "Jpluethe/Neutrino-2-X2"


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "owned_by": MODEL_ID.split("/")[0],
                        }
                    ],
                }
            )
        else:
            self.send_error(404)

    def do_POST(self):
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("invalid request size")
            req = json.loads(self.rfile.read(size))
            if (
                not isinstance(req, dict)
                or req.get("stream")
                or req.get("temperature", 0) != 0
                or req.get("n", 1) != 1
                or req.get("tools")
            ):
                raise ValueError(
                    "only single greedy non-streaming requests are supported"
                )
            if chat:
                messages = req["messages"]
                if (
                    not isinstance(messages, list)
                    or not messages
                    or any(
                        not isinstance(m, dict)
                        or m.get("role") not in ("system", "user", "assistant")
                        or not isinstance(m.get("content"), str)
                        for m in messages
                    )
                ):
                    raise ValueError("expected text messages")
                prompt = self.server.template.render(
                    messages=messages,
                    enable_thinking=False,
                    reasoning_effort="none",
                    add_generation_prompt=True,
                )
            else:
                prompt = req["prompt"]
            if not isinstance(prompt, str):
                raise TypeError("expected string prompt")
            session = self.server.session
            ids = session.encode(prompt)
            tokens, stats = session.generate(
                ids,
                int(req.get("max_completion_tokens", req.get("max_tokens", 32))),
                self.server.depth,
            )
            text = session.tok.decode(tokens, skip_special_tokens=True)
            choice = {
                "index": 0,
                "finish_reason": "stop" if tokens[-1] in (200006, 200010) else "length",
            }
            if chat:
                choice["message"] = {"role": "assistant", "content": text}
            else:
                choice["text"] = text
            self.send(
                {
                    "id": "cmpl-" + uuid.uuid4().hex,
                    "object": "chat.completion" if chat else "text_completion",
                    "created": int(time.time()),
                    "model": MODEL_ID,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": len(tokens),
                        "total_tokens": len(ids) + len(tokens),
                    },
                    "metrics": stats,
                }
            )
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.send(
                {"error": {"message": str(exc), "type": "invalid_request_error"}}, 400
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--layout", choices=["int8", "packed", "index16"], default="int8")
    ap.add_argument("--draft", type=int, choices=range(17), default=0)
    ap.add_argument("--threads", type=int, default=12, choices=range(1, 19))
    args = ap.parse_args()
    source = (root / "chat_template.jinja").read_text()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.template = ImmutableSandboxedEnvironment().from_string(
            source.replace("{%- generation -%}", "").replace(
                "{%- endgeneration -%}", ""
            )
        )
        server.session = Session(args.layout, args.threads)
        server.depth = args.draft
        try:
            server.serve_forever()
        finally:
            server.session.close()
