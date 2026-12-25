"""Loopback OpenAI-compatible greedy streaming with one resident CDSP session."""

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from image import root
from jinja2.sandbox import ImmutableSandboxedEnvironment
from native_v81 import Native
from run import HTP, Ghost, Layout
from selection import build_id, select_flags, select_strategy

MODEL = "Jpluethe/Neutrino-2-X2"


class Handler(BaseHTTPRequestHandler):
    def send(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.send(
            {
                "object": "list",
                "data": [
                    {"id": MODEL, "owned_by": MODEL.split("/")[0], "object": "model"}
                ],
            }
        )

    def do_POST(self):
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self.send_error(404)
        started = False

        def sse(payload):
            self.wfile.write(b"data: " + payload + b"\n\n")
            self.wfile.flush()

        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 262144:
                raise ValueError("invalid body length")
            req = json.loads(self.rfile.read(n))
            if (
                not isinstance(req, dict)
                or req.get("model", MODEL) != MODEL
                or req.get("temperature", 0) != 0
                or req.get("n", 1) != 1
                or req.get("tools")
                or req.get("stop")
            ):
                raise ValueError(
                    "expected a single greedy request without tools or custom stops"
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
                    raise ValueError("invalid messages")
                prompt = self.server.template.render(
                    messages=messages,
                    enable_thinking=False,
                    reasoning_effort="none",
                    add_generation_prompt=True,
                )
            else:
                prompt = req["prompt"]
            if not isinstance(prompt, str):
                raise TypeError("expected text")
            g = self.server.engine
            tok = g.model.tok
            ids = tok.encode(prompt, add_special_tokens=False).ids
            prefix = 0
            if self.server.cache_system and chat and messages[0]["role"] == "system":
                system = self.server.template.render(
                    messages=messages[:1],
                    enable_thinking=False,
                    reasoning_effort="none",
                    add_generation_prompt=False,
                )
                sys_ids = tok.encode(system, add_special_tokens=False).ids
                for x, y in zip(sys_ids, ids[:-1], strict=False):
                    if x != y or prefix >= 1024:
                        break
                    prefix += 1
            count = req.get("max_completion_tokens", req.get("max_tokens", 16))
            stream = req.get("stream", False)
            if (
                type(stream) != bool
                or type(count) != int
                or not ids
                or not 1 <= count <= g.model.layout.context - len(ids)
            ):
                raise ValueError("invalid generation length or stream flag")
            obj = "chat.completion" if chat else "text_completion"
            base = {
                "id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                "object": obj + (".chunk" if chat and stream else ""),
                "model": MODEL,
                "created": int(time.time()),
            }

            def chunk(text, reason=None):
                choice = {"index": 0, "finish_reason": reason}
                if chat:
                    choice["delta"] = {"content": text}
                else:
                    choice["text"] = text
                sse(json.dumps(dict(base, choices=[choice])).encode())

            seen = []
            sent = ""

            def emit(token):
                nonlocal sent
                seen.append(token)
                text = tok.decode(seen, skip_special_tokens=True).rstrip("\ufffd")
                if text.startswith(sent) and text != sent:
                    chunk(text[len(sent) :])
                    sent = text

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                started = True
            out, stats = g.generate(
                ids,
                count,
                self.server.depth,
                tree=self.server.tree,
                prefix=prefix,
                adaptive=self.server.adaptive,
                emit=emit if stream else None,
            )
            reason = "stop" if out[-1] in (200006, 200010) else "length"
            text = tok.decode(out, skip_special_tokens=True)
            if stream:
                chunk(text[len(sent) :], reason)
                sse(b"[DONE]")
            else:
                choice = {"index": 0, "finish_reason": reason}
                if chat:
                    choice["message"] = {"role": "assistant", "content": text}
                else:
                    choice["text"] = text
                self.send(
                    dict(
                        base,
                        choices=[choice],
                        usage={
                            "prompt_tokens": len(ids),
                            "completion_tokens": len(out),
                            "total_tokens": len(out) + len(ids),
                        },
                        metrics=stats,
                    )
                )
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            err = {"error": {"message": str(exc)}}
            if started:
                sse(json.dumps(err).encode())
            else:
                self.send(err, 500 if isinstance(exc, RuntimeError) else 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--kv", default="balanced")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--resident", type=int, default=2100)
    ap.add_argument("--draft", type=int, choices=range(17), default=0)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--draft-int8", action="store_true")
    ap.add_argument("--cache-system", action="store_true")
    ap.add_argument("--tree", action="store_true")
    ap.add_argument(
        "--strategy-results",
        help="Select ordinary or draft decoding from a complete depths.jsonl",
    )
    ap.add_argument(
        "--tuning-results", help="Select a validated HVX kernel from wide.jsonl"
    )
    a = ap.parse_args()
    flags = 0
    try:
        if a.strategy_results:
            if a.tree or a.adaptive or a.draft:
                ap.error("--strategy-results conflicts with manual draft settings")
            with open(a.strategy_results) as stream:
                a.draft, a.adaptive = select_strategy(list(map(json.loads, stream)))
            a.draft_int8 = bool(a.draft)
        if a.tuning_results:
            with open(a.tuning_results) as stream:
                flags = select_flags(list(map(json.loads, stream)), build_id())
    except (KeyError, OSError, TypeError, ValueError) as exc:
        ap.error(str(exc))
    if a.tree and a.draft != 1:
        ap.error("--tree requires --draft 1")
    layout = Layout(a.context, a.kv, bool(a.draft), a.draft_int8)
    template = (
        (root / "chat_template.jinja")
        .read_text()
        .replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "")
    )
    with (
        HTTPServer(("127.0.0.1", a.port), Handler) as srv,
        HTP(layout.mib) as s,
        Native(Ghost(s, layout=layout, resident=a.resident)) as eng,
    ):
        if a.draft and not eng.model.file.draft:
            raise ValueError("missing draft image")
        if flags:
            eng.model.ctl[1] = flags
            eng.model.call(28, 0)
        print(
            f"HVX setting {flags}, draft depth {a.draft}, adaptive {a.adaptive}",
            flush=True,
        )
        srv.engine = eng
        srv.cache_system = a.cache_system
        srv.tree = a.tree
        srv.depth = a.draft
        srv.adaptive = a.adaptive
        srv.template = ImmutableSandboxedEnvironment().from_string(template)
        print(f"Serving {MODEL} on 127.0.0.1:{a.port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
