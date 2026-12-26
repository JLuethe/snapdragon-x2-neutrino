"""Host transport for Ghostdrake. All target tensor math is done by the CDSP."""

import argparse
import json
import struct
import sys
import time
from collections import Counter

import numpy as np
from cache_layout import MODES, Layout
from image import Image, M, key
from resident import pin
from session_htp import HTP, attach
from tokenizers import Tokenizer


class Ghost:
    def __init__(self, s, hmx_experts=False, layout=None, resident=0, dma=False):
        layout = layout or Layout()
        self.layout = layout
        if len(s.buf) < layout.mib * M:
            raise ValueError("insufficient HTP arena")
        self.s = s
        self.file = Image()
        self.tok = Tokenizer.from_str(
            self.file["tokenizer"].tobytes().decode()
        ).compile()
        self.ctl = s.buf[:4096].view("i4")
        self.ctl[54] = 0
        self.ctl[44] = 0
        self.ctl[32] = int(hmx_experts)
        self.trace = []
        self.pos = self.batch_start = self.draft_pos = 0
        global_data = self.file["global"]
        fields = {
            a: (b, c)
            for a, b, c in struct.iter_unpack(
                "<III",
                global_data[4 : 4 + 12 * int.from_bytes(global_data[:4], "little")],
            )
        }

        def field(name, t):
            off, n = fields[key(name)]
            return global_data[off : off + n].view(t)

        self.tier = field("embed.tier_of_tok", "u1")
        self.row = field("embed.row_of_tok", "u4")
        self.ctl[33:37] = [
            layout.initial,
            *MODES[layout.mode],
            (2 if layout.draft_int8 and layout.draft else int(layout.draft)),
        ]
        self.ctl[46:49] = [layout.context, *layout.global_bits]
        self.ctl[50] = layout.recent
        self.capacity = layout.initial
        if layout.paged and resident:
            raise ValueError("paged mode reserves extra banks for KV")
        self.send(len(s.buf) - 1168 * M, global_data)
        self.call(3, len(global_data))
        if self.ctl[37] != layout.size:
            raise RuntimeError("cache layout mismatch, rebuild ./htp build")

        self.dense, self.packed = set(), set()
        self.hot = set()
        self.routes = Counter()
        self.bank_count = 0
        self.visits = []
        self.pinned = pin(self, resident) if resident else 0
        self.dma = dma
        if dma:
            self.call(24, 0)

    def send(self, off, data):
        if not self.s.addr:
            raise RuntimeError("session closed")
        self.s.buf[off : off + len(data)] = data
        return off + len(data)

    def call(self, op, n):
        if not self.s.addr:
            raise RuntimeError("session closed")
        self.ctl[0] = n
        dsp, wall = self.s.run(op, 4096)
        self.trace.append([op, n, dsp, wall])

    def embed(self, b, t):
        if not 0 <= t < 200058:
            raise ValueError("token")
        tier = int(self.tier[t])
        row = int(self.row[t])
        name = ["q4_", "q3_", "tail", "t0_w"][tier]
        n = 2304 * [2, 2, 1, 4][tier]
        data = self.file["embed." + name][row * n : row * n + n]
        if len(data) != n:
            raise ValueError("bad embedding")
        self.send(M + 9216 * b, data)

    def grow(self, end):
        while self.capacity < end:
            self.s.check()
            bank = attach(self.s, self.layout.page_bytes)
            if bank is None:
                raise MemoryError("CDSP could not map the next KV page")
            self.ctl[1] = self.capacity // 4096 - 1
            self.call(20, 0)
            self.capacity += 4096
            if self.ctl[49] != self.capacity:
                raise RuntimeError("KV page registration failed")

    def forward(self, ids, pos=None, verbose=False):
        if pos is None:
            pos = self.pos
        if (
            pos not in (0, self.pos)
            or not 0 < len(ids) <= 17
            or pos + len(ids) > self.layout.context
        ):
            raise ValueError("context limit")
        if not self.s.addr:
            raise RuntimeError("session closed")
        self.grow(pos + len(ids))
        self.ctl[1:3] = [pos, len(ids)]
        self.ctl[4 : 4 + len(ids)] = ids
        for b, t in enumerate(ids):
            self.embed(b, t)
        self.call(4, len(ids) * 9216)
        visits = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        chained = False
        for v, i in enumerate(visits):
            start = time.perf_counter_ns()
            self.s.check()
            dense = 0
            if not chained:
                if i not in self.dense:
                    data = self.file[str(i)]
                    dense = len(data)
                    if dense >= 95 * M:
                        raise ValueError("oversized layer")
                    self.send(M, data)
                self.call(5, dense)
            inval, attention = map(int, self.ctl[42:44])
            cycles = int(self.ctl[57]) & 0xFFFFFFFF
            if getattr(self, "route_probe", None):
                self.route_probe(self.ctl[64 : 64 + 8 * len(ids)].copy().reshape(-1, 8))
            experts = sorted(set(self.ctl[64 : 64 + 8 * len(ids)].tolist()))
            if not 8 <= len(experts) <= 128 or min(experts) < 0 or max(experts) >= 128:
                raise RuntimeError("invalid routes")
            at = 96 * M
            if getattr(self, "adaptive", None) is not None:
                self.adaptive.fill(self, i, experts)
            elif i not in self.packed:
                self.routes.update((i, e) for e in experts)
                for kind in ["gu", "dn"]:
                    for e in experts:
                        if (i, e) in self.hot:
                            continue
                        data = self.file[f"L{i:02}.{kind}{e}"]
                        if at + len(data) >= 352 * M:
                            raise ValueError("oversized expert set")
                        at = self.send(at, data)
            probe = getattr(self, "state_probe", None)
            chained = probe is None and v < 47 and visits[v + 1] in self.dense
            cache = getattr(self, "adaptive", None)
            if chained and cache is not None and cache.executor is not None:
                future = cache.executor.submit(cache.prefetch, self, visits[v + 1], i)
                try:
                    self.call(18, 0)
                finally:
                    future.result()
            else:
                self.call(18 if chained else 6, at - 96 * M)
            if probe is not None:
                self.ctl[1] = v
                self.call(29, 0)
                size = len(ids) * (7 * 2304 + 2048) * 4
                if self.ctl[52] != size:
                    raise RuntimeError("unexpected snapshot length")
                probe(self.s.buf[M : M + size].view("f4").copy().reshape(len(ids), -1))
                self.ctl[1] = pos
            self.visits.append(
                [
                    pos,
                    len(ids),
                    v,
                    i,
                    dense,
                    at - 96 * M,
                    len(experts),
                    inval,
                    attention,
                    int(self.ctl[40]),
                    int(self.ctl[41]),
                    (time.perf_counter_ns() - start) / 1000,
                    cycles,
                    int(self.ctl[56]) & 0xFFFFFFFF,
                ]
            )
            if verbose and (v < 3 or v % 6 == 5):
                print(
                    v,
                    len(experts),
                    self.trace[-2:],
                    self.s.peak,
                    file=sys.stderr,
                    flush=True,
                )
        self.batch_start = pos
        self.pos = pos + len(ids)

    def head(self, pos):
        if not self.batch_start <= pos < self.pos:
            raise ValueError(pos)
        if not self.s.addr:
            raise RuntimeError("session closed")
        self.ctl[1] = pos
        self.call(7, 0)
        logits = self.s.buf[4096 : 4096 + 4 * 200058].view("f4").copy()
        if not np.isfinite(logits).all() or logits.argmax() != self.ctl[3]:
            raise RuntimeError("invalid logits")
        return int(self.ctl[3]), logits

    def propose(self, token, n):
        if not (self.layout.draft and self.file.draft):
            raise ValueError("HTP image has no EAGLE draft")
        if not self.s.addr:
            raise RuntimeError("session closed")
        self.ctl[1:3] = [self.draft_pos, self.pos]
        self.s.check()
        self.call(9, 0)
        self.draft_pos = self.pos
        out = []
        for j in range(n):
            self.embed(0, token)
            self.ctl[1:3] = [token, j]
            self.s.check()
            self.call(10, 9216)
            token = int(self.ctl[3])
            out.append(token)
        return out

    def generate(self, ids, count=1, depth=0, verbose=False):
        if (
            not ids
            or not 1 <= count <= self.layout.context - len(ids)
            or not 0 <= depth <= 16
        ):
            raise ValueError("invalid length")
        if depth and not (self.file.draft and self.layout.draft):
            raise ValueError("HTP image has no EAGLE draft")
        self.pos = self.draft_pos = 0
        self.trace.clear()
        self.visits.clear()
        start = time.perf_counter()
        for i in range(0, len(ids), 17):
            self.forward(ids[i : i + 17], verbose=verbose)
            if depth and self.pos < len(ids):
                self.ctl[1:3] = [self.draft_pos, self.pos]
                self.s.check()
                self.call(9, 0)
                self.draft_pos = self.pos
        pre = time.perf_counter()
        token, first_logits = self.head(self.pos - 1)
        out = [token]
        first = time.perf_counter()
        attempted = accepted = rounds = rejects = 0
        while len(out) < count and token not in (200006, 200010):
            n = min(depth, count - len(out) - 1)
            seq = [token]
            if n:
                seq.extend(self.propose(token, n))
                attempted += n
                rounds += 1
            begin = self.pos
            self.forward(seq)
            for j in range(len(seq)):
                token, _ = self.head(begin + j)
                out.append(token)
                if j == n or token != seq[j + 1] or token in (200006, 200010):
                    if j < n and token != seq[j + 1]:
                        rejects += 1
                    # The next forward writes from this position. KV and convolution
                    # readers only inspect positions through their current input.
                    self.pos = begin + j + 1
                    if j < n:
                        self.ctl[1] = self.pos
                        self.call(13, 0)
                    break
                accepted += 1
        end = time.perf_counter()
        by_op = {}
        for op, n, dsp, wall in self.trace:
            rec = by_op.setdefault(
                op, {"calls": 0, "bytes": 0, "dsp_us": 0, "rpc_us": 0}
            )
            rec["calls"] += 1
            rec["bytes"] += n
            rec["dsp_us"] += dsp
            rec["rpc_us"] += wall
        stats = {
            "dma": self.dma,
            "pinned_bytes": self.pinned,
            "draft_int8": self.layout.draft and self.layout.draft_int8,
            "dense_layers": len(self.dense),
            "expert_layers": len(self.packed),
            "context": self.layout.context,
            "kv": self.layout.mode,
            "global_kv": self.layout.global_mode or self.layout.mode,
            "target_kv_bytes": self.layout.storage(self.capacity),
            "depth": depth,
            "prompt": len(ids),
            "tokens": len(out),
            "prefill_tps": len(ids) / (pre - start),
            "ttft": first - start,
            "decode_tps": (len(out) - 1) / max(1e-9, end - first),
            "seconds": end - start,
            "attempted": attempted,
            "accepted": accepted,
            "rejected_rounds": rejects,
            "rounds": rounds,
            "peak": self.s.peak,
            "profile": by_op,
        }
        return out, stats, first_logits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="The capital of France is")
    ap.add_argument("-n", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--draft", type=int, choices=range(17), default=0)
    ap.add_argument("--hmx-experts", action="store_true")
    ap.add_argument("--kv", choices=MODES, default="fp16")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument(
        "--resident", type=int, default=0, help="extra MiB for persistent weights"
    )
    ap.add_argument("--draft-int8", action="store_true")
    ap.add_argument("--paged", action="store_true")
    ap.add_argument("--global-kv", choices=MODES)
    ap.add_argument("--recent-fp16", type=int, default=0)
    ap.add_argument("--dma", action="store_true")
    ap.add_argument(
        "--tuning-results", help="Select from a verified ./htp tune --wide JSONL"
    )
    ap.add_argument("--precision-results", help="Apply a validated lab precision run")
    args = ap.parse_args()
    precision = 0
    if args.precision_results:
        from selection import validated_precision
        from session_htp import build

        if (
            build.name != "lab"
            or args.hmx_experts
            or args.dma
            or args.draft
            or args.tuning_results
            or args.paged
            or args.kv != "fp32"
            or args.global_kv
            or args.recent_fp16
            or args.context != 128
            or args.resident != 2100
        ):
            ap.error(
                "use ./htp precision DIR with the measured FP32 cache configuration"
            )
        try:
            precision = validated_precision(
                args.precision_results, build / "libghosthtp_skel.so"
            )
        except (OSError, ValueError, TypeError, KeyError) as e:
            ap.error(str(e))
    flags = 0
    if args.tuning_results:
        from selection import build_id, select_flags

        if args.hmx_experts or args.dma:
            ap.error("wide measurements cover staged HVX without DMA")
        try:
            with open(args.tuning_results) as stream:
                flags = select_flags(list(map(json.loads, stream)), build_id())
        except (OSError, ValueError, KeyError, TypeError) as e:
            ap.error(str(e))
    try:
        layout = Layout(
            args.context,
            args.kv,
            bool(args.draft),
            args.draft_int8,
            args.paged,
            args.global_kv,
            args.recent_fp16,
        )
    except ValueError as e:
        ap.error(str(e))
    with HTP(layout.mib) as s:
        m = Ghost(s, args.hmx_experts, layout, args.resident, args.dma)
        if precision:
            m.ctl[1] = precision
            m.call(31, 0)
        if flags:
            m.ctl[1] = flags
            m.call(28, 0)
        ids = m.tok.encode(args.prompt, add_special_tokens=False).ids
        out, stats, _ = m.generate(ids, args.n, args.draft, args.verbose)
        stats["tuning"] = flags
        stats["precision"] = precision
        print(m.tok.decode(out, skip_special_tokens=True))
        print(json.dumps(stats), file=sys.stderr)
