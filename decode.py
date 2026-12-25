"""Experimental single-stream Neutrino-2 CPU inference."""

import argparse
import ctypes as ct
import os
import sys
import time
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("OPENBLAS_CORETYPE", "ARMV8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np
from scipy.special import expit, softmax
from tokenizers import Tokenizer

from ghostdrake import inventory

F = np.float32
NF = {}
for bits, levels in {
    3: [0.245117, 0.755859, 1.34375, 2.15234],
    4: [0.128418, 0.387939, 0.656738, 0.942382, 1.25586, 1.61816, 2.06836, 2.73242],
    5: [
        0.065979,
        0.198364,
        0.331787,
        0.467285,
        0.605469,
        0.748046,
        0.895507,
        1.0498,
        1.21289,
        1.3877,
        1.57715,
        1.78809,
        2.0293,
        2.31836,
        2.69141,
        3.26172,
    ],
}.items():
    NF[bits] = np.array([-x for x in levels[::-1]] + levels, "f2").astype(F)


def codebook(lut):
    h = np.arange(65536, dtype=np.uint16)
    h = (h ^ (h >> 8)) * 34997
    h = (h ^ (h >> 7)) * 56109
    h ^= h >> 9
    h = h[:, None]
    lane = np.arange(4)
    values = lut[h & 1023, (lane + (h >> 14)) % 4]
    signs = 1 - 2 * ((h >> (10 + lane)) & 1)
    return np.ascontiguousarray(values * signs / 32, F)


def reference(data, rate, table):
    """MSB-first, with the 16-bit state wrapping every 144 symbols."""
    bits = np.unpackbits(data.reshape(-1, 18 * rate), axis=1)
    circular = np.concatenate([bits[:, rate - 16 :], bits], axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(circular, 16, axis=1)
    return table[windows[:, ::rate] @ (1 << np.arange(15, -1, -1))].reshape(
        len(data), -1
    )


def packed(matrices, rates, x, table, threads):
    batch = len(matrices)
    rows = len(matrices[0])
    x = np.ascontiguousarray(x, F)
    cols = x.shape[-1]
    rates = np.ascontiguousarray(rates, np.int32)
    if (
        rates.shape != (batch,)
        or x.shape != (batch, cols)
        or cols not in (1152, 2304)
        or table.shape != (65536, 4)
        or table.dtype != F
        or not table.flags.c_contiguous
    ):
        raise ValueError("invalid projection inputs")
    for m, r in zip(matrices, rates):
        if (
            r not in range(4, 9)
            or m.dtype != np.uint8
            or not m.flags.c_contiguous
            or m.shape != (rows, cols * int(r) // 32)
        ):
            raise ValueError("invalid packed matrix")
    pointers = (ct.c_void_p * batch)(*(m.ctypes.data for m in matrices))
    y = np.empty((batch, rows), F)
    if not hasattr(packed, "fn"):
        fn = ct.CDLL(str(Path(__file__).with_name("packed.so"))).packed
        p, i = ct.c_void_p, ct.c_int
        fn.argtypes = [p, p, i, i, i, p, p, p, i]
        fn.restype = None
        packed.fn = fn
    packed.fn(
        pointers,
        rates.ctypes.data,
        batch,
        rows,
        cols,
        x.ctypes.data,
        table.ctypes.data,
        y.ctypes.data,
        threads,
    )
    return y


def unpack(data, bits):
    if bits == 4:
        return np.stack((data & 15, data >> 4), -1).reshape(len(data), -1)
    low, high = np.split(data, [32], axis=-1)
    width = bits - 1
    indices = np.arange(8 // width, dtype="u1") * width
    bottom = ((low[..., None] >> indices) & ((1 << width) - 1)).reshape(len(data), -1)
    return bottom | (
        np.unpackbits(high, axis=-1, bitorder="little").reshape(len(data), -1) << width
    )


def dense(payload, scales, cols, bits):
    group = 64 if bits == 5 else 128
    planes = group * bits // 8
    groups = cols // group
    sc = scales.reshape(-1, groups, 32).transpose(0, 2, 1).reshape(-1, groups, 1)
    # Each plane stores a word per lane for 32 consecutive output rows.
    tiles = payload.reshape(-1, groups, planes * 32)
    out = np.empty((len(tiles) * 32, cols), F)
    for start in range(0, len(tiles), 32):
        slab = tiles[start : start + 32]
        pieces = [
            slab[:, :, j * 32 : min(j + 16, planes) * 32].reshape(
                len(slab), groups, 32, -1
            )
            for j in range(0, planes, 16)
        ]
        raw = np.concatenate(pieces, -1).transpose(0, 2, 1, 3).reshape(-1, planes)
        values = NF[bits][unpack(raw, bits)].reshape(-1, groups, group)
        sl = slice(start * 32, (start + len(slab)) * 32)
        out[sl] = (values * sc[sl]).reshape(-1, cols)
    return out


def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


class Model:
    def __init__(self, root, threads):
        self.threads = threads
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
        mac = root / "neutrino-2-mac.weights"
        server = root / "neutrino-2-server.weights"
        with mac.open("rb") as f:
            header, _ = inventory(f)
        with server.open("rb") as f:
            _, rows = inventory(f)
        buf = np.memmap(mac, mode="r", dtype="u1")
        self.t = {
            e["name"]: np.ndarray(e["shape"], e["dtype"], buf, e["offset"])
            for e in header["entries"]
        }
        self.wire = np.memmap(server, mode="r", dtype="u1")
        self.ranges = {name: (o, z) for o, z, name in rows}
        self.tables = {k: codebook(self.t[k + "_lut_i8"]) for k in ("exp", "vocab")}
        self.lib = ct.CDLL(str(Path(__file__).with_name("packed.so")))
        self.lib.hadamard.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        self.lib.gemv.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
        self.lib.hadamard.restype = self.lib.gemv.restype = None
        self.cache = {}
        self.history = {}
        self.kv = {}

    def rotate(self, x, prefix, kind="", inverse=False):
        q = self.t[prefix + "Q" + kind]
        signs = self.t[prefix + "sg" + kind]
        n = x.shape[-1] // len(q)
        if n not in (128, 256, 1024):
            raise ValueError("unsupported rotation length")
        y = (q.T if inverse else q) @ (x if inverse else x * signs).reshape(
            -1, len(q), n
        )
        y = np.ascontiguousarray(y, F)
        self.lib.hadamard(y.ctypes.data, y.size // n, n)
        y = y.reshape(x.shape) / F(np.sqrt(n))
        return y * signs if inverse else y

    def gemv(self, w, x):
        rows, cols = w.shape
        if w.dtype != F or not w.flags.c_contiguous or cols % 32 or x.shape != (cols,):
            raise ValueError("invalid dense geometry")
        x = np.ascontiguousarray(x, F)
        out = np.empty(rows, F)
        self.lib.gemv(
            w.ctypes.data, x.ctypes.data, out.ctypes.data, rows, cols, self.threads
        )
        return out

    def embed(self, token):
        t = self.t
        tier = int(t["embed.tier_of_tok"][token])
        i = int(t["embed.row_of_tok"][token])
        if tier == 3:
            x = t["embed.t0_w"][i]
        else:
            if tier == 2:
                x = (
                    reference(t["embed.tail_p"][i], 7, self.tables["vocab"]).ravel()
                    * t["embed.tail_al"][i]
                )
            else:
                bits = 4 - tier
                key = f"embed.q{bits}_"
                codes = unpack(t[key + "q"][i].reshape(18, 16 * bits), bits)
                x = (NF[bits][codes] * t[key + "sc"][i, :, None]).ravel()
            x = self.rotate(x, "embed.", inverse=True)
        return norm(x) * t["side.embed_tokens.embed_norm.weight"]

    def linear(self, prefix, name, x):
        key = prefix + "attn." + name + "."
        if key not in self.cache:
            self.cache[key] = dense(
                self.t[key + "pay"],
                self.t[key + "sc"],
                len(x),
                5 if len(self.t[key + "sc"]) * 40 == len(self.t[key + "pay"]) else 4,
            )
        y = self.gemv(self.cache[key], x)
        if key + "eora_A" in self.t:
            if key + "correction" not in self.cache:
                kind = ".o_in" if name == "o" else ".attn_in"
                self.cache[key + "correction"] = (
                    self.t[key + "eora_A"].astype(F),
                    self.rotate(self.t[key + "eora_B"].astype(F), prefix, kind),
                )
            a, b = self.cache[key + "correction"]
            y += a @ (b @ x)
        return y

    def experts(self, prefix, key, ids, x):
        col = int(key == "dn")
        cols = 1152 if col else 2304
        rates = self.t[prefix + "moe.meta"][:, col]
        matrices = []
        for i in ids:
            r = int(rates[i])
            start, size = self.ranges[prefix + key + "::p_r" + str(r)]
            stride = 2304 * cols * r // 32
            pos = start + np.count_nonzero(rates[:i] == r) * stride
            if pos + stride > start + size:
                raise ValueError("expert outside rate group")
            matrices.append(self.wire[pos : pos + stride].reshape(2304, -1))
        out = packed(matrices, rates[ids], x, self.tables["exp"], self.threads)
        return out * self.t[prefix + "moe." + key + "_al"][ids]

    def head(self, x):
        t = self.t
        if "head" not in self.cache:
            a = dense(t["head.t1_pay"], t["head.t1_sc"], 2304, 4)
            b = dense(t["head.t2_pay"], t["head.t2_sc"], 2304, 3)
            tail = t["head.t3_pay"].view("<u4").reshape(-1, 36, 32, 4)
            tail = (
                tail.transpose(0, 2, 1, 3).byteswap().copy().view("u1").reshape(-1, 576)
            )
            self.cache["head"] = a, b, tail
        a, b, tail = self.cache["head"]
        z = self.rotate(x, "head.")
        c = packed([tail], [8], z[None, :], self.tables["vocab"], self.threads)[0]
        logits = np.concatenate(
            (
                self.gemv(a, z),
                self.gemv(b, z),
                c * t["head.t3_al"],
                t["head.t0_w"].astype(F) @ x,
            )
        )
        return 30 * np.tanh(logits[t["head.inv_perm"]] / 30)

    def convolution(self, slot, x, weights, dynamic=None):
        history = self.history.setdefault(slot, [])
        history.insert(0, x)
        del history[4:]
        result = x.copy()
        for lag, value in enumerate(history):
            result += weights[lag] * value
            if dynamic is not None:
                result += dynamic[:, lag].repeat(128) * value
        return result / F(3 if dynamic is not None else np.sqrt(5))

    def layer(self, i, visit, cur, blocks, messages=None):
        p = f"L{i:02}."
        base = f"side.layers.{i}."

        def side(name):
            key = base + name
            if key not in self.cache:
                self.cache[key] = self.t[key].astype(F, copy=False)
            return self.cache[key]

        def control(x, k, j):
            if messages is None:
                return x
            msg = messages[j]
            key = k + "_message_gate."
            z = side(key + "down_proj.weight") @ np.concatenate((norm(x), norm(msg)))
            gain = np.tanh(side(key + "message_gate_proj.weight") @ z)
            forget = np.tanh(side(key + "forget_gate_proj.weight") @ z)
            return x * (1 - forget) + gain * msg

        def post(name, x):
            w = side("post_" + name + "_convolution.conv1d.weight")[:, 0, ::-1].T
            return self.convolution((visit, name), x, w)

        full = i % 6 == 5
        inp = mix(blocks, cur, side("attention_input.query")) if i else cur
        qkv = []
        for j, k in enumerate("qkv"):
            x = control(inp[j] if full else inp, k, j)
            x = norm(x) * side((k + "_" if full else "") + "input_layernorm.weight")
            z = self.rotate(x, p, ".attn_in")
            y = self.linear(p, k, z)
            if j == 0:
                rel = self.linear(p, "rel", z).reshape(24, 16)
                gate = expit(self.linear(p, "og", z))
                sink = side("self_attn.sink_proj.weight") @ x
            else:
                key = "self_attn." + k + "_proj.sconv."
                if full:
                    w = side(key + "static_weight")
                    dyn = (side(key + "weight_proj.weight") @ x).reshape(8, 4)
                else:
                    w = side(key + "conv1d.weight")[:, 0, ::-1].T
                    dyn = None
                y = self.convolution((visit, k), y, w, dyn)
            qkv.append(y.reshape(-1, 128))
        q, k, v = qkv
        q = clip(q * side("self_attn.q_proj.norm.scale"), 22.627417)
        rel = clip(rel * side("self_attn.relative_position_bias.norm.scale"), 8)
        cache = self.kv.setdefault(visit, [])
        cache.append((clip(k, 22.627417), norm(v)))
        keys, values = map(np.stack, zip(*cache[::-1]))
        scores = np.einsum("hgd,thd->hgt", q.reshape(8, 3, 128), keys).reshape(
            24, -1
        ) / F(np.sqrt(128))
        scores += rel @ side("self_attn.relative_position_bias.proj")[:, : len(cache)]
        weights = softmax(np.column_stack((scores, sink)), axis=1)[:, :-1]
        attn = np.einsum("hgt,thd->hgd", weights.reshape(8, 3, -1), values).ravel()
        y = post("attention", self.linear(p, "o", self.rotate(attn * gate, p, ".o_in")))
        if i % 6 == 0:
            blocks.append(cur)
        else:
            y += cur
        x = control(mix(blocks, y, side("mlp_input.query")), "mlp", 3)
        x = norm(x) * side("post_attention_layernorm.weight")
        prob = expit(side("mlp.gate.weight") @ x)
        ids = np.argsort(prob + self.t["router_bias"][i])[-8:]
        scores = prob[ids]
        z = self.rotate(x, p, ".gu")
        gu = self.experts(p, "gu", ids, np.tile(z, (8, 1)))
        g, u = np.split(gu, 2, axis=1)
        hidden = 100 * np.tanh(g / 4) * expit(g) * np.tanh(u / 25)
        down = self.experts(p, "dn", ids, self.rotate(hidden, p, ".dn"))
        return y + post("mlp", (8 * scores / scores.sum()) @ down)

    def step(self, token):
        x = self.embed(token)
        blocks = []
        for i in range(6):
            x = self.layer(i, i, x, blocks)
        initial = x
        frozen = blocks.copy()
        for repeat in range(3):
            if repeat:
                bank, last = blocks[len(frozen) + 1 :], x
                blocks, x = frozen.copy(), initial
            for i in range(6, 18):
                msgs = (
                    mix(bank, last, self.t["side.message_input.query"][i - 6])
                    if repeat
                    else None
                )
                x = self.layer(i, i + 12 * repeat, x, blocks, msgs)
        for i in range(18, 24):
            x = self.layer(i, i + 24, x, blocks)
        x = mix(blocks, x, self.t["side.final_input.query"])
        return norm(x) * self.t["side.norm.weight"]


def mix(blocks, x, query):
    states = norm(np.stack([*blocks, x]))
    return softmax((query @ states.T) / 48, axis=-1) @ states


def clip(x, limit):
    return x / np.maximum(1, np.linalg.norm(x, axis=-1, keepdims=True) / limit)


class ThermalGuard:
    def __init__(self):
        self.paths = [
            z / "temp"
            for z in Path("/sys/class/thermal").glob("thermal_zone*")
            if (z / "type").read_text().startswith("cpu")
        ]
        if not self.paths:
            raise SystemExit("No CPU thermal sensors found")
        self.peak = 0
        self.check()

    def check(self):
        self.peak = max(self.peak, max(int(p.read_text()) for p in self.paths) / 1000)
        if self.peak >= 88:
            raise SystemExit(f"CPU reached {self.peak:.1f} C, stopping inference")


def chat(root, question, effort="none"):
    if effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError("unknown thinking effort")
    source = (root / "chat_template.jinja").read_text()
    # Generation spans are only needed for training labels.
    source = source.replace("{%- generation -%}", "").replace(
        "{%- endgeneration -%}", ""
    )
    template = ImmutableSandboxedEnvironment().from_string(source)
    return template.render(
        messages=[{"role": "user", "content": question}],
        enable_thinking=effort != "none",
        reasoning_effort=effort,
        add_generation_prompt=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("--root", type=Path, default=Path.home() / "local-ai/neutrino-x2")
    ap.add_argument("--threads", type=int, choices=range(1, 19), default=10)
    ap.add_argument("--chat", action="store_true", help="render a single user turn")
    ap.add_argument(
        "--thermal-guard",
        action="store_true",
        help="check CPU temperatures between tokens",
    )
    ap.add_argument("-n", type=int, default=1)
    args = ap.parse_args()
    guard = ThermalGuard() if args.thermal_guard else None
    start = time.perf_counter()
    model = Model(args.root, args.threads)
    prompt = chat(args.root, args.prompt) if args.chat else args.prompt
    tokens = model.tokenizer.encode(prompt, add_special_tokens=False).ids
    if not tokens or args.n < 1 or len(tokens) + args.n > 1024 or max(tokens) >= 200058:
        ap.error("use a nonempty supported prompt and at most 1024 total tokens")
    for token in tokens:
        if guard:
            guard.check()
        x = model.step(token)
    ids = []
    for i in range(args.n):
        if guard:
            guard.check()
        logits = model.head(x)
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        token = int(logits.argmax())
        if not i:
            first = time.perf_counter()
        ids.append(token)
        if token in (200006, 200010) or i + 1 == args.n:
            break
        x = model.step(token)
    elapsed = time.perf_counter() - first
    print(model.tokenizer.decode(ids, skip_special_tokens=True))
    stats = f"{len(tokens)} prompt tokens | first ID {ids[0]} in {first - start:.2f}s"
    if len(ids) > 1:
        stats += f" | {len(ids) - 1} subsequent tokens at {(len(ids) - 1) / elapsed:.2f} tok/s"
    if guard:
        guard.check()
        stats += f" | peak sampled CPU {guard.peak:.1f} C"
    print(stats, file=sys.stderr)


if __name__ == "__main__":
    main()
