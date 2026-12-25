"""Create one mmap-ready X2 file. All output is private model data."""

import argparse
import ctypes as ct
import json
import os
import struct
from pathlib import Path

from decode import NF, Model, ThermalGuard, dense, np, unpack
from ghostdrake import inventory

HEADER = 4 << 20


class Writer:
    def __init__(self, f):
        self.f = f
        self.entries = {}
        f.seek(HEADER)

    def put(self, key, data):
        data = np.ascontiguousarray(data)
        self.f.seek((-self.f.tell()) % 128, 1)
        self.entries[key] = [self.f.tell(), data.nbytes, data.dtype.str, data.shape]
        self.f.write(memoryview(data).cast("B"))

    def finish(self):
        length = self.f.tell()
        raw = json.dumps({"entries": self.entries, "size": length}).encode()
        if len(raw) > HEADER - 12:
            raise ValueError("oversized directory")
        self.f.seek(0)
        self.f.write(struct.pack("<8sI", b"GHOSTX21", len(raw)) + raw)
        self.f.flush()


lib = ct.CDLL(str(Path(__file__).with_name("expand.so")))
lib.indices.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
lib.lookup.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
lib.indices.restype = lib.lookup.restype = None


def symbols(data, r):
    assert (
        data.dtype == np.uint8 and data.flags.c_contiguous and data.size % (18 * r) == 0
    )
    out = np.empty((len(data), data.shape[1] * 8 // r), "u2")
    lib.indices(data.ctypes.data, data.size // (18 * r), out.ctypes.data, r)
    return out


def lookup(idx, table):
    assert (
        table.dtype == np.int8
        and table.flags.c_contiguous
        and table.shape == (65536, 4)
    )
    out = np.empty((len(idx), idx.shape[1] * 4), "i1")
    lib.lookup(idx.ctypes.data, idx.size, table.ctypes.data, out.ctypes.data)
    return out


def expand(data, r, table):
    return lookup(symbols(data, r), table)


def convert(root, w, fmt):
    guard = ThermalGuard()
    model = Model(root, 1)
    t = model.t
    for name, table in model.tables.items():
        codes = np.rint(table * 32).astype("i1")
        np.testing.assert_array_equal(codes.astype("f") / 32, table)
        w.put("table." + name, codes)
    w.put("tokenizer", np.frombuffer((root / "tokenizer.json").read_bytes(), "u1"))
    for k, x in t.items():
        if (
            k.startswith("side.")
            or ".Q" in k
            or ".sg" in k
            or k == "router_bias"
            or k.endswith(".eora_A")
        ):
            w.put(k, x.astype("f"))
        elif k.endswith(".eora_B"):
            w.put(
                k,
                model.rotate(
                    x.astype("f"), k[:4], ".o_in" if ".o." in k else ".attn_in"
                ),
            )
        elif ".attn." in k and k.endswith(".pay"):
            sc = t[k[:-3] + "sc"]
            w.put(
                k[:-4],
                dense(
                    x,
                    sc,
                    3072 if ".o." in k else 2304,
                    5 if x.size == 40 * sc.size else 4,
                ).astype("f2"),
            )
    for key in (
        "embed.tier_of_tok",
        "embed.row_of_tok",
        "embed.t0_w",
        "head.t0_w",
        "head.inv_perm",
        "head.t3_al",
        "embed.tail_al",
    ):
        w.put(key, t[key].astype("f") if t[key].dtype.kind == "f" else t[key])
    for tier, bits in enumerate([4, 3]):
        k = f"embed.q{bits}_"
        w.put(
            k,
            (
                NF[bits][unpack(t[k + "q"].reshape(-1, 16 * bits), bits)].reshape(
                    -1, 18, 128
                )
                * t[k + "sc"][:, :, None]
            ).astype("f2"),
        )
        k = f"head.t{tier + 1}"
        w.put(k, dense(t[k + "_pay"], t[k + "_sc"], 2304, bits).astype("f2"))
    table = np.rint(model.tables["vocab"] * 32).astype("i1")
    w.put("embed.tail", expand(t["embed.tail_p"].reshape(-1, 504), 7, table))
    tail = (
        t["head.t3_pay"]
        .view("<u4")
        .reshape(-1, 36, 32, 4)
        .transpose(0, 2, 1, 3)
        .byteswap()
        .copy()
        .view("u1")
        .reshape(-1, 576)
    )
    w.put("head.tail", expand(tail, 8, table))
    table = np.rint(model.tables["exp"] * 32).astype("i1")
    for layer in range(24):
        guard.check()
        p = f"L{layer:02}."
        for col, k in enumerate(("gu", "dn")):
            cols = 1152 if col else 2304
            rates = t[p + "moe.meta"][:, col]
            w.put(p + k + ".alpha", t[p + "moe." + k + "_al"].astype("f"))
            w.put(p + k + ".rates", rates)
            for i, rate in enumerate(rates):
                r = int(rate)
                offset, size = model.ranges[p + k + "::p_r" + str(r)]
                stride = 2304 * cols * r // 32
                pos = offset + np.count_nonzero(rates[:i] == r) * stride
                if pos + stride > offset + size:
                    raise ValueError("bad expert range")
                x = model.wire[pos : pos + stride].reshape(2304, -1)
                if fmt != "packed":
                    idx = symbols(x, r)
                    x = idx if fmt == "index16" else lookup(idx, table)
                if k == "gu":
                    x = x.reshape(2, 1152, -1).transpose(1, 0, 2).reshape(2304, -1)
                w.put(p + k + str(i), x)
        print("layer", layer, flush=True)
    if (root / "neutrino-2-draft-mac.weights").exists():
        draft = root / "neutrino-2-draft-mac.weights"
        with draft.open("rb") as f:
            h, _ = inventory(f)
        buf = np.memmap(draft, dtype="u1", mode="r")
        tensors = {
            e["name"]: np.ndarray(e["shape"], e["dtype"], buf, e["offset"])
            for e in h["entries"]
        }
        for k, x in tensors.items():
            if k.endswith(".pay"):
                w.put(
                    "draft." + k[:-4],
                    dense(
                        x,
                        tensors[k[:-3] + "sc"],
                        9216 if "down_proj" in k else 3072 if "o_proj" in k else 2304,
                        4,
                    ).astype("f2"),
                )
            elif not k.endswith(".sc"):
                w.put(
                    "draft." + k,
                    x.astype("f") if x.dtype.kind == "f" else x.astype("i4"),
                )
    w.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "local-ai/neutrino-x2")
    ap.add_argument("format", choices=["packed", "index16", "int8"])
    args = ap.parse_args()
    path = args.root / f"neutrino-x2-{args.format}.x2"
    tmp = path.with_suffix(".x2.tmp")
    with tmp.open("wb") as f:
        convert(args.root, Writer(f), args.format)
    os.replace(tmp, path)
    print(path, path.stat().st_size)
