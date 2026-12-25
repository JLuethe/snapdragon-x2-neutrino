"""Check the observed relationship between Mac expert records and server metadata."""
import argparse
import hashlib
import math
import struct
from collections import Counter
from pathlib import Path

from ghostdrake import inventory
from layout import server_order


def read_entry(stream, entry):
    stream.seek(entry["offset"])
    block = stream.read(entry["nbytes"])
    if len(block) != entry["nbytes"]:
        raise ValueError("short read")
    return block


def check_offsets(records, column, shape, size):
    count, rows, cols = shape
    if len(records) != count:
        raise ValueError("expert count mismatch")
    cursor = 0
    for record in records:
        rate = record[column]
        if rate not in range(4, 9) or cursor != record[column + 2]:
            raise ValueError("unexpected rate or expert offset")
        # Observed rate is bits per group of four logical weights.
        block, remainder = divmod(rows * cols * rate, 32)
        if remainder:
            raise ValueError("fractional block size")
        cursor += block
    if cursor != size:
        raise ValueError("inconsistent packed size")


def check_packed(mac, entry, records, col, shape, wire, layer, key):
    hashes = {rate: hashlib.sha256() for rate in range(4, 9)}
    mac.seek(entry["offset"])
    _, rows, cols = shape
    for record in records:
        rate = record[col]
        block = mac.read(rows * cols * rate // 32)
        hashes[rate].update(server_order(block, rows, cols, rate))
    for rate, digest in hashes.items():
        field = (layer, f"{key}::p_r{rate}")
        if field not in wire and all(r[col] != rate for r in records):
            continue
        if digest.hexdigest() != wire[field][2]:
            raise ValueError(f"{field} packed hash mismatch")


def compare(mac, server, payloads=False):
    mac_data, _ = inventory(mac)
    server_data, _ = inventory(server)
    if (mac_data["format"], server_data["format"]) != (
        "fermion_v51_mac_v1", "fermion_v51_wire_v1"
    ):
        raise ValueError("expected Mac and server main weights in that order")
    tensors = {entry["name"]: entry for entry in mac_data["entries"]}
    wire = {tuple(desc[:2]): (desc[-1], size, digest)
            for desc, size, digest in server_data["entries"]}
    rates = Counter()
    packed = weights = 0
    layers = sorted(name.split(".")[0] for name in tensors if name.endswith(".moe.meta"))
    if not layers:
        raise ValueError("missing expert metadata")
    for layer in layers:
        prefix = layer + ".moe."
        records = list(struct.iter_unpack("<4I", read_entry(mac, tensors[prefix + "meta"])))
        for col, key in enumerate(("gu", "dn")):
            shape = wire[layer, key + "::shape"][0]
            size = tensors[prefix + key + "_pay"]["nbytes"]
            check_offsets(records, col, shape, size)
            rate_bytes = bytes(row[col] for row in records)
            scales = read_entry(mac, tensors[prefix + key + "_al"])
            for field, block in (("rates", rate_bytes), ("alpha", scales)):
                _, length, digest = wire[layer, key + "::" + field]
                if len(block) != length or hashlib.sha256(block).hexdigest() != digest:
                    raise ValueError(f"{layer} {key} {field} mismatch")
            if payloads:
                check_packed(mac, tensors[prefix + key + "_pay"], records, col, shape,
                             wire, layer, key)
            rates.update(rate_bytes)
            weights += math.prod(shape)
            packed += size
    print(f"{len(layers)} layers, {rates.total()} expert projections")
    print("Rate and alpha hashes match the server directory.")
    if payloads:
        print("Reordered packed expert hashes match the server directory.")
    print("Projection counts by rate:", dict(sorted(rates.items())))
    print(f"{packed:,} packed bytes / {weights:,} weights = {8*packed/weights:.4f} bits/weight")
    print("Excludes scales and metadata. Packed values have not been decoded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mac", type=Path)
    parser.add_argument("server", type=Path)
    parser.add_argument("--payloads", action="store_true", help="reorder and hash all experts")
    args = parser.parse_args()
    with args.mac.open("rb") as mac, args.server.open("rb") as server:
        compare(mac, server, args.payloads)
