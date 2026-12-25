"""Read-only Neutrino-2 file inventory. Python 3.11+, standard library only."""
import argparse
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path

LIMIT = 16 << 20
MAC = {b"FV51MAC1", b"FEAG3M01"}
WIRE = {b"FERMV510", b"FERMSPC1"}


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated header")
    return data


def header(stream):
    magic = read_exact(stream, 8)
    if magic in MAC:
        size, = struct.unpack("<Q", read_exact(stream, 8))
    elif magic in WIRE:
        size, = struct.unpack("<I", read_exact(stream, 4))
        digest = read_exact(stream, 32)
    else:
        raise ValueError(f"unknown signature {magic!r}")
    if not 0 < size <= LIMIT:
        raise ValueError("invalid header length")
    raw = read_exact(stream, size)
    if magic in WIRE:
        if hashlib.sha256(raw).digest() != digest:
            raise ValueError("compressed header checksum mismatch")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(raw, LIMIT + 1)
        if len(raw) > LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed header")
    return magic, json.loads(raw)


def inventory(stream):
    magic, data = header(stream)
    length = os.fstat(stream.fileno()).st_size
    if data.get("total_bytes", length) != length:
        raise ValueError("declared file size mismatch")
    rows = []
    cursor = stream.tell()
    if magic == b"FERMV510":
        cursor = data["header_bytes"]
        if not stream.tell() <= cursor <= length:
            raise ValueError("invalid payload start")
    for entry in data["entries"]:
        if magic in MAC:
            name, offset, size = entry["name"], entry["offset"], entry["nbytes"]
        elif magic == b"FERMV510":
            desc, size, _ = entry
            name = ".".join(desc[:2])
            offset = cursor
        else:
            name, size, offset = entry["name"], entry["size"], cursor
        if type(size) is not int or type(offset) is not int or size < 0:
            raise ValueError("invalid entry size or offset")
        if offset < stream.tell() or offset + size > length:
            raise ValueError(f"out of bounds: {name}")
        rows.append((offset, size, name))
        cursor = offset + size
    if magic in WIRE and cursor != length:
        raise ValueError("payload sizes do not cover file")
    end = stream.tell()
    for offset, size, name in sorted(rows):
        if size and offset < end:
            raise ValueError(f"overlapping entry: {name}")
        end = max(end, offset + size)
    return data, rows


def inspect(path, manifest=None):
    with path.open("rb") as stream:
        data, rows = inventory(stream)
        length = os.fstat(stream.fileno()).st_size
        if manifest is not None:
            expected = manifest["files"][path.name]
            stream.seek(0)
            if length != expected["bytes"] or (
                hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]
            ):
                raise ValueError("manifest verification failed")
    return data, rows, length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--manifest", type=Path, help="verify size and SHA-256")
    parser.add_argument("--list", action="store_true", help="show offsets, sizes and names")
    parser.add_argument("--json", action="store_true", help="print original header metadata")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_bytes()) if args.manifest else None
        headers = {}
        for path in args.files:
            data, rows, length = inspect(path, manifest)
            if args.json:
                headers[str(path)] = data
                continue
            status = " | SHA-256 verified" if manifest is not None else ""
            print(f"{path.name} | {data['format']} | {length:,} bytes | {len(rows)} entries{status}")
            if args.list:
                for offset, size, name in rows:
                    print(f"{offset:12} {size:12} {name}")
        if args.json:
            print(json.dumps(headers, indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError, zlib.error) as exc:
        parser.exit(1, f"inspection failed: {exc}\n")


if __name__ == "__main__":
    main()
