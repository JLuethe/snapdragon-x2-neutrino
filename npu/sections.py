"""Stream section checksums with bounded reads for HT1 and HT2 images."""

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

if __package__:
    from .directory import NAMES
else:
    from directory import NAMES


def digest(f, offset, size):
    f.seek(offset)
    h = hashlib.sha256()
    while size:
        data = f.read(min(size, 1 << 20))
        if not data:
            raise ValueError("short section")
        size -= len(data)
        h.update(data)
    return h.hexdigest()


def scan(path):
    from image import Image

    start = time.monotonic()
    before = path.stat()
    image = Image(path)
    if set(image.segments) != set(NAMES):
        raise ValueError("incomplete image")
    with path.open("rb") as f:
        manifest = {
            "version": image.version,
            "size": before.st_size,
            "directory": digest(f, 0, image.start),
            "sections": {},
        }
        load = time.monotonic() - start
        end = image.start
        for name, (offset, size) in sorted(
            image.segments.items(), key=lambda pair: pair[1][0]
        ):
            if offset < end or len(image[name]) != size:
                raise ValueError(f"overlap or invalid section {name}")
            manifest["sections"][name] = digest(f, offset, size)
            end = offset + size
        after = os.fstat(f.fileno())
    if (
        before.st_ino != after.st_ino
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise ValueError("image changed during scan")
    metrics = {
        "version": image.version,
        "image_bytes": manifest["size"],
        "directory_load_s": load,
        "scan_s": time.monotonic() - start,
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sections": len(image.segments),
        "padding_bytes": before.st_size
        - image.start
        - sum(s for _, s in image.segments.values()),
    }
    return manifest, metrics


def compare(a, b, converted=False):
    if converted:
        if (a["version"], b["version"]) != (1, 2):
            raise ValueError("requires HT1 and HT2")
    elif any(a[k] != b[k] for k in ("version", "size", "directory")):
        raise ValueError("directory mismatch")
    x, y = a["sections"], b["sections"]
    if set(x) != set(y):
        raise ValueError("section names differ")
    changed = [k for k in x if x[k] != y[k]]
    if changed != (["global"] if converted else []):
        raise ValueError(f"unexpected changed sections {changed[:8]}")
    return len(x) - len(changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path)
    group.add_argument("--verify", type=Path)
    parser.add_argument("--from-ht1", type=Path)
    args = parser.parse_args()
    manifest, metrics = scan(args.image)
    if args.from_ht1:
        metrics["unchanged_sections"] = compare(
            json.loads(args.from_ht1.read_text()), manifest, True
        )
    if args.verify:
        metrics["verified"] = compare(json.loads(args.verify.read_text()), manifest)
    else:
        with args.write.open("x") as f:
            json.dump(manifest, f)
    print(json.dumps(metrics))
