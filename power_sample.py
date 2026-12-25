"""Record whole-device battery telemetry while benchmarks run."""

import argparse
import json
import time
from pathlib import Path


def sample(path):
    status = (path / "status").read_text().strip()

    def value(name):
        try:
            return int((path / name).read_text()) / 1e6
        except (ValueError, OSError):
            return None

    return {
        "status": status,
        "power_w": value("power_now"),
        "energy_wh": value("energy_now"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=300)
    args = ap.parse_args()
    source = next(
        p
        for p in Path("/sys/class/power_supply").glob("*")
        if (p / "energy_now").exists()
    )
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        print(json.dumps({"elapsed_s": elapsed, **sample(source)}), flush=True)
        if elapsed >= args.seconds:
            break
        time.sleep(5)
