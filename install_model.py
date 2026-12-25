"""Select one Ghostdrake backend and install a pinned, checksum-verified image."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = "Jpluethe/Neutrino-2-X2"
REVISION = "a8fc8a1d0d35bc6861b31ba9a7323682517b5f7f"
ROOT = Path(os.environ.get("GHOSTDRAKE_HOME", Path.home() / "local-ai/neutrino-x2"))
SUMS = {
    n: h
    for h, n in (
        line.split()
        for line in (SOURCE / "huggingface/SHA256SUMS").read_text().splitlines()
    )
}


def select(npu, ram, space):
    if npu:
        return "htp"
    return "int8" if ram >= 38 * 2**30 and space >= 30 * 10**9 else "packed"


def detect():
    sdk = Path(
        os.environ.get("HEXAGON_SDK_ROOT", Path.home() / "Code/qvac-a16/hexagon-sdk")
    )
    rpc = Path(
        os.environ.get(
            "FASTRPC_ROOT",
            Path.home() / "local-ai/qwen4-cpu/accel-research/fastrpc-src",
        )
    )
    tools = Path(
        os.environ.get("HEXAGON_TOOLS_ROOT", sdk / "tools/HEXAGON_Tools/21.0.04")
    )
    compatible = Path("/proc/device-tree/compatible")
    return (
        compatible.exists()
        and b"qcom,glymur" in compatible.read_bytes()
        and all(
            os.access(p, os.R_OK | os.W_OK)
            for p in ["/dev/fastrpc-cdsp", "/dev/dri/renderD128"]
        )
        and (tools / "Tools/bin/hexagon-clang").is_file()
        and (rpc / "src/.libs/libcdsprpc.so").is_file()
    )


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SUMS[path.name]:
            raise ValueError(f"checksum mismatch for {path}")


def fetch(folder, filename):
    from huggingface_hub import hf_hub_download

    if filename not in SUMS:
        raise ValueError("unknown artifact")
    target = folder / filename
    if not target.exists():
        staging = folder / ".ghostdrake-downloads"
        downloaded = Path(
            hf_hub_download(REPO, filename, revision=REVISION, local_dir=staging)
        )
        verify(downloaded)
        os.link(downloaded, target)
        downloaded.unlink()
    else:
        verify(target)
    print("Verified", filename, flush=True)


def install():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "layout",
        nargs="?",
        choices=("auto", "int8", "packed", "index16", "htp", "resident"),
        default="auto",
    )
    ap.add_argument("--detect-only", action="store_true")
    args = ap.parse_args()
    if platform.machine() != "aarch64" or platform.system() != "Linux":
        raise SystemExit("Requires ARM64 Linux")
    ROOT.mkdir(parents=True, exist_ok=True)
    space = shutil.disk_usage(ROOT).free
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    layout = select(detect(), mem, space) if args.layout == "auto" else args.layout
    print("Selected", layout, flush=True)
    if args.detect_only:
        return
    npu = layout in ("htp", "resident")
    subprocess.run(
        ["./htp", "build"] if npu else ["make", "-j2", "all"], cwd=SOURCE, check=True
    )
    for n in [
        "LICENSE.md",
        "NOTICE",
        "LICENSE-APACHE-2.0.txt",
        "tokenizer.json",
        "chat_template.jinja",
        f"neutrino-x2-{layout}.x2",
    ]:
        fetch(ROOT, n)
    (ROOT / "selected-layout").write_text(layout + "\n")
    print("Powered by Neutrino, Fermion Research")
    print("Ready. Run ./ghostdrake-x2 'The capital of France is'")


if __name__ == "__main__":
    install()
