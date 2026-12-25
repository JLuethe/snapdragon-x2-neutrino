#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == aarch64 ]] || { echo 'Build this archive on ARM64 Linux.' >&2; exit 1; }
out=${1:?supply a release output directory}
mkdir -p "$out"
out=$(realpath "$out")
make ghost ghostd
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
name=ghostdrake-linux-aarch64
mkdir "$stage/$name"
cp ghost ghostd LICENSE RELEASE.md "$stage/$name/"
(cd "$stage/$name" && sha256sum ghost ghostd > SHA256SUMS)
tar -C "$stage" --owner=0 --group=0 -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
