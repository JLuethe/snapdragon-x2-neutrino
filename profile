#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
file=$(mktemp)
trap 'rm -f "$file"' EXIT
export OMP_NUM_THREADS=12
./bench-run ./micro > results/micro.csv
perf record -q -e cycles:u -F 499 -o "$file" -- ./bench-run ./micro >/dev/null
perf report -i "$file" --stdio --no-children --percent-limit 0.5 -s symbol > results/perf.txt
