#!/bin/bash
set -eu
cd "$(dirname "$0")"
out=build
flags=()
if [[ ${1:-} == lab ]]; then
  out=build/lab
  flags=(-DGHOST_LAB)
fi
c++ "${flags[@]}" -pthread -std=c++17 -O3 -Wall -Wextra -fPIC -shared runtime.cpp -L"$out" -l:host.so -Wl,-rpath,'$ORIGIN' -o "$out"/next-runtime.so
mv "$out"/next-runtime.so "$out"/runtime.so
