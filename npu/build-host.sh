#!/bin/bash
set -eu
cd "$(dirname "$0")"
c++ -pthread -std=c++17 -O3 -Wall -Wextra -fPIC -shared runtime.cpp -Lbuild -l:host.so -Wl,-rpath,'$ORIGIN' -o build/next-runtime.so
mv build/next-runtime.so build/runtime.so
