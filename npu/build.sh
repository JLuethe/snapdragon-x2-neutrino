#!/bin/bash
set -eu
cd "$(dirname "$0")"
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}/Tools
rpc=${FASTRPC_ROOT:-$HOME/local-ai/qwen4-cpu/accel-research/fastrpc-src}
q=$sdk/rtos/qurt/computev81/include
mkdir -p build
inc=(-Ibuild -I"$sdk/incs" -I"$sdk/incs/stddef" -I"$sdk/ipc/fastrpc/incs")
"$sdk/ipc/fastrpc/qaic/bin/qaic" -mdll -o build "${inc[@]}" ghosthtp.idl
cc -O2 -shared -fPIC "${inc[@]}" -I"$rpc/inc" host.c build/ghosthtp_stub.c -L"$rpc/src/.libs" -Wl,-rpath,"$rpc/src/.libs" -lcdsprpc -o build/next-host.so
compiler=("$tools/bin/hexagon-clang" -mcpu=v81 -mhvx=v81 -mhvx-length=128B -mhmx -fPIC -G0 -O2 -I"$q" -I"$q/qurt" -I"$q/posix" "${inc[@]}")
"${compiler[@]}" -c build/ghosthtp_skel.c -o build/skel.o
"${compiler[@]}" -std=c++17 -fno-exceptions -fno-rtti -Wno-unknown-pragmas -c dsp.cpp -o build/dsp.o
"${compiler[@]}" -shared -Wl,--no-threads,-Bsymbolic -Wl,--wrap=malloc,--wrap=free,--wrap=memalign,--wrap=calloc,--wrap=realloc -o build/next.so build/{skel,dsp}.o -lm -lc

mv build/next.so build/libghosthtp_skel.so
mv build/next-host.so build/host.so
./build-host.sh
