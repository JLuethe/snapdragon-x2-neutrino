#!/bin/bash
set -eu
cd "$(dirname "$0")"
export QEMU_LD_PREFIX=${QEMU_LD_PREFIX:-$HOME/Code/qvac-a16/x86-sysroot}
sdk=${HEXAGON_SDK_ROOT:-$HOME/Code/qvac-a16/hexagon-sdk}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/21.0.04}/Tools
rpc=${FASTRPC_ROOT:-$HOME/local-ai/qwen4-cpu/accel-research/fastrpc-src}
q=$sdk/rtos/qurt/computev81/include
out=build
if [[ ${1:-} == lab ]]; then out=build/lab; fi
if [[ ${1:-} == int8 ]]; then out=build/int8; fi
if [[ ${1:-} == queue ]]; then
  out=build/queue
fi
mkdir -p "$out"
inc=(-I"$out" -I"$sdk/incs" -I"$sdk/incs/stddef" -I"$sdk/ipc/fastrpc/incs")
if [[ $out == build/lab ]]; then inc+=(-DGHOST_LAB); fi
if [[ $out == build/int8 ]]; then inc+=(-DGHOST_INT8_TEST); fi
if [[ $out == build/queue ]]; then inc+=(-DGHOST_QUEUE); fi
"$sdk/ipc/fastrpc/qaic/bin/qaic" -mdll -o "$out" "${inc[@]}" ghosthtp.idl
cc -pthread -O2 -shared -fPIC "${inc[@]}" -I"$rpc/inc" host.c "$out"/ghosthtp_stub.c -L"$rpc/src/.libs" -Wl,-rpath,"$rpc/src/.libs" -lcdsprpc -o "$out"/next-host.so
compiler=("$tools/bin/hexagon-clang" -mcpu=v81 -mhvx=v81 -mhvx-length=128B -mhmx -fPIC -G0 -O2 -I"$q" -I"$q/qurt" -I"$q/posix" "${inc[@]}")
"${compiler[@]}" -c "$out"/ghosthtp_skel.c -o "$out"/skel.o
"${compiler[@]}" -std=c++17 -fno-exceptions -fno-rtti -Wno-unknown-pragmas -c dsp.cpp -o "$out"/dsp.o
"${compiler[@]}" -shared -Wl,--no-threads,-Bsymbolic -Wl,--wrap=malloc,--wrap=free,--wrap=memalign,--wrap=calloc,--wrap=realloc -o "$out"/next.so "$out"/{skel,dsp}.o -lm -lc

mv "$out"/next.so "$out"/libghosthtp_skel.so
mv "$out"/next-host.so "$out"/host.so
if [[ $out == build ]]; then ./build-host.sh; fi
if [[ $out == build/lab ]]; then ./build-host.sh lab; fi
