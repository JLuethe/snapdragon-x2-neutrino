.PHONY: all
all: packed.so expand.so engine.so ghost

packed.so: packed.cpp
	$(CXX) -O3 -fPIC -shared -fopenmp -march=armv8.2-a+fp16 -o $@ $<

expand.so: expand.cpp
	$(CXX) -O3 -shared -fPIC -o $@ $<

FLAGS = -O3 -std=c++20 -fopenmp -fno-math-errno -march=armv8.6-a+dotprod+i8mm+bf16
engine.so: engine.cpp draft.hpp kernel.hpp model.hpp $(wildcard graph/*.inc) packed.cpp expand.cpp
	$(CXX) $(FLAGS) -fPIC -shared engine.cpp packed.cpp -o $@.tmp
	mv $@.tmp $@

ghost: ghost.cpp kernel.hpp model.hpp $(wildcard graph/*.inc) packed.cpp expand.cpp
	$(CXX) $(FLAGS) ghost.cpp packed.cpp -lpcre2-8 -o $@

micro: micro.cpp packed.cpp kernel.hpp expand.cpp
	$(CXX) $(FLAGS) -g -march=armv8.6-a+sve2+i8mm+bf16+fp16fml micro.cpp -o $@

sme: sme.cpp
	clang++ -O3 -std=c++20 -march=armv9-a+sme -o $@ $<

bandwidth: bandwidth.cpp
	$(CXX) $(FLAGS) -o $@ $<

ghostd: ghostd.cpp ghost.cpp kernel.hpp model.hpp $(wildcard graph/*.inc) packed.cpp expand.cpp
	$(CXX) $(FLAGS) ghostd.cpp packed.cpp -lpcre2-8 -lmicrohttpd -o $@

npu/build/ghostd: ghostd.cpp ghost.cpp model.hpp kernel.hpp npu/daemon.hpp npu/build/host.so npu/build/runtime.so
	$(CXX) $(FLAGS) -DGHOST_NATIVE_HTP ghostd.cpp packed.cpp -lpcre2-8 -lmicrohttpd -Lnpu/build -l:runtime.so -l:host.so -Wl,-rpath,'$$ORIGIN' -o $@

trace_engine.so: trace_engine.cpp engine.cpp draft.hpp kernel.hpp model.hpp $(wildcard graph/*.inc) packed.cpp expand.cpp
	$(CXX) $(FLAGS) -fPIC -shared trace_engine.cpp packed.cpp -o $@.tmp
	mv $@.tmp $@
