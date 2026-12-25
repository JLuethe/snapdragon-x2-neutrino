packed.so: packed.cpp
	$(CXX) -O3 -fPIC -shared -fopenmp -march=armv8.2-a+fp16 -o $@ $<
