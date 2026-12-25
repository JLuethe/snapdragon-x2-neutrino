// Synthetic, prepacked FP16 tiles. One core, excludes packing.
#include <arm_sme.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace std;
constexpr int N = 2304;
__arm_new("za") __arm_locally_streaming
    __attribute__((noinline)) void tiles(const float16_t *w, const float16_t *x,
                                         float *y, int batch) {
  const int size = svcntsw();
  for (int row = 0; row < N; row += size)
    for (int col = 0; col < batch; col += size) {
      svzero_za();
      for (int k = 0; k < N; k += 2) {
        auto a = svld1_f16(svptrue_b16(), w + row * N + size * k);
        auto b = svld1_f16(svptrue_b16(), x + col * N + size * k);
        svmopa_za32_f16_m(0, svptrue_b16(), svptrue_b16(), a, b);
      }
      for (int i = 0; i < size; i++) {
        auto c = svread_hor_za32_f32_m(svdup_f32(0), svptrue_b32(), 0, i);
        svst1_f32(svwhilelt_b32(col, batch), y + (row + i) * batch + col, c);
      }
    }
}
int main() {
  vector<float16_t> w(N * N, 0.5), x(N * 128, 0.25);
  vector<float> y(N * 64);
  cout << "batch,ms" << endl;
  for (int b : {4, 8, 16, 32, 64}) {
    tiles(w.data(), x.data(), y.data(), b);
    auto start = chrono::steady_clock::now();
    for (int i = 0; i < 20; i++)
      tiles(w.data(), x.data(), y.data(), b);
    double ms =
        chrono::duration<double, milli>(chrono::steady_clock::now() - start)
            .count() /
        20;
    for (int j = 0; j < N * b; j++)
      if (y[j] != N / 8)
        return 1;
    cout << b << "," << ms << endl;
  }
}
