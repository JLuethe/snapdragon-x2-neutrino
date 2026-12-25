// Separate streaming-read benchmark. No estimate of model DRAM traffic.
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <iostream>
#include <omp.h>
#include <vector>
int main() {
  constexpr int n = 1 << 27;
  std::vector<float> data(n, 1.f);
  std::vector<double> rates;
  for (int rep = 0; rep < 12; rep++) {
    auto start = std::chrono::steady_clock::now();
    int64_t result = 0;
#pragma omp parallel for reduction(+ : result)
    for (int i = 0; i < n; i += 4096) {
      float32x4_t a[4] = {};
      for (int j = 0; j < 4096; j += 16)
        for (int k = 0; k < 4; k++)
          a[k] += vld1q_f32(data.data() + i + j + 4 * k);
      result += vaddvq_f32((a[0] + a[1]) + (a[2] + a[3]));
    }
    if (result != n)
      return 1;
    if (rep >= 3)
      rates.push_back(double(n) * 4 /
                      std::chrono::duration<double, std::nano>(
                          std::chrono::steady_clock::now() - start)
                          .count());
  }
  std::sort(rates.begin(), rates.end());
  std::cout << omp_get_max_threads() << "," << rates[4] << "\n";
}
