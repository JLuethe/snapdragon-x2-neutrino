#pragma once
// Lab only. The activation and weight tiles below occupy disjoint VTCM
// regions. Reduce at most 256 products before widening to signed int32.
namespace matrix8 {
constexpr unsigned bytes(int rows, int n) {
  return rows * (n + 4 + 4 * (n / 256));
}
constexpr int rows[] = {3072, 1024, 1024, 3072, 384, D};
constexpr unsigned layer_size = bytes(8576, D) + bytes(D, 3072);
constexpr unsigned head_size = bytes(98304, D);
static void activate(uint8_t *vt, const int8_t *x, int b, int n) {
  auto a = vt + 544 * 1024;
  for (int k = 0; k < n; k += 32) {
    auto dst = a + (k / 32) * 2048 + b * 32;
    for (int j = 0; j < 32; j++)
      dst[j] = x[k + j] + 128;
  }
}
static void product(uint8_t *vt, const uint8_t *weight, const int *sums,
                    int begin, int k, int count, int (*out)[32]) {
  auto banks = (int *)(vt + 512 * 1024);
  for (int p = 0; p < 3; p++) {
    for (int j = 0; j < 32; j++) {
      banks[p * 64 + j] = (8 + 8 * p) << 10;
      banks[p * 64 + 32 + j] = (1 << 23) - 128 * sums[j];
    }
  }
  auto act = vt + 544 * 1024 + begin * 64;
  auto result = vt + 1792 * 1024;
  asm volatile("mxclracc" ::: "memory");
  asm volatile(
      "{ activation.ub = mxmem(%0,%1):deep:cm\n weight.b = mxmem(%2,%3) }" ::
          "r"(act),
      "r"(64 * k - 1), "r"(weight), "r"(32 * k - 1)
      : "memory");
  for (unsigned p = 0; p < 3; ++p) {
    unsigned address = (unsigned)(uintptr_t)(banks + p * 64);
    unsigned ctrl = 0x8000u | (p ? 2u : 0u) | (p < 2 ? 1u : 0u);
    asm volatile(
        "bias = mxmem2(%0)\n cvt.ub = acc(%1)\n mxmem(%2,%3):cm = cvt" ::"r"(
            address),
        "r"(ctrl), "r"(result + p * 2048), "r"(2016)
        : "memory");
  }
  for (int b = 0; b < count; b++)
    for (int j = 0; j < 32; j++) {
      int i = b * 32 + j;
      out[b][j] += ((int(result[i]) << 16) | (int(result[i + 2048]) << 8) |
                    result[i + 4096]) -
                   (1 << 23);
    }
}
static void project(uint8_t *vt, const uint8_t *data, const float **x,
                    float **y, int m, int n, int batch) {
  alignas(128) int8_t q[3072];
  float scales[B];
  for (int b = 0; b < batch; b++) {
    scales[b] = quantize(x[b], q, n);
    activate(vt, q, b, n);
  }
  auto weight = vt + 1152 * 1024;
  for (int j = 0; j < m; j += 32, data += bytes(32, n)) {
    auto scale = (const float *)data;
    auto sums = (const int *)(data + 128);
    auto packed = data + 128 + 128 * (n / 256);
    int out[B][32] = {};
    for (int k = 0; k < n; k += 256) {
      memcpy(weight, packed + k * 32, 8192);
      product(vt, weight, sums + k / 8, k, 256, batch, out);
    }
    for (int b = 0; b < batch; b++)
      for (int lane = 0; lane < 32; lane++)
        y[b][j + lane] = out[b][lane] * scales[b] * scale[lane];
  }
}
} // namespace matrix8
