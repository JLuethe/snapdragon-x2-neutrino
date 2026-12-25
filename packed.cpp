// Packed projection over independent 576-column circular code streams.
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

template <int R>
static float project(const uint8_t *p, const float *x, const float *table,
                     int cols) {
  float32x4_t sum[4] = {};
  for (int base = 0; base < cols; base += 576, p += 18 * R) {
    uint32_t prev = (p[18 * R - 2] << 8) | p[18 * R - 1];
    for (int j = 0; j < 144; j += 8) {
      uint64_t raw = 0;
      memcpy(&raw, p + j / 8 * R, R);
      raw = __builtin_bswap64(raw) >> (64 - 8 * R);
#pragma GCC unroll 8
      for (int k = 0; k < 8; ++k) {
        const int shift = (7 - k) * R;
        uint16_t index = raw >> shift;
        if ((k + 1) * R < 16)
          index |= prev << ((k + 1) * R);
        sum[k % 4] = vfmaq_f32(sum[k % 4], vld1q_f32(x + base + 4 * (j + k)),
                               vld1q_f32(table + 4 * index));
      }
      prev = raw;
    }
  }
  return vaddvq_f32(
      vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
}

extern "C" void packed(const uint8_t **data, const int *rates, int batch,
                       int rows, int cols, const float *x, const float *table,
                       float *out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int i = 0; i < batch * rows; ++i) {
    int b = i / rows, r = rates[b];
    auto p = data[b] + (i % rows) * (cols * r / 32);
    auto v = x + b * cols;
#define RATE(n)                                                                \
  case n:                                                                      \
    out[i] = project<n>(p, v, table, cols);                                    \
    break
    switch (r) {
      RATE(4);
      RATE(5);
      RATE(6);
      RATE(7);
      RATE(8);
    }
#undef RATE
  }
}

// A row-major dense GEMV for the decoded attention and vocabulary matrices.
extern "C" void gemv(const float *w, const float *x, float *out, int rows,
                     int cols, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int i = 0; i < rows; ++i) {
    float32x4_t a[8] = {};
    for (int j = 0; j < cols; j += 32) {
#pragma GCC unroll 8
      for (int k = 0; k < 8; ++k)
        a[k] = vfmaq_f32(a[k], vld1q_f32(x + j + 4 * k),
                         vld1q_f32(w + i * cols + j + 4 * k));
    }
    for (int k = 0; k < 4; ++k)
      a[k] += a[k + 4];
    out[i] = vaddvq_f32((a[0] + a[1]) + (a[2] + a[3]));
  }
}

extern "C" void hadamard(float *x, int rows, int n) {
  for (int i = 0; i < rows; ++i, x += n) {
    for (int j = 0; j < n; j += 4) {
      float a = x[j] + x[j + 1], b = x[j] - x[j + 1];
      float c = x[j + 2] + x[j + 3], d = x[j + 2] - x[j + 3];
      x[j] = a + c;
      x[j + 1] = b + d;
      x[j + 2] = a - c;
      x[j + 3] = b - d;
    }
    for (int step = 4; step < n; step *= 2)
      for (int j = 0; j < n; j += 2 * step)
        for (int k = 0; k < step; k += 4) {
          float *p = x + j + k;
          auto a = vld1q_f32(p), b = vld1q_f32(p + step);
          vst1q_f32(p, a + b);
          vst1q_f32(p + step, a - b);
        }
  }
}
