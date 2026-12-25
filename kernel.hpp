#pragma once
#include "expand.cpp"
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
using half = float16_t;
inline float sum4(float32x4_t *s) {
  return vaddvq_f32((s[0] + s[1]) + (s[2] + s[3]));
}
inline float dot(const float *w, const float *x, int n) {
  float32x4_t s[4] = {};
  for (int j = 0; j < n; j += 16)
    for (int i = 0; i < 4; i++)
      s[i] =
          vfmaq_f32(s[i], vld1q_f32(w + j + 4 * i), vld1q_f32(x + j + 4 * i));
  return sum4(s);
}
inline float quantize(const float *x, int8_t *y, int n) {
  float32x4_t a = {};
  for (int j = 0; j < n; j += 4)
    a = vmaxq_f32(a, vabsq_f32(vld1q_f32(x + j)));
  float d = std::max(1e-20f, vmaxvq_f32(a)) / 127;
  for (int j = 0; j < n; j += 16) {
    int16x4_t b[4];
    for (int k = 0; k < 4; k++)
      b[k] = vmovn_s32(
          vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + k * 4), 1 / d)));
    vst1q_s8(y + j, vcombine_s8(vmovn_s16(vcombine_s16(b[0], b[1])),
                                vmovn_s16(vcombine_s16(b[2], b[3]))));
  }
  return d;
}
// Each 16-value weight vector is shared among up to four token columns.
template <class W, int B>
inline void products(const W *w, const float *const *x, int n, float *out) {
  float32x4_t sums[B][4] = {};
  for (int j = 0; j < n; j += 16) {
    float32x4_t v[4];
    if constexpr (sizeof(W) == 1) {
      int8x16_t u = vld1q_s8(w + j);
      int16x8_t lo = vmovl_s8(vget_low_s8(u)), hi = vmovl_high_s8(u);
      v[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
      v[1] = vcvtq_f32_s32(vmovl_high_s16(lo));
      v[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
      v[3] = vcvtq_f32_s32(vmovl_high_s16(hi));
    } else
      for (int k = 0; k < 4; k++)
        v[k] = vcvt_f32_f16(vld1_f16(w + j + k * 4));
    for (int i = 0; i < B; i++)
      for (int k = 0; k < 4; k++)
        sums[i][k] = vfmaq_f32(sums[i][k], v[k], vld1q_f32(x[i] + j + 4 * k));
  }
  for (int i = 0; i < B; i++)
    out[i] = sum4(sums[i]);
}
template <class W>
inline void gemmrow(const W *w, const float *const *x, int n, int batch,
                    float *out) {
  for (; batch >= 4; batch -= 4, x += 4, out += 4)
    products<W, 4>(w, x, n, out);
  if (batch == 3)
    products<W, 3>(w, x, n, out);
  if (batch == 2)
    products<W, 2>(w, x, n, out);
  if (batch == 1)
    products<W, 1>(w, x, n, out);
}
template <int Rows>
inline void dot8(const int8_t *w, const int8_t *x, int n, float *y) {
  int32x4_t sum[Rows][4] = {};
  for (int j = 0; j < n; j += 64)
    for (int k = 0; k < 4; k++) {
      auto q = vld1q_s8(x + j + 16 * k);
      for (int i = 0; i < Rows; i++)
        sum[i][k] = vdotq_s32(sum[i][k], vld1q_s8(w + i * n + j + k * 16), q);
    }
  for (int i = 0; i < Rows; i++)
    y[i] = vaddvq_s32((sum[i][0] + sum[i][1]) + (sum[i][2] + sum[i][3]));
}
inline const int8_t *unpackrow(const uint8_t *p, int stride, int r, int n,
                               const int32_t *table, int8_t *buf) {
  if (stride == n)
    return (const int8_t *)p;
  alignas(128) uint16_t tmp[576];
  const uint16_t *ix = (const uint16_t *)p;
  if (stride != n / 2) {
    indices(p, n / 576, tmp, r);
    ix = tmp;
  }
  lookup(ix, n / 4, table, (int32_t *)buf);
  return buf;
}
