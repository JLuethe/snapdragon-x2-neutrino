#pragma once
// Each 32-symbol group needs at most three byte ranges. The first starts
// at the current bit group, the others supply the two wraparound bytes.
// vlut32 ignores indices outside 0..31, so the masks combine with OR.
struct Plan {
  alignas(128) uint8_t masks[18][3][128];
  uint32_t last[32], src[18][3];
  void init(int rate) {
    int len = 18 * rate;
    memset(masks, 255, sizeof(masks));
    for (int v = 0; v < 18; v++) {
      int first = v * 4 * rate;
      src[v][0] = first;
      src[v][1] = first % len ? first - 2 : first + len - 2;
      src[v][2] = (v * 32 % 144 == 128) ? (v * 32 / 144 + 2) * len - 2 : first;
      for (int k = 0; k < 32; k++) {
        int i = v * 32 + k;
        int j = ((i % 144 + 1) * rate - 1) / 8;
        for (int t = 0; t < 3; t++) {
          unsigned byte = i / 144 * len + (len + j - t) % len;
          for (int z = 0; z < 3; z++) {
            unsigned off = byte - src[v][z];
            if (off < 32) {
              masks[v][z][k * 4 + t] = off;
              break;
            }
          }
        }
        last[k] = (-(k + 1) * rate) & 7;
      }
    }
  }
};
template <int R>
static inline void unpack_kernel(const uint8_t *p, int rate, int n, uint8_t *vt,
                                 int8_t *out) {
  if constexpr (R != 0)
    rate = R;
  auto &a = ((Plan *)(vt + 384 * 1024))[rate - 4];
  // Matrices in the staging arena have at least 128 bytes of read padding.
  for (int i = 0; i < n / 128; i++) {
    HVX_Vector window = Q6_V_vzero();
    // Only groups 4 and 13 cross a 144-symbol boundary.
    for (int j = 0; j < (i == 4 || i == 13 ? 3 : 2); j++) {
      auto lut = Q6_Vb_vshuff_Vb(*(const HVX_UVector *)(p + a.src[i][j]));
      window =
          Q6_Vb_vlut32or_VbVbVbI(window, *(HVX_Vector *)a.masks[i][j], lut, 0);
    }
    auto idx = R == 8 ? window : Q6_Vw_vlsr_VwVw(window, *(HVX_Vector *)a.last);
    auto off = Q6_V_vand_VV(Q6_Vw_vasl_VwR(idx, 2), Q6_V_vsplat_R(262140));
    Q6_vgather_ARMVw((HVX_Vector *)(out + 128 * i), (uintptr_t)vt, 262143, off);
  }
}
static void unpack(const uint8_t *p, int rate, int n, uint8_t *vt,
                   int8_t *out) {
  unpack_kernel<0>(p, rate, n, vt, out);
}
static int idot(const int8_t *w, const int8_t *x, int n) {
  HVX_Vector sum = Q6_V_vzero();
  for (int j = 0; j < n; j += 128)
    sum = Q6_Vw_vadd_VwVw(sum, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(w + j),
                                                *(const HVX_Vector *)(x + j)));
  for (int i = 64; i >= 4; i /= 2)
    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, i));
  return Q6_R_vextract_VR(sum, 0);
}
#include "dot_pair.hpp"
static const uint8_t *stage_rows(uint8_t *vt, const uint8_t *src, int stride) {
  auto dst = (HVX_Vector *)(vt + 1840 * 1024);
  for (int i = 0; i < stride / 4; i++)
    dst[i] = ((const HVX_Vector *)src)[i];
  return (uint8_t *)dst;
}
static int expert_test(Context *c, unsigned bytes) {
  auto b = c->base;
  int *a = (int *)b;
  int r = a[0], n = a[1], m = a[2];
  if (r < 4 || r > 8 || (n != 1152 && n != 2304) || m < 32 || m % 32 ||
      m > 2304 || bytes < 16384 + 262144 + n + m * (n * r / 32))
    return AEE_EBADPARM;
  auto lut = b + 16384;
  memcpy(c->vtcm, lut, 262144);
  auto x = (int8_t *)(lut + 262144);
  auto w = (uint8_t *)x + n;
  auto out = (int8_t *)(c->vtcm + 262144);
  for (int i = 0; i < m; i++) {
    if (i % 32 == 0)
      stage_rows(c->vtcm, w + i * (n * r / 32), n * r / 32);
    unpack(c->vtcm + 1840 * 1024 + i % 32 * (n * r / 32), r, n, c->vtcm, out);
    a[32 + i] = idot(out, x, n);
  }
  memcpy(b + 10240, out, n);
  return 0;
}
