#pragma once
#include "expert.hpp"
// 32x32 FP16 tiles. Two adjacent rows interleave in each activation vector.
// Weights alternate adjacent K values, with all 32 output channels in a vector.
using Half = __fp16;
static void hmx_multiply(uint8_t *vt, int n, int bank = 0) {
  auto bias = (uint32_t *)(vt + 512 * 1024);
  for (int i = 0; i < 32; i++) {
    bias[i] = 0x3c00;
    bias[32 + i] = 0;
  }
  auto x = vt + 544 * 1024, w = vt + (1152 + 320 * bank) * 1024,
       y = vt + 1792 * 1024;
  asm volatile("bias = mxmem2(%0)" ::"r"(bias) : "memory");
  asm volatile("mxclracc.hf" ::: "memory");
  for (int j = 0; j < n * 64; j += 65536) {
    int len = n * 64 - j;
    if (len > 65536)
      len = 65536;
    asm volatile(
        "{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }" ::
            "r"(x + j),
        "r"(w + j), "r"(len - 1)
        : "memory");
  }
  asm volatile("mxmem(%0,%1):after.hf = acc" ::"r"(y), "r"(0) : "memory");
}
static int hmx_test(Context *c, unsigned bytes) {
  if (bytes < 6144)
    return AEE_EBADPARM;
  auto vt = c->vtcm;
  memcpy(vt + 544 * 1024, c->base + 2048, 2048);
  memcpy(vt + 1152 * 1024, c->base + 4096, 2048);
  hmx_multiply(vt, 32);
  memcpy(c->base, vt + 1792 * 1024, 2048);
  return 0;
}
// Pack 32 on-demand expert rows directly into HMX's K-major tile order.
// Each HVX scatter lane writes an adjacent pair of K coefficients.
static void expert_tile(uint8_t *vt, const uint8_t *src, int r, int n) {
  auto w = vt + 1152 * 1024;
  auto rowbuf = (int8_t *)(vt + 262144);
  alignas(128) int32_t offsets[32];
  for (int i = 0; i < 32; i++)
    offsets[i] = i * 128;
  for (int row = 0; row < 32; row++) {
    unpack(src + row * (n * r / 32), r, n, vt, rowbuf);
    for (int k = 0; k < n; k += 128) {
      auto pair = Q6_Wh_vunpack_Vb(*(HVX_Vector *)(rowbuf + k));
      auto lo = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(pair));
      auto hi = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(pair));
      auto off =
          Q6_Vw_vadd_VwVw(*(HVX_Vector *)offsets, Q6_V_vsplat_R(row * 4));
      Q6_vscatter_RMVwV((uintptr_t)(w + k * 64), 4095, off, lo);
      Q6_vscatter_RMVwV((uintptr_t)(w + k * 64 + 4096), 4095, off, hi);
    }
  }
  asm volatile("vmem(%0+#0):scatter_release\n v0 = vmem(%0+#0)" ::"r"(w)
               : "v0", "memory");
  hmx_multiply(vt, n);
}
static int tile_probe(Context *c, unsigned bytes) {
  auto b = c->base;
  auto vt = c->vtcm;
  int r = ((int *)b)[0], n = ((int *)b)[1];
  if ((n != 1152 && n != 2304) || r < 4 || r > 8 ||
      bytes < 16384 + 262144 + n + n * r)
    return AEE_EBADPARM;
  memcpy(vt, b + 16384, 262144);
  auto x = (int8_t *)(b + 16384 + 262144);
  auto a = (Half *)(vt + 544 * 1024);
  memset(a, 0, n * 64);
  for (int j = 0; j < n; j++)
    a[j / 32 * 1024 + 2 * (j % 32)] = x[j] / 128.f;
  expert_tile(vt, (uint8_t *)x + n, r, n);
  auto y = (Half *)(vt + 1792 * 1024);
  for (int j = 0; j < 32; j++)
    ((float *)b)[32 + j] = y[2 * j] * 128.f;
  return 0;
}
