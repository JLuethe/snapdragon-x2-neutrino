#pragma once
// Diagnostic 64x32 tile. For K <= 256 each signed product sum fits in 24
// bits. Add the unsigned activation correction per column, then read three
// bytes of the same accumulator without rounding or premature saturation.
static int int8_tile(Context *c, unsigned bytes) {
  if (c->ready || bytes < 128)
    return AEE_EBADPARM;
  unsigned k = *(unsigned *)c->base;
  if (!k || k > 256 || k % 32 || bytes != 128 + 96 * k)
    return AEE_EBADPARM;
  auto act = c->vtcm + 544 * 1024;
  auto weight = c->vtcm + 1152 * 1024;
  auto banks = (int *)(c->vtcm + 512 * 1024);
  auto result = c->vtcm + 1792 * 1024;
  auto x = (const int8_t *)(c->base + 128);
  auto w = x + 64 * k;
  for (int i = 0; i < 64; ++i)
    for (unsigned t = 0; t < k; ++t)
      act[(t / 32) * 2048 + i * 32 + t % 32] = x[i * k + t] + 128;
  for (int j = 0; j < 32; ++j) {
    int sum = 0;
    for (unsigned t = 0; t < k; ++t) {
      int v = w[j * k + t];
      sum += v;
      weight[t / 4 * 128 + j * 4 + t % 4] = (uint8_t)v;
    }
    for (int p = 0; p < 3; ++p) {
      banks[p * 64 + j] = (8 + 8 * p) << 10;
      banks[p * 64 + 32 + j] = (1 << 23) - 128 * sum;
    }
  }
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
  auto out = (int *)c->base;
  for (int i = 0; i < 2048; ++i)
    out[i] = ((int(result[i]) << 16) | (int(result[i + 2048]) << 8) |
              result[i + 4096]) -
             (1 << 23);
  return 0;
}
