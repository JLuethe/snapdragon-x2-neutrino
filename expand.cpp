#include <cstdint>
#include <cstring>
template <int R> void expand(const uint8_t *p, int blocks, uint16_t *out) {
  for (int b = 0; b < blocks; ++b, p += 18 * R) {
    uint32_t prev = (p[18 * R - 2] << 8) | p[18 * R - 1];
    for (int j = 0; j < 18; j++) {
      uint64_t raw = 0;
      memcpy(&raw, p + j * R, R);
      raw = __builtin_bswap64(raw) >> (64 - 8 * R);
#pragma GCC unroll 8
      for (int k = 0; k < 8; ++k) {
        uint16_t i = raw >> ((7 - k) * R);
        if ((k + 1) * R < 16)
          i |= prev << ((k + 1) * R);
        *out++ = i;
      }
      prev = raw;
    }
  }
}
extern "C" void indices(const uint8_t *p, int blocks, uint16_t *out, int r) {
  switch (r) {
#define R(n)                                                                   \
  case n:                                                                      \
    expand<n>(p, blocks, out);                                                 \
    break
    R(4);
    R(5);
    R(6);
    R(7);
    R(8);
#undef R
  }
}
extern "C" void lookup(const uint16_t *idx, int n, const int32_t *t,
                       int32_t *y) {
  for (int i = 0; i < n; i++)
    y[i] = t[idx[i]];
}
