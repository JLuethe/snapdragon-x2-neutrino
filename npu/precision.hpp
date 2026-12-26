#pragma once
// The image stores alternating K coefficients across the 32 output lanes.
// This diagnostic keeps both the input and the accumulator in float32.
struct WideProjection {
  const Half *w;
  const float **x;
  float **y;
  int rows, n, batch;
  static void apply(void *arg, int worker) {
    auto &m = *static_cast<WideProjection *>(arg);
    for (int j = 32 * worker; j < m.rows; j += 32 * Pool::N) {
      auto p = (const HVX_Vector *)(m.w + j * m.n);
      for (int b = 0; b < m.batch; b += 4) {
        int count = std::min(4, m.batch - b);
        HVX_Vector acc[4] = {};
        for (int k = 0; k < m.n; k += 2) {
          auto pair = Q6_Wsf_vcvt_Vhf(p[k / 2]);
          for (int i = 0; i < count; i++) {
            auto x = m.x[b + i] + k;
            acc[i] =
                kv::add(acc[i], kv::mul(Q6_V_lo_W(pair), kv::scalar(x[0])));
            acc[i] =
                kv::add(acc[i], kv::mul(Q6_V_hi_W(pair), kv::scalar(x[1])));
          }
        }
        for (int i = 0; i < count; i++)
          *(HVX_UVector *)(m.y[b + i] + j) = acc[i];
      }
    }
  }
};
struct ResidualInput {
  alignas(128) int8_t gu[D], dn[8][1152];
  float scale[9];
  void encode(const Frame &a, int c) {
    float tmp[D];
    int n = c ? 1152 : D;
    for (int k = 0; k < (c ? 8 : 1); k++) {
      int index = c ? k : 8;
      auto x = c ? a.hidden[k] : a.in;
      auto q = c ? a.qh[k] : a.qin;
      for (int j = 0; j < n; j++)
        tmp[j] = x[j] - q[j] * a.scale[index];
      scale[index] = quantize(tmp, c ? dn[k] : gu, n);
    }
  }
};
