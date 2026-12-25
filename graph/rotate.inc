  void apply(const float *x, float *y, bool inverse = false) const {
    alignas(128) float tmp[3072];
    for (int j = 0; j < g * n; j++)
      tmp[j] = inverse ? x[j] : sg[j] * x[j];
    for (int i = 0; i < g; i++) {
      float *out = y + i * n;
      fill_n(out, n, 0.f);
      for (int j = 0; j < g; j++) {
        float v = q[inverse ? j * g + i : i * g + j];
        for (int k = 0; k < n; k++)
          out[k] += v * tmp[j * n + k];
      }
    }
    rotate_blocks(y, g, n);
    float scale = 1 / sqrtf(n);
    for (int j = 0; j < g * n; j++)
      y[j] *= inverse ? scale * sg[j] : scale;
  }
