inline float sig(float v) { return 1 / (1 + expf(-v)); }
inline void rms(float *x, int n, const float *w = nullptr) {
  float s = 1 / sqrtf(dot(x, x, n) / n + 1e-6f);
  for (int i = 0; i < n; i++)
    x[i] *= s * (w ? w[i] : 1);
}
inline void clip(float *x, int n, float limit, const float *w = nullptr) {
  if (w)
    for (int j = 0; j < n; j++)
      x[j] *= w[j];
  float a = limit / sqrtf(max(limit * limit, dot(x, x, n)));
  for (int j = 0; j < n; j++)
    x[j] *= a;
}
inline void soft(float *x, int n) {
  float top = *max_element(x, x + n), z = 0;
  for (int j = 0; j < n; j++)
    z += x[j] = expf(x[j] - top);
  for (int j = 0; j < n; j++)
    x[j] /= z;
}
inline void mv(const float *w, const float *x, float *y, int m, int n) {
  for (int i = 0; i < m; i++)
    y[i] = dot(w + i * n, x, n);
}
