struct State {
#ifndef GHOST_HTP
  float k[1024], v[1024];
#endif
  float kc[1024], vc[1024], post[D], mlp[D];
};
#ifdef GHOST_HTP
struct History {
  State ring[kv::History];
  kv::Cache cache;
  int sibling = -1;
  State &operator[](int pos) { return ring[pos % kv::History]; }
};
#else
using History = State *;
#endif
struct alignas(128) Frame {
  float cur[D], blocks[5][D], initial[D], bank[2][D], messages[4][D], mix[3][D];
  float x[3][D], z[3][D], q[3072], k[1024], v[1024], og[3072], rel[384],
      sink[24], ox[3072], y[D];
  float in[D], gate[8][D], hidden[8][1152], down[8][D], scores[8], taps[4][D];
  int ids[8];
  alignas(128) int8_t qin[D], qh[8][1152];
  float scale[9];
};
inline void mix(const float *const *states, int count, const float *q,
                float *out, int nq = 1) {
  float tmp[6][D], score[6];
  for (int i = 0; i < count; i++) {
    copy_n(states[i], D, tmp[i]);
    rms(tmp[i], D);
  }
  for (int j = 0; j < nq; j++, out += D, q += D) {
    for (int i = 0; i < count; i++)
      score[i] = dot(tmp[i], q, D) / 48;
    soft(score, count);
    fill_n(out, D, 0.f);
    for (int i = 0; i < count; i++)
      for (int t = 0; t < D; t++)
        out[t] += tmp[i][t] * score[i];
  }
}
inline void residual(Frame &a, int count, const float *q, float *out,
                     int nq = 1) {
  const float *states[6];
  for (int i = 0; i < count; i++)
    states[i] = a.blocks[i];
  states[count] = a.cur;
  mix(states, count + 1, q, out, nq);
}
inline void control(const Layer &l, int idx, const float *msg, float *x) {
  float pair[2 * D], z[64], gain[D], forget[D];
  copy_n(x, D, pair);
  copy_n(msg, D, pair + D);
  rms(pair, D);
  rms(pair + D, D);

  mv(l.gate[idx][0], pair, z, 64, 2 * D);
  mv(l.gate[idx][1], z, gain, D, 64);
  mv(l.gate[idx][2], z, forget, D, 64);
  for (int j = 0; j < D; j++)
    x[j] = x[j] * (1 - tanhf(forget[j])) + msg[j] * tanhf(gain[j]);
}
inline void conv(History &history, int pos, float *x, int n, float *saved,
                 const float *w, const float *dyn = nullptr) {
  copy_n(x, n, saved);
#ifdef GHOST_HTP
  const int skip = pos == history.sibling;
#else
  constexpr int skip = 0;
#endif
  for (int lag = 0; lag <= min(3, pos - skip); lag++) {
    const State &prior = history[pos - lag - (lag ? skip : 0)];
    auto prev = saved == history[pos].kc     ? prior.kc
                : saved == history[pos].vc   ? prior.vc
                : saved == history[pos].post ? prior.post
                                             : prior.mlp;
    for (int j = 0; j < n; j++)
      x[j] += prev[j] * (dyn ? w[lag * n + j] + dyn[j / 128 * 4 + lag]
                             : w[j * 4 + 3 - lag]);
  }
  for (int j = 0; j < n; j++)
    x[j] /= dyn ? 3.f : sqrtf(5);
}

// Diagnostic wire order shared between native CPU and v81. Save the new
// convolution samples, so the entire causal history can be reconstructed.
constexpr int TraceWidth = D * 7 + 2048;
inline void snapshot_visit(float *out, const Frame &a, const State &h, int visit) {
  copy_n(a.cur, D, out);
  copy_n(h.kc, 1024, out + D);
  copy_n(h.vc, 1024, out + D + 1024);
  copy_n(h.post, D, out + D + 2048);
  copy_n(h.mlp, D, out + 2 * D + 2048);
  auto messages = out + 3 * D + 2048;
  if (visit >= 18 && visit < 42)
    memcpy(messages, a.messages, sizeof(a.messages));
  else
    fill_n(messages, 4 * D, 0.f);
}
