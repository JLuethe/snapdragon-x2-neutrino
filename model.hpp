#pragma once
#include "kernel.hpp"
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <omp.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
using namespace std;
using json = nlohmann::json;
constexpr int D = 2304, V = 200058, MAXT = 1024, B = 64;
struct File {
  struct Span {
    const uint8_t *p;
    size_t bytes;
  };
  struct Hash {
    using is_transparent = void;
    size_t operator()(string_view k) const { return hash<string_view>{}(k); }
  };
  unordered_map<string, Span, Hash, equal_to<>> entries;
  uint8_t *base;
  size_t len;
  File(const string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 4194304)
      throw runtime_error("cannot open X2 model");
    len = st.st_size;
    base = (uint8_t *)mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED || memcmp(base, "GHOSTX21", 8))
      throw runtime_error("invalid X2 file");
    uint32_t n;
    memcpy(&n, base + 8, 4);
    if (n > 4194304 - 12)
      throw runtime_error("bad directory");
    auto h = json::parse(base + 12, base + 12 + n);
    if (h.at("size") != len)
      throw runtime_error("incomplete model");
    for (auto &[k, e] : h.at("entries").items()) {
      size_t at = e.at(0), bytes = e.at(1);
      if (at % 128 || at > len || bytes > len - at)
        throw runtime_error("bad range " + k);
      entries[k] = {base + at, bytes};
    }
  }
  ~File() { munmap(base, len); }
  template <class T = float>
  const T *get(string_view k, size_t count = 1) const {
    auto it = entries.find(k);
    if (it == entries.end() || it->second.bytes / sizeof(T) < count)
      throw runtime_error("missing or short " + string(k));
    return reinterpret_cast<const T *>(it->second.p);
  }
};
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
// Fuse the first two stages across four adjacent butterflies. All model
// widths are powers of two and multiples of 16. Preserve FP32 operation order.
inline void rotate_blocks(float *x, int rows, int n) {
  for (int i = 0; i < rows; ++i, x += n) {
    for (int j = 0; j < n; j += 16) {
      auto v = vld4q_f32(x + j);
      auto a = v.val[0] + v.val[1], b = v.val[0] - v.val[1];
      auto c = v.val[2] + v.val[3], d = v.val[2] - v.val[3];
      float32x4x4_t y = {{a + c, b + d, a - c, b - d}};
      vst4q_f32(x + j, y);
    }
    for (int s = 4; s < n; s *= 2)
      for (int j = 0; j < n; j += s * 2)
        for (int k = j; k < j + s; k += 4) {
          auto a = vld1q_f32(x + k), b = vld1q_f32(x + k + s);
          vst1q_f32(x + k, a + b);
          vst1q_f32(x + k + s, a - b);
        }
  }
}
struct Rotation {
  const float *q, *sg;
  int g, n;
  Rotation(const File &f, string prefix, string type, int groups, int width)
      : q(f.get(prefix + "Q" + type, groups * groups)),
        sg(f.get(prefix + "sg" + type, width)), g(groups), n(width / groups) {}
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
};
struct Expert {
  const uint8_t *p;
  const int32_t *lut;
  int r, stride;
  Expert() = default;
  Expert(File &f, string name, int rate, int n) {
    lut = f.get<int32_t>("table.exp", 65536);
    r = rate;
    stride = f.entries.at(name).bytes / D;
    if (r < 4 || r > 8 ||
        (stride != n * r / 32 && stride != n / 2 && stride != n))
      throw runtime_error("invalid expert");
    p = f.get<uint8_t>(name, D * stride);
  }
};
struct Layer {
  File &f;
  string pre, side;
  Rotation att, o, gu, dn;
  Expert experts[2][128];
  const float *alpha[2];
  const half *w[6];
  // Views refer to immutable keys owned by the mapped file directory.
  unordered_map<string_view, const float *> params;
  const float *s(string_view k) const { return params.at(k); }
  const float *norm[3], *gate[4][3]{}, *conv_w[2], *dynamic[2]{};
  const float *corr[2][2]{};
  Layer(File &file, int i)
      : f(file), pre(string("L") + (i < 10 ? "0" : "") + to_string(i) + "."),
        side("side.layers." + to_string(i) + "."),
        att(f, pre, ".attn_in", 9, D), o(f, pre, ".o_in", 3, 3072),
        gu(f, pre, ".gu", 9, D), dn(f, pre, ".dn", 9, 1152) {
    for (const auto &[key, span] : f.entries)
      if (key.starts_with(side))
        params.emplace(string_view(key).substr(side.size()), f.get(key));
    bool full = i % 6 == 5;
    for (int j = 0; j < 3; j++)
      norm[j] =
          s((full ? string(1, "qkv"[j]) + "_" : "") + "input_layernorm.weight");
    if (i >= 6 && i < 18) {
      int j = 0;
      for (string k : {"q", "k", "v", "mlp"}) {
        k += "_message_gate.";
        gate[j][0] = s(k + "down_proj.weight");
        gate[j][1] = s(k + "message_gate_proj.weight");
        gate[j++][2] = s(k + "forget_gate_proj.weight");
      }
    }
    for (int j = 0; j < 2; j++) {
      string k = j ? "self_attn.v_proj.sconv." : "self_attn.k_proj.sconv.";
      if (full)
        dynamic[j] = s(k + "weight_proj.weight");
      conv_w[j] = s(k + (full ? "static_weight" : "conv1d.weight"));
      string p = pre + (j ? "attn.o." : "attn.q.");
      if (f.entries.count(p + "eora_A")) {
        corr[j][0] = f.get(p + "eora_B");
        corr[j][1] = f.get(p + "eora_A");
      }
    }
    int j = 0;
    for (string k : {"q", "k", "v", "og", "rel", "o"})
      w[j++] = f.get<half>(pre + "attn." + k);
    for (int c = 0; c < 2; c++) {
      string k = pre + (c ? "dn" : "gu");
      auto rates = f.get<uint32_t>(k + ".rates", 128);
      alpha[c] = f.get(k + ".alpha", 128 * D);
      for (int e = 0; e < 128; e++)
        experts[c][e] = Expert(f, k + to_string(e), rates[e], c ? 1152 : D);
    }
  }
};
struct State {
  float k[1024], v[1024], kc[1024], vc[1024], post[D], mlp[D];
};
struct alignas(128) Frame {
  float cur[D], blocks[5][D], initial[D], bank[2][D], messages[4][D], mix[3][D];
  float x[3][D], z[3][D], q[3072], k[1024], v[1024], og[3072], rel[384],
      sink[24], ox[3072], y[D];
  float in[D], gate[8][D], hidden[8][1152], down[8][D], scores[8], taps[4][D];
  int ids[8];
  int8_t qin[D], qh[8][1152];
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
inline void conv(State *history, int pos, float *x, int n, float *saved,
                 const float *w, const float *dyn = nullptr) {
  copy_n(x, n, saved);
  for (int lag = 0; lag <= min(3, pos); lag++) {
    const State &prior = history[pos - lag];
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
struct Engine {
  File f;
  Rotation emb, head;
  vector<Layer> layers;
  unique_ptr<State[]> hist;
  unique_ptr<Frame[]> frames;
  int pos = 0;
  bool approximate = false;
  struct Group {
    int count = 0, token[B], slot[B];
  };
  Group groups[128];
  int active[128], ng;
  explicit Engine(string path)
      : f(path), emb(f, "embed.", "", 9, D), head(f, "head.", "", 9, D),
        hist(new State[MAXT * 48]), frames(new Frame[B]) {
    layers.reserve(24);
    for (int i = 0; i < 24; i++)
      layers.emplace_back(f, i);
  }
  void embedding(int id, float *x) {
    if (id < 0 || id >= V)
      throw runtime_error("invalid token");
    unsigned tier = f.get<uint8_t>("embed.tier_of_tok", V)[id],
             row = f.get<unsigned>("embed.row_of_tok", V)[id];
    float tmp[D];
    if (tier == 3)
      copy_n(f.get("embed.t0_w") + row * D, D, x);
    else {
      if (tier == 2) {
        float scale = f.get("embed.tail_al")[row] / 32;
        auto w = f.get<int8_t>("embed.tail") + row * D;
        for (int j = 0; j < D; j++)
          tmp[j] = w[j] * scale;
      } else {
        auto w = f.get<half>(tier ? "embed.q3_" : "embed.q4_") + row * D;
        for (int j = 0; j < D; j++)
          tmp[j] = w[j];
      }
      emb.apply(tmp, x, true);
    }
    rms(x, D, f.get("side.embed_tokens.embed_norm.weight"));
  }
  void logits(const float *x, float *out) {
    alignas(128) float z[D];
    head.apply(x, z);
    auto a = f.get<half>("head.t1"), b = f.get<half>("head.t2");
    auto tail = f.get<int8_t>("head.tail");
    auto alpha = f.get("head.t3_al"), special = f.get("head.t0_w");
    auto perm = f.get<unsigned>("head.inv_perm", V);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < 200000; j++) {
      float v;
      const float *input = z;
      if (j < 98304)
        products<half, 1>(j < 32768 ? a + j * D : b + (j - 32768) * D, &input,
                          D, &v);
      else {
        products<int8_t, 1>(tail + (j - 98304) * D, &input, D, &v);
        v *= alpha[j - 98304] / 32;
      }
      raw[j] = v;
    }
    mv(special, x, raw + 200000, 58, D);
    for (int i = 0; i < V; i++)
      out[i] = 30 * tanhf(raw[perm[i]] / 30);
  }
  float raw[V];
  void project(Layer &l, int batch, bool output, bool shared) {
    static constexpr int end[] = {3072, 4096, 5120, 8192, 8576};
#pragma omp parallel for schedule(static)
    for (int j = 0; j < (output ? D : 8576); j++) {
      int k = output ? 5 : 0;
      while (k < 5 && j >= end[k])
        k++;
      int col = k == 5 ? 3072 : D, row = k == 5 || !k ? j : j - end[k - 1];
      const float *inputs[B];
      float vals[B];
      for (int i = 0; i < batch; i++)
        inputs[i] =
            output ? frames[i].ox : frames[i].z[(shared || k > 2) ? 0 : k];
      gemmrow(l.w[k] + row * col, inputs, col, batch, vals);
      for (int i = 0; i < batch; i++) {
        Frame &a = frames[i];
        float *dst[] = {a.q, a.k, a.v, a.og, a.rel, a.y};
        dst[k][row] = vals[i];
      }
    }
  }
  void correction(Layer &l, bool output, float *x, float *y) {
    if (!l.corr[output][0])
      return;
    float z[32], v[3072];
    mv(l.corr[output][0], x, z, 32, output ? 3072 : D);
    mv(l.corr[output][1], z, v, output ? D : 3072, 32);
    for (int i = 0; i < (output ? D : 3072); i++)
      y[i] += v[i];
  }
  void prepare(Layer &l, Frame &a, int i, int blocks, bool loop) {
    bool full = i % 6 == 5;
    if (i)
      residual(a, blocks, l.s("attention_input.query"), a.mix[0], full ? 3 : 1);
    else
      copy_n(a.cur, D, a.mix[0]);
    for (int j = 0; j < (full || loop ? 3 : 1); j++) {

      copy_n(a.mix[full ? j : 0], D, a.x[j]);
      if (loop)
        control(l, j, a.messages[j], a.x[j]);
      rms(a.x[j], D, l.norm[j]);
      l.att.apply(a.x[j], a.z[j]);
    }
    mv(l.s("self_attn.sink_proj.weight"), a.x[0], a.sink, 24, D);
  }
  void keys(Layer &l, Frame &a, State *h, int t, bool full) {
    correction(l, false, a.x[0], a.q);
    for (int j = 0; j < 2; j++) {

      float *x = j ? a.v : a.k;
      float dyn[32];
      if (full)
        mv(l.dynamic[j], a.x[j + 1], dyn, 32, D);
      conv(h, t, x, 1024, j ? h[t].vc : h[t].kc, l.conv_w[j],
           full ? dyn : nullptr);
    }
    for (int j = 0; j < 8; j++) {
      clip(a.k + j * 128, 128, 22.627417f);
      rms(a.v + j * 128, 128);
    }
    copy_n(a.k, 1024, h[t].k);
    copy_n(a.v, 1024, h[t].v);
  }
  void attention(Layer &l, Frame &a, State *h, int t) {
    auto qs = l.s("self_attn.q_proj.norm.scale"),
         rs = l.s("self_attn.relative_position_bias.norm.scale"),
         rp = l.s("self_attn.relative_position_bias.proj");
    for (int j = 0; j < 24; j++) {
      auto q = a.q + 128 * j, r = a.rel + 16 * j;
      clip(q, 128, 22.627417f, qs + j * 128);
      clip(r, 16, 8, rs + j * 16);
      float score[MAXT + 1];
      int offset = (j / 3) * 128;
      for (int lag = 0; lag <= t; lag++) {
        float v = dot(q, h[t - lag].k + offset, 128) / sqrtf(128);
        for (int k = 0; k < 16; k++)
          v += r[k] * rp[k * 1024 + lag];
        score[lag] = v;
      }
      score[t + 1] = a.sink[j];
      soft(score, t + 2);
      fill_n(q, 128, 0.f);
      for (int lag = 0; lag <= t; lag++)
        for (int k = 0; k < 128; k++)
          q[k] += h[t - lag].v[offset + k] * score[lag];
    }
    for (int j = 0; j < 3072; j++)
      a.q[j] *= sig(a.og[j]);
    l.o.apply(a.q, a.ox);
  }
  void route(Layer &l, Frame &a, int i, int blocks, bool loop) {
    if (i % 6 == 0)
      copy_n(a.cur, D, a.blocks[blocks++]);
    else
      for (int j = 0; j < D; j++)
        a.y[j] += a.cur[j];
    copy_n(a.y, D, a.cur);
    float x[D], p[128];
    int ids[128];
    residual(a, blocks, l.s("mlp_input.query"), x);
    if (loop)
      control(l, 3, a.messages[3], x);
    rms(x, D, l.s("post_attention_layernorm.weight"));
    mv(l.s("mlp.gate.weight"), x, p, 128, D);
    auto bias = f.get("router_bias") + 128 * i;
    for (int j = 0; j < 128; j++) {
      ids[j] = j;
      p[j] = sig(p[j]);
    }
    partial_sort(ids, ids + 8, ids + 128,
                 [&](int a, int b) { return p[a] + bias[a] > p[b] + bias[b]; });
    float total = 0;
    for (int k = 0; k < 8; k++)
      total += p[ids[k]];
    for (int k = 0; k < 8; k++) {
      a.ids[k] = ids[7 - k];
      a.scores[k] = p[ids[7 - k]] * 8 / total;
    }
    l.gu.apply(x, a.in);
    if (approximate)
      a.scale[8] = quantize(a.in, a.qin, D);
  }
  void experts(Layer &l, int c) {
    int n = c ? 1152 : D;
#pragma omp parallel for schedule(static)
    for (int job = 0; job < ng * (D / 4); job++) {
      int e = active[job / (D / 4)], row = job % (D / 4) * 4;
      auto &group = groups[e];
      auto &ex = l.experts[c][e];
      int count = group.count;
      const float *x[B];
      float *out[B];
      for (int k = 0; k < count; k++) {
        auto &a = frames[group.token[k]];
        int slot = group.slot[k];
        x[k] = c ? a.hidden[slot] : a.in;
        out[k] = c ? a.down[slot] : a.gate[slot];
      }
      alignas(128) int8_t temp[4 * D];
      auto p = ex.p + row * ex.stride;
      if (row + 4 < D)
        __builtin_prefetch(p + 4 * ex.stride, 0, 0);
      if (ex.stride != n) {
        for (int i = 0; i < 4; i++)
          unpackrow(p + i * ex.stride, ex.stride, ex.r, n, ex.lut,
                    temp + i * n);
        p = (const uint8_t *)temp;
      }
      float results[4][B];
      if (approximate) {
        for (int k = 0; k < count; k++) {
          auto &a = frames[group.token[k]];
          int slot = group.slot[k];
          float dots[4];
          dot8<4>((const int8_t *)p, c ? a.qh[slot] : a.qin, n, dots);
          for (int i = 0; i < 4; i++)
            results[i][k] = dots[i] * a.scale[c ? slot : 8];
        }
      } else
        for (int i = 0; i < 4; i++)
          gemmrow((const int8_t *)p + i * n, x, n, count, results[i]);
      for (int i = 0; i < 4; i++) {
        int r = c ? row + i : (row + i) / 2 + (i % 2) * 1152;
        float scale = l.alpha[c][e * D + r] / 32;
        for (int k = 0; k < count; k++)
          out[k][r] = scale * results[i][k];
      }
    }
  }
  void layer(int i, int visit, int blocks, int batch, bool loop) {
    // Cache one convolution history per physical visit, including each loop
    // pass.
    auto &l = layers[i];
    State *h = hist.get() + visit * MAXT;
#pragma omp parallel for if (batch > 1)
    for (int b = 0; b < batch; b++)
      prepare(l, frames[b], i, blocks, loop);
    project(l, batch, false, !loop && i % 6 != 5);
    for (int b = 0; b < batch; b++)
      keys(l, frames[b], h, pos + b, i % 6 == 5);
#pragma omp parallel for if (batch > 1)
    for (int b = 0; b < batch; b++)
      attention(l, frames[b], h, pos + b);
    project(l, batch, true, false);
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      correction(l, true, a.q, a.y);
      conv(h, pos + b, a.y, D, h[pos + b].post,
           l.s("post_attention_convolution.conv1d.weight"));
    }
#pragma omp parallel for if (batch > 1)
    for (int b = 0; b < batch; b++)
      route(l, frames[b], i, blocks, loop);
    // Bucket routes across tokens before loading each expert.
    ng = 0;
    for (auto &g : groups)
      g.count = 0;
    for (int b = 0; b < batch; b++)
      for (int k = 0; k < 8; k++) {
        int e = frames[b].ids[k];
        auto &g = groups[e];
        if (!g.count)
          active[ng++] = e;
        g.token[g.count] = b;
        g.slot[g.count++] = k;
      }
    experts(l, 0);
#pragma omp parallel for
    for (int j = 0; j < 8 * batch; j++) {
      auto &a = frames[j / 8];
      int k = j % 8;
      float temp[1152];
      for (int z = 0; z < 1152; z++) {
        float g = a.gate[k][z], u = a.gate[k][1152 + z];
        temp[z] = 100 * tanhf(g / 4) * sig(g) * tanhf(u / 25);
      }
      l.dn.apply(temp, a.hidden[k]);
      if (approximate)
        a.scale[k] = quantize(a.hidden[k], a.qh[k], 1152);
    }
    experts(l, 1);
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      fill_n(a.y, D, 0.f);
      for (int k = 0; k < 8; k++)
        for (int j = 0; j < D; j++)
          a.y[j] += a.scores[k] * a.down[k][j];
      conv(h, pos + b, a.y, D, h[pos + b].mlp,
           l.s("post_mlp_convolution.conv1d.weight"));
      for (int j = 0; j < D; j++)
        a.cur[j] += a.y[j];
    }
  }
  void forward(const int *ids, int batch) {
    if (batch < 1 || batch > B || pos + batch > MAXT)
      throw runtime_error("context or batch limit");
    for (int b = 0; b < batch; b++)
      embedding(ids[b], frames[b].cur);
    for (int i = 0; i < 6; i++)
      layer(i, i, i ? 1 : 0, batch, false);
    for (int b = 0; b < batch; b++)
      copy_n(frames[b].cur, D, frames[b].initial);
    // Restart from the prelude and mix the previous pass into the message
    // gates.
    for (int rep = 0; rep < 3; rep++) {
      if (rep)
        for (int b = 0; b < batch; b++) {
          auto &a = frames[b];
          copy_n(a.blocks[2], D, a.bank[0]);
          copy_n(a.cur, D, a.bank[1]);
          copy_n(a.initial, D, a.cur);
        }
      for (int i = 6; i < 18; i++) {
        if (rep)
          for (int b = 0; b < batch; b++) {
            auto &a = frames[b];
            const float *states[] = {a.bank[0], a.bank[1]};
            mix(states, 2, f.get("side.message_input.query") + (i - 6) * 4 * D,
                a.messages[0], 4);
          }
        layer(i, i + 12 * rep, (i + 5) / 6, batch, rep);
      }
      for (int b = 0; b < batch; b++)
        copy_n(frames[b].cur, D, frames[b].taps[rep]);
    }
    for (int i = 18; i < 24; i++)
      layer(i, i + 24, (i + 5) / 6, batch, false);
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      residual(a, 4, f.get("side.final_input.query"), a.taps[3]);
      rms(a.taps[3], D, f.get("side.norm.weight"));
    }
    pos += batch;
  }
};
