#pragma once
#include "model.hpp"
// EAGLE-3, greedy linear drafts. Only the target may commit a token.
struct Draft {
  Engine &model;
  File &f;
  struct KV {
    float key[1024], value[1024];
  };
  KV cache[3][MAXT + 16];
  float feature[D], rec[D];
  int length = 0;
  Draft(Engine &e) : model(e), f(e.f) { f.get("draft.fuse_ch_weight", 16 * D); }
  const float *param(string name) { return f.get("draft." + name); }
  void mul(string name, const float *x, float *out, int rows, int cols = D) {
    auto w = f.get<half>("draft." + name, (size_t)rows * cols);
#pragma omp parallel for
    for (int i = 0; i < rows; i++)
      products<half, 1>(w + i * cols, &x, cols, out + i);
  }
  void rope(float *x, int heads, int pos, const float *weight) {
    for (int h = 0; h < heads; h++)
      rms(x + h * 128, 128, weight);
    for (int i = 0; i < 64; i++) {
      float theta = pos * powf(1000000.f, -i / 64.f), c = cosf(theta),
            s = sinf(theta);
      for (int h = 0; h < heads; h++) {
        auto v = x + h * 128 + i;
        float a = v[0], b = v[64];
        v[0] = a * c - b * s;
        v[64] = b * c + a * s;
      }
    }
  }
  void append(const float *taps, int pos) {
    float values[4][D], x[D];
    for (int k = 0; k < 4; k++) {
      copy_n(taps + D * k, D, values[k]);
      rms(values[k], D, param("tap_norm." + to_string(k)));
    }
    for (int j = 0; j < 4; j++) {
      auto weights = param("fuse_ch_weight") + j * 4 * D;
      fill_n(x, D, 0.f);
      for (int k = 0; k < 4; k++)
        for (int i = 0; i < D; i++)
          x[i] += weights[k * D + i] * values[k][i];
      if (j == 3) {
        rms(x, D, param("input_dflare_norm"));
        copy_n(x, D, feature);
        break;
      }
      string p = "E" + to_string(j) + ".";
      rms(x, D, param(p + "dflare_norm"));
      auto &kv = cache[j][pos];
      mul(p + "attn.k_proj_ctx", x, kv.key, 1024);
      mul(p + "attn.v_proj_ctx", x, kv.value, 1024);
      rope(kv.key, 8, pos, param(p + "k_norm_ctx"));
    }
    length = pos + 1;
  }
  int step(int token, int depth) {
    int pos = length + depth;
    float x[D], z[D], q[3072], attn[3072], gate[9216], up[9216];
    model.embedding(token, x);
    const float *bias = param("step_bias"),
                *gain = param(depth ? "gate_rec" : "gate_tgt");
    if (depth)
      rms(rec, D, param("rec_norm"));
    for (int i = 0; i < D; i++)
      x[i] += bias[i] + gain[i] * (depth ? rec[i] : feature[i]);
    for (int j = 0; j < 3; j++) {
      string p = "E" + to_string(j) + ".";
      copy_n(x, D, z);
      rms(z, D, param(p + "in_norm"));
      auto &kv = cache[j][pos];
      mul(p + "attn.q_proj", z, q, 3072);
      mul(p + "attn.k_proj", z, kv.key, 1024);
      mul(p + "attn.v_proj", z, kv.value, 1024);
      rope(q, 24, pos, param(p + "q_norm"));
      rope(kv.key, 8, pos, param(p + "k_norm"));
#pragma omp parallel for
      for (int h = 0; h < 24; h++) {
        float scores[MAXT + 16];
        int off = h / 3 * 128;
        for (int t = 0; t <= pos; t++)
          scores[t] = dot(q + h * 128, cache[j][t].key + off, 128) / sqrtf(128);
        soft(scores, pos + 1);
        float *v = attn + h * 128;
        fill_n(v, 128, 0.f);
        for (int t = 0; t <= pos; t++)
          for (int k = 0; k < 128; k++)
            v[k] += scores[t] * cache[j][t].value[off + k];
      }
      mul(p + "attn.o_proj", attn, z, D, 3072);
      for (int i = 0; i < D; i++)
        z[i] = x[i] += z[i];
      rms(z, D, param(p + "post_norm"));
      mul(p + "mlp.gate_proj", z, gate, 9216);
      mul(p + "mlp.up_proj", z, up, 9216);
      for (int i = 0; i < 9216; i++)
        gate[i] *= sig(gate[i]) * up[i];
      mul(p + "mlp.down_proj", gate, z, D, 9216);
      for (int i = 0; i < D; i++)
        x[i] += z[i];
    }
    copy_n(x, D, rec);
    rms(x, D, param("norm.weight"));
    model.head.apply(x, z);
    auto head = f.get<half>("head.t1");
    float scores[32826];
#pragma omp parallel for
    for (int i = 0; i < 32768; i++) {
      const float *v = z;
      products<half, 1>(head + i * D, &v, D, scores + i);
    }
    mv(f.get("head.t0_w"), x, scores + 32768, 58, D);
    return f.get<int>("draft.vocab_ids",
                      32826)[max_element(scores, scores + 32826) - scores];
  }
};
