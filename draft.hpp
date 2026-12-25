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
  string prefix(int j) { return "E" + to_string(j) + "."; }
  string tap_key(int j) { return "tap_norm." + to_string(j); }
#include "graph/draft.inc"
  int project_draft(const float *x,const float *z) {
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
