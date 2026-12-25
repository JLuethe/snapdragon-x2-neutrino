#pragma once
#include "hmx.hpp"
#include "kv.hpp"
#define GHOST_HTP 1
#include <algorithm>
#include <math.h>
#include <new>
using namespace std;
constexpr int D = 2304, V = 200058, B = 17, MAXT = 8192, MB = 1 << 20;
constexpr int STAGE = MB, EXPERT = 96 * MB, STATE = 352 * MB, CACHE = 392 * MB,
              GLOBAL_SIZE = 1168 * MB;
struct Tag {
  unsigned hash;
  Tag(const char *p) : hash(2166136261u) { append(p); }
  static Tag draft(const char *p) { return Tag("draft.") + p; }
  void append(const char *p) {
    while (*p)
      hash = (hash ^ unsigned(*p++)) * 16777619u;
  }
  Tag operator+(const char *p) const {
    auto k = *this;
    k.append(p);
    return k;
  }
};
struct File {
  uint8_t *base;
  const uint8_t *find(Tag k) const {
    auto p = (const unsigned *)base;
    for (unsigned i = 0; i < p[0] && i < 340; i++)
      if (p[3 * i + 1] == k.hash)
        return base + p[3 * i + 2];
    return nullptr;
  }
  template <class T = float> const T *get(Tag k) const {
    return (const T *)find(k);
  }
};
static float dot(const float *x, const float *y, int n) {
  float sum = 0;
  if (n % 32 == 0) {
    auto z = Q6_V_vzero();
    for (int j = 0; j < n; j += 32)
      z = Q6_Vsf_vadd_VsfVsf(z,
                             Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)(x + j),
                                                *(const HVX_UVector *)(y + j)));
    for (int j = 64; j >= 4; j /= 2)
      z = Q6_Vsf_vadd_VsfVsf(z, Q6_V_vror_VR(z, j));
    memcpy(&sum, &z, 4);
  } else
    for (int j = 0; j < n; j++)
      sum += x[j] * y[j];
  return sum;
}
static float quantize(const float *x, int8_t *y, int n) {
  float peak = 1e-20f;
  for (int j = 0; j < n; j++)
    peak = max(peak, fabsf(x[j]));
  float scale = peak / 127.f;
  for (int j = 0; j < n; j++)
    y[j] = (int8_t)roundf(x[j] / scale);
  return scale;
}
#include "../graph/math.inc"
static void rotate_blocks(float *x, int rows, int n) {
  for (int i = 0; i < rows; i++, x += n)
    for (int s = 1; s < n; s *= 2)
      for (int j = 0; j < n; j += s * 2)
        for (int k = j; k < j + s; k++) {
          float a = x[k], b = x[k + s];
          x[k] = a + b;
          x[k + s] = a - b;
        }
}
struct Rotation {
  const float *q, *sg;
  int g, n;
  Rotation(File f, const char *qname, const char *sname, int groups, int width)
      : q(f.get(qname)), sg(f.get(sname)), g(groups), n(width / groups) {}
#include "../graph/rotate.inc"
};
struct Layer {
  File m;
  Rotation att, o, gu, dn;
  const float *norm[3], *gate[4][3], *conv_w[2], *dynamic[2], *corr[2][2];
  const float *s(Tag name) const { return m.get(name); }
  Layer(File f, int i)
      : m(f), att(f, "Q.attn_in", "sg.attn_in", 9, D),
        o(f, "Q.o_in", "sg.o_in", 3, 3072), gu(f, "Q.gu", "sg.gu", 9, D),
        dn(f, "Q.dn", "sg.dn", 9, 1152) {
    const char *prefix[] = {"q_", "k_", "v_", "mlp_"};
    for (int j = 0; j < 4; j++) {
      Tag p = Tag(prefix[j]) + "message_gate.";
      gate[j][0] = s(p + "down_proj.weight");
      gate[j][1] = s(p + "message_gate_proj.weight");
      gate[j][2] = s(p + "forget_gate_proj.weight");
      if (j < 3)
        norm[j] =
            s(Tag(i % 6 == 5 ? prefix[j] : "") + "input_layernorm.weight");
    }
    for (int j = 0; j < 2; j++) {
      Tag k = j ? "self_attn.v_proj.sconv." : "self_attn.k_proj.sconv.";
      dynamic[j] = s(k + "weight_proj.weight");
      conv_w[j] = s(k + (i % 6 == 5 ? "static_weight" : "conv1d.weight"));
      Tag p = j ? "attn.o." : "attn.q.";
      corr[j][0] = s(p + "eora_B");
      corr[j][1] = s(p + "eora_A");
    }
  }
};
#include "../graph/state.inc"
static void dense(uint8_t *vt, const Half *w, const float **in, float **out,
                  int rows, int n, int batch, bool reuse = false) {
  auto a = (Half *)(vt + 544 * 1024);
  auto y = (Half *)(vt + 1792 * 1024);
  if (!reuse) {
    memset(a, 0, n * 64);
    for (int b = 0; b < batch; b++)
      for (int k = 0; k < n; k++)
        a[k / 32 * 1024 + b / 2 * 64 + 2 * (k % 32) + b % 2] = in[b][k];
  }
  for (int j = 0; j < rows; j += 32) {
    auto dest = (HVX_Vector *)(vt + 1152 * 1024);
    auto src = (const HVX_Vector *)(w + j * n);
    for (int v = 0; v < n / 2; v += 4) {
      dest[v] = src[v];
      dest[v + 1] = src[v + 1];
      dest[v + 2] = src[v + 2];
      dest[v + 3] = src[v + 3];
    }
    hmx_multiply(vt, n);
    for (int b = 0; b < batch; b++)
      for (int k = 0; k < 32; k++)
        out[b][j + k] = y[b / 2 * 64 + 2 * k + b % 2];
  }
}
struct Engine {
  File f;
  uint8_t *layers[24]{}, *experts[24][2][128]{};
  unsigned stage = STAGE;
  File layer_file(int i) { return {layers[i] ? layers[i] : base + stage}; }
  uint8_t *vt, *base;
  Rotation emb, head;
  Frame frames[B];
  History hist[48];
  int limit, committed;
  float raw[V], taps[B][4][D];
  int pos, batch, visit;
  bool approximate = true;
  Pool *team;
  Engine(Context *c)
      : f{c->base + (c->bytes - GLOBAL_SIZE)}, vt(c->vtcm), base(c->base),
        emb(f, "embed.Q", "embed.sg", 9, D), head(f, "head.Q", "head.sg", 9, D),
        pos(0), batch(0), visit(0) {
    team = &c->team;
    memcpy(vt, f.find("table.exp"), 262144);
  }
#include "../graph/attention.inc"
  void embedding(int id, float *x) { embedding(id, base + STAGE, x); }
  void embedding(int id, const void *row, float *x) {
    int tier = f.get<uint8_t>("embed.tier_of_tok")[id];
    float tmp[D];
    if (tier == 3)
      memcpy(x, row, 4 * D);
    else {
      if (tier == 2) {
        float scale =
            f.get("embed.tail_al")[f.get<unsigned>("embed.row_of_tok")[id]] /
            32;
        for (int i = 0; i < D; i++)
          tmp[i] = ((const int8_t *)row)[i] * scale;
      } else
        for (int i = 0; i < D; i++)
          tmp[i] = ((const Half *)row)[i];
      emb.apply(tmp, x, true);
    }
    rms(x, D, f.get("side.embed_tokens.embed_norm.weight"));
  }
  void project(Layer &l, bool output, bool shared) {
    const char *keys[] = {"attn.q",  "attn.k",   "attn.v",
                          "attn.og", "attn.rel", "attn.o"};
    int rows[] = {3072, 1024, 1024, 3072, 384, D};
    for (int k = output ? 5 : 0; k < (output ? 6 : 5); k++) {
      const float *x[B];
      float *y[B];
      for (int b = 0; b < batch; b++) {
        auto &a = frames[b];
        x[b] = output ? a.ox : a.z[shared || k > 2 ? 0 : k];
        float *dst[] = {a.q, a.k, a.v, a.og, a.rel, a.y};
        y[b] = dst[k];
      }
      dense(vt, l.m.get<Half>(keys[k]), x, y, rows[k], output ? 3072 : D, batch,
            !output && k && (shared || k == 4));
    }
  }
  int layer_id() const {
    return visit < 6 ? visit : visit < 42 ? 6 + (visit - 6) % 12 : visit - 24;
  }
  struct Attention {
    Engine *model;
    Layer *layer;
    History *history;
  };
  static void parallel_attention(void *arg, int worker) {
    auto &a = *(Attention *)arg;
    auto &m = *a.model;
    for (int b = worker; b < m.batch; b += Pool::N)
      m.attention(*a.layer, m.frames[b], *a.history, m.pos + b);
  }
  void begin_layer(int *ctl) {
    int i = layer_id(), blocks = (i + 5) / 6;
    Layer l(layer_file(i), i);
    bool loop = visit >= 18 && visit < 42;
    auto &h = hist[visit];
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      if (visit == 6)
        copy_n(a.cur, D, a.initial);
      if (loop) {
        if (i == 6) {
          copy_n(a.blocks[2], D, a.bank[0]);
          copy_n(a.cur, D, a.bank[1]);
          copy_n(a.initial, D, a.cur);
        }
        const float *states[] = {a.bank[0], a.bank[1]};
        mix(states, 2, f.get("side.message_input.query") + (i - 6) * 4 * D,
            a.messages[0], 4);
      }
      prepare(l, a, i, blocks, loop);
    }
    project(l, false, !loop && i % 6 != 5);
    for (int b = 0; b < batch; b++)
      keys(l, frames[b], h, pos + b, i % 6 == 5);
    Attention job{this, &l, &h};
    if (batch > 1)
      team->run(parallel_attention, &job);
    else
      attention(l, frames[0], h, pos);
    project(l, true, false);
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      correction(l, true, a.q, a.y);
      conv(h, pos + b, a.y, D, h[pos + b].post,
           l.s("post_attention_convolution.conv1d.weight"));
      route(l, a, i, blocks, loop);
      copy_n(a.ids, 8, ctl + 64 + b * 8);
    }
  }
  struct Task {
    int count, slot[B], tok[B], r, stride;
    const uint8_t *p;
    const float *alpha;
  } tasks[128];
  int task_count, projection;
  static void parallel_experts(void *arg, int worker) {
    auto &m = *(Engine *)arg;
    int c = m.projection, n = c ? 1152 : D;
    auto scratch = m.vt + 544 * 1024 + worker * 32768;
    auto out = (int8_t *)(scratch + 24576);
    for (int task = 0; task < m.task_count; task++) {
      auto &t = m.tasks[task];
      for (int start = worker * 32; start < D; start += 32 * Pool::N) {
        auto src = (const HVX_Vector *)(t.p + start * t.stride);
        for (int i = 0; i < t.stride / 4; i++)
          ((HVX_Vector *)scratch)[i] = src[i];
        // Keep two gathers in flight before consuming their VTCM rows.
        for (int pair = start; pair < start + 32; pair += 2) {
          for (int lane = 0; lane < 2; lane++)
            unpack(scratch + (pair + lane - start) * t.stride, t.r, n, m.vt,
                   out + lane * n);
          for (int row = pair; row < pair + 2; row++) {
            int j = c ? row : row / 2 + 1152 * (row % 2);
            float scale = t.alpha[j] / 32;
            for (int b = 0; b < t.count; b++) {
              int k = t.slot[b];
              auto &a = m.frames[t.tok[b]];
              float v = idot(out + (row - pair) * n, c ? a.qh[k] : a.qin, n) *
                        a.scale[c ? k : 8] * scale;
              (c ? a.down[k] : a.gate[k])[j] = v;
            }
          }
        }
      }
    }
  }
  // Experimental FP16 path. One expert tile is shared by all tokens routed
  // to that expert. Keep the signed byte scales outside the accumulation.
  void matrix_experts() {
    int c = projection, n = c ? 1152 : D;
    auto a = (Half *)(vt + 544 * 1024), y = (Half *)(vt + 1792 * 1024);
    for (int e = 0; e < task_count; e++) {
      auto &t = tasks[e];
      memset(a, 0, n * 64);
      for (int b = 0; b < t.count; b++) {
        auto &f = frames[t.tok[b]];
        auto x = c ? f.hidden[t.slot[b]] : f.in;
        for (int k = 0; k < n; k++)
          a[k / 32 * 1024 + b / 2 * 64 + 2 * (k % 32) + b % 2] = x[k] / 32;
      }
      for (int row = 0; row < D; row += 32) {
        auto src = stage_rows(vt, t.p + row * t.stride, t.stride);
        expert_tile(vt, src, t.r, n);
        for (int b = 0; b < t.count; b++) {
          auto &f = frames[t.tok[b]];
          auto dest = c ? f.down[t.slot[b]] : f.gate[t.slot[b]];
          for (int k = 0; k < 32; k++) {
            int j = c ? row + k : (row + k) / 2 + 1152 * (k % 2);
            dest[j] = y[b / 2 * 64 + 2 * k + b % 2] * t.alpha[j];
          }
        }
      }
    }
  }
  int finish_layer(unsigned bytes) {
    int i = layer_id();
    Layer l(layer_file(i), i);
    auto &h = hist[visit];
    auto ptr = base + EXPERT;
    for (int c = 0; c < 2; c++) {
      auto rates = l.m.get<unsigned>(c ? "dn.rates" : "gu.rates");
      auto alpha = l.s(c ? "dn.alpha" : "gu.alpha");
      int n = c ? 1152 : D;
      task_count = 0;
      projection = c;
      for (int e = 0; e < 128; e++) {
        auto &t = tasks[task_count];
        t.count = 0;
        for (int b = 0; b < batch; b++)
          for (int k = 0; k < 8; k++)
            if (frames[b].ids[k] == e) {
              t.slot[t.count] = k;
              t.tok[t.count++] = b;
            }
        if (!t.count)
          continue;
        t.r = rates[e];
        t.stride = n * t.r / 32;
        if (t.r < 4 || t.r > 8)
          return AEE_EBADPARM;
        t.p = experts[i][c][e];
        if (!t.p) {
          if (unsigned(ptr - (base + EXPERT)) + D * t.stride > bytes)
            return AEE_EBADPARM;
          t.p = ptr;
          ptr += D * t.stride;
        }
        t.alpha = alpha + e * D;
        task_count++;
      }
      if (approximate)
        team->run(parallel_experts, this);
      else
        matrix_experts();
      if (!c)
        for (int b = 0; b < batch; b++)
          for (int k = 0; k < 8; k++) {
            auto &a = frames[b];
            float temp[1152];
            for (int j = 0; j < 1152; j++) {
              float g = a.gate[k][j], u = a.gate[k][j + 1152];
              temp[j] = 100 * tanhf(g / 4) * sig(g) * tanhf(u / 25);
            }
            l.dn.apply(temp, a.hidden[k]);
            if (approximate)
              a.scale[k] = quantize(a.hidden[k], a.qh[k], 1152);
          }
    }
    if (ptr != base + EXPERT + bytes)
      return AEE_EBADPARM;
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
      if (i == 17)
        copy_n(a.cur, D, taps[b][(visit - 17) / 12]);
      if (visit == 47) {
        auto x = taps[b][3];
        residual(a, 4, f.get("side.final_input.query"), x);
        rms(x, D, f.get("side.norm.weight"));
      }
    }
    visit++;
    return 0;
  }
  struct Tail {
    const int8_t *w, *q;
    const float *alpha;
    float scale, *out;
  };
  static void tail_rows(void *ptr, int worker) {
    auto &a = *(Tail *)ptr;
    for (int j = worker * 101696 / Pool::N; j < (worker + 1) * 101696 / Pool::N;
         j++)
      a.out[j] = idot(a.w + j * D, a.q, D) * a.scale * a.alpha[j];
  }
  int logits(int t, float *scores) {
    auto x = taps[t - pos][3];
    alignas(128) float z[D];
    head.apply(x, z);
    const float *in = z;
    float *y = raw;
    dense(vt, f.get<Half>("head.t1"), &in, &y, 32768, D, 1);
    y += 32768;
    dense(vt, f.get<Half>("head.t2"), &in, &y, 65536, D, 1, true);
    alignas(128) int8_t q[D];
    float scale = quantize(z, q, D) / 32;
    auto tail = f.get<int8_t>("head.tail");
    auto alpha = f.get("head.t3_al");
    Tail task{tail, q, alpha, scale, raw + 98304};
    team->run(tail_rows, &task);
    mv(f.get("head.t0_w"), x, raw + 200000, 58, D);
    auto perm = f.get<unsigned>("head.inv_perm");
    for (int j = 0; j < V; j++)
      scores[j] = 30 * tanhf(raw[perm[j]] / 30);
    return max_element(scores, scores + V) - scores;
  }
};
struct Draft {
  Engine &model;
  struct KV {
    float key[1024], value[1024];
  };
  KV *cache[3]{};
  kv::Cache compressed[3];
  KV tmp;
  bool compact = false;
  float margin = 0;
  float feature[D], rec[D];
  int length = 0;
  Draft(Engine &engine) : model(engine) {}
  Tag prefix(int j) {
    return Tag::draft(j == 0 ? "E0." : j == 1 ? "E1." : "E2.");
  }
  Tag tap_key(int j) {
    return Tag::draft(j == 0   ? "tap_norm.0"
                      : j == 1 ? "tap_norm.1"
                      : j == 2 ? "tap_norm.2"
                               : "tap_norm.3");
  }
  const float *param(const char *k) { return param(Tag::draft(k)); }
  const float *param(Tag k) { return model.f.get(k); }
  void mul(Tag k, const float *x, float *y, int rows, int cols = D) {
    dense(model.vt, model.f.get<Half>(k), &x, &y, rows, cols, 1);
  }
  int project_draft(const float *x, const float *z) {
    float scores[32826], *y = scores;
    dense(model.vt, model.f.get<Half>("head.t1"), &z, &y, 32768, D, 1);
    mv(model.f.get("head.t0_w"), x, scores + 32768, 58, D);
    int winner = max_element(scores, scores + 32826) - scores;
    float high = scores[winner];
    scores[winner] = -INFINITY;
    margin = high - *max_element(scores, scores + 32826);
    return model.f.get<int>("draft.vocab_ids")[winner];
  }
#include "../graph/draft.inc"
};
static_assert(sizeof(Engine) + sizeof(Draft) < CACHE - STATE);
static void invalidate(uint8_t *p, unsigned bytes) {
  for (unsigned i = 0; i < bytes; i += 32)
    asm volatile("dcinva(%0)" ::"r"(p + i) : "memory");
}
static int graph(Context *c, unsigned op) {
  if (c->bytes < CACHE + GLOBAL_SIZE)
    return AEE_EBADPARM;
  auto ctl = (int *)c->base;
  auto m = (Engine *)(c->base + STATE);
  auto draft = (Draft *)(m + 1);
  unsigned bytes = ctl[0];
  if (op == 3) {
    int n = ctl[33], kb = ctl[34], vb = ctl[35], use_draft = ctl[36];
    if (n < 1 || n > MAXT || !kv::valid(kb) || !kv::valid(vb) ||
        use_draft < 0 || use_draft > 2)
      return AEE_EBADPARM;
    unsigned draft_bytes = use_draft == 2 ? kv::Cache::size(n, 8, 8)
                                          : use_draft * n * sizeof(Draft::KV);
    unsigned need = kv::Cache::total(n, kb, vb) + 3 * draft_bytes;
    if (need > c->bytes - GLOBAL_SIZE - CACHE)
      return AEE_ENOMEMORY;
    if (bytes < 4096 || bytes > GLOBAL_SIZE)
      return AEE_EBADPARM;
    invalidate(c->base + (c->bytes - GLOBAL_SIZE), bytes);
    if (!c->team.live && !c->team.create())
      return AEE_EFAILED;
    new (m) Engine(c);
    new (draft) Draft(*m);
    m->limit = n;
    m->committed = 0;
    auto cursor = c->base + CACHE;
    for (int j = 0; j < 48; j++)
      cursor += m->hist[j].cache.init(cursor, n, kb, vb, j % 6 == 5);
    if (use_draft == 2) {
      draft->compact = true;
      for (auto &bank : draft->compressed)
        cursor += bank.init(cursor, n, 8, 8, true);
    } else if (use_draft)
      for (auto &bank : draft->cache) {
        bank = (Draft::KV *)cursor;
        cursor += n * sizeof(Draft::KV);
      }
    ctl[37] = need;
    c->ready = true;
    return 0;
  }
  if (!c->ready)
    return AEE_EBADPARM;
  // Bind a dense bank, or a complete packed expert layer in gu/dn order.
  if (op == 17 && !m->batch) {
    unsigned bank = ctl[1], layer = ctl[2], kind = ctl[3];
    if (bank >= c->count || layer >= 24 || kind > 1 || bytes < 4096 ||
        bytes > c->sizes[bank] || (ctl[4] & 127) ||
        unsigned(ctl[4]) > c->sizes[bank] - bytes)
      return AEE_EBADPARM;
    auto p = c->banks[bank] + ctl[4];
    invalidate(p, bytes);
    if (!kind) {
      m->layers[layer] = p;
      return 0;
    }
    if (!m->layers[layer])
      return AEE_EBADPARM;
    auto file = m->layer_file(layer);
    unsigned off = 0;
    for (int j = 0; j < 2; j++) {
      auto rates = file.get<unsigned>(j ? "dn.rates" : "gu.rates");
      for (int e = 0; e < 128; e++) {
        if (rates[e] < 4 || rates[e] > 8)
          return AEE_EBADPARM;
        unsigned len = D * (j ? 1152 : D) * rates[e] / 32;
        if (off + len > bytes)
          return AEE_EBADPARM;
        m->experts[layer][j][e] = p + off;
        off += len;
      }
    }
    return off == bytes ? 0 : AEE_EBADPARM;
  }
  if (op == 4) {
    int pos = ctl[1], n = ctl[2];
    if (pos < 0 || n < 1 || n > B || pos > m->limit - n ||
        (pos && pos != m->committed))
      return AEE_EBADPARM;
    invalidate(c->base + STAGE, n * D * 4);
    m->approximate = ctl[32] == 0;
    if (pos == 0)
      draft->length = 0;
    m->pos = pos;
    m->committed = pos;
    m->batch = n;
    m->visit = 0;
    for (int b = 0; b < n; b++) {
      int id = ctl[4 + b];
      if (id < 0 || id >= V)
        return AEE_EBADPARM;
      m->embedding(id, c->base + STAGE + b * 4 * D, m->frames[b].cur);
    }
    return 0;
  }
  if ((op == 5 || op == 6 || op == 18) && m->visit < 48 && m->batch) {
    auto start = HAP_perf_get_time_us();
    if (op != 5) {
      if (bytes >= STATE - EXPERT)
        return AEE_EBADPARM;
      invalidate(c->base + EXPERT, bytes);
      auto compute = HAP_perf_get_time_us();
      ctl[40] = compute - start;
      int rc = m->finish_layer(bytes);
      if (rc)
        return rc;
      start = HAP_perf_get_time_us();
      ctl[41] = start - compute;
      if (m->visit == 48)
        m->committed = m->pos + m->batch;
      if (op == 6 || m->visit == 48)
        return 0;
    }
    if (!m->layers[m->layer_id()]) {
      if (op != 5 || bytes < 4096 || bytes >= EXPERT - STAGE)
        return AEE_EBADPARM;
      m->stage = ctl[44] == 1 ? 257 * MB : STAGE;
      invalidate(c->base + m->stage, bytes);
    }
    auto compute = HAP_perf_get_time_us();
    ctl[42] = compute - start;
    m->begin_layer(ctl);
    ctl[43] = HAP_perf_get_time_us() - compute;
    return 0;
  }
  // Restore a prefix of only the last batch. The local rings reserve 16
  // rejected positions beyond their receptive field, so no copy is needed.
  if (op == 13 && m->visit == 48) {
    int keep = ctl[1];
    if (keep <= m->pos || keep > m->committed)
      return AEE_EBADPARM;
    m->committed = keep;
    draft->length = min(draft->length, keep);
    return 0;
  }
  if (op == 9 && (draft->cache[0] || draft->compact) && m->visit == 48 &&
      m->f.find("draft.fuse_ch_weight")) {
    int start = ctl[1], end = ctl[2];
    if (start < m->pos || start > draft->length || end <= start ||
        end > m->committed)
      return AEE_EBADPARM;
    for (int j = start; j < end; j++)
      draft->append(m->taps[j - m->pos][0], j);
    return 0;
  }
  if (op == 10 && m->visit == 48 && draft->length > 0) {
    int id = ctl[1], depth = ctl[2];
    if (id < 0 || id >= V || depth < 0 || depth >= 16 ||
        depth + draft->length >= m->limit)
      return AEE_EBADPARM;
    invalidate(c->base + STAGE, 4 * D);
    ctl[3] = draft->step(id, depth);
    memcpy(ctl + 45, &draft->margin, 4);
    return 0;
  }

  if (op == 7 && m->visit == 48 && ctl[1] >= m->pos && ctl[1] < m->committed) {
    ctl[3] = m->logits(ctl[1], (float *)(c->base + 4096));
    return 0;
  }
  return AEE_EBADPARM;
}
