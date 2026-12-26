#pragma once
#include "hmx.hpp"
#include "kv.hpp"
#include "transfer.hpp"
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
                  int rows, int n, int batch, bool reuse = false,
                  bool dma = false) {
  // A 32-row FP16 tile occupies 64*n bytes. The two banks end at
  // the output tile. Larger matrices use the whole 640 KiB scratch area.
  dma = dma && n <= 5120;
  Transfer transfer;
  if (dma)
    transfer.start(vt + 1152 * 1024, w, n * 64);
  auto a = (Half *)(vt + 544 * 1024);
  auto y = (Half *)(vt + 1792 * 1024);
  if (!reuse) {
    memset(a, 0, n * 64);
    for (int b = 0; b < batch; b++)
      for (int k = 0; k < n; k++)
        a[k / 32 * 1024 + b / 2 * 64 + 2 * (k % 32) + b % 2] = in[b][k];
  }
  for (int j = 0; j < rows; j += 32) {
    int bank = dma ? (j / 32) % 2 : 0;
    if (dma) {
      transfer.wait();
      if (j + 32 < rows)
        transfer.start(vt + (1152 + 320 * (1 - bank)) * 1024, w + (j + 32) * n,
                       n * 64);
    } else {
      auto dest = (HVX_Vector *)(vt + 1152 * 1024);
      auto src = (const HVX_Vector *)(w + j * n);
      for (int v = 0; v < n / 2; v += 4) {
        dest[v] = src[v];
        dest[v + 1] = src[v + 1];
        dest[v + 2] = src[v + 2];
        dest[v + 3] = src[v + 3];
      }
    }
    hmx_multiply(vt, n, bank);
    for (int b = 0; b < batch; b++)
      for (int k = 0; k < 32; k++)
        out[b][j + k] = y[b / 2 * 64 + 2 * k + b % 2];
  }
}
#ifdef GHOST_LAB
#include "precision.hpp"
#include "int8_matrix.hpp"
#endif
struct Engine {
  File f;
  uint8_t *layers[24]{}, *experts[24][2][128]{};
  bool expanded[24][128]{};
  unsigned stage = STAGE;
  File layer_file(int i) { return {layers[i] ? layers[i] : base + stage}; }
  uint8_t *vt, *base;
  Rotation emb, head;
  Frame frames[B];
  History hist[48];
  kv::Page pages[8][kv::MaxPages - 1];
  int limit, committed, maximum;
  unsigned next_bank = 0;
  int saved_prefix = 0;
  float raw[V], taps[B][4][D];
  int pos, batch, visit;
  bool approximate = true, dma = false;
  unsigned tuning = 0;
#ifdef GHOST_LAB
  unsigned trial = 0;
  static constexpr unsigned Slot = D * (D + 1152) / 4;
  static constexpr unsigned Local = (STATE-EXPERT)/Slot;
  unsigned slots = 0;
  uint8_t *external = nullptr;
  ResidualInput residual_input[B];
  const uint8_t *int8_data[25]{};
#endif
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
#ifdef GHOST_LAB
      if (trial & 8) {
        auto ptr = int8_data[layer_id()];
        for (int j=0; j<k; ++j) ptr += matrix8::bytes(rows[j],D);
        matrix8::project(vt, ptr, x, y, rows[k], output ? 3072 : D, batch);
        continue;
      }
      if (trial & 1) {
        WideProjection job{l.m.get<Half>(keys[k]), x, y, rows[k],
                           output ? 3072 : D, batch};
        team->run(WideProjection::apply, &job);
        continue;
      }
#endif
      dense(vt, l.m.get<Half>(keys[k]), x, y, rows[k], output ? 3072 : D, batch,
            !output && k && (shared || k == 4), dma);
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
    if ((m.tuning & 1) && m.batch < Pool::N) {
      static_assert(24 % Pool::N == 0);
      constexpr int span = 24 / Pool::N;
      for (int b = 0; b < m.batch; ++b)
        m.attention(*a.layer, m.frames[b], *a.history, m.pos + b, false,
                    worker * span, (worker + 1) * span);
      return;
    }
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
    if ((tuning & 1) && batch < Pool::N) {
      team->run(parallel_attention, &job);
      for (int b = 0; b < batch; b++) finish_attention(l, frames[b]);
    } else if (batch > 1)
      team->run(parallel_attention, &job);
    else
      attention(l, frames[0], h, pos);
    project(l, true, false);
    for (int b = 0; b < batch; b++) {
      auto &a = frames[b];
      correction(l, true, a.ox, a.y);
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
  // A 9728-byte DMA bank fits sixteen packed rows plus 512 bytes of slack.
  // Three banks and eight decoded rows fit in the 48 KiB worker slice.
  template <int Rows, int R>
  void grouped_rows(Task &t, int c, int n, int start, int rows, uint8_t *packed,
                    int8_t *out) {
    for (int base = start; base < start + rows; base += Rows) {
      for (int lane = 0; lane < Rows; ++lane)
        unpack_kernel<R>(packed + (base + lane - start) * t.stride, t.r, n, vt,
                         out + lane * n);
      for (int b = 0; b < t.count; ++b) {
        int k = t.slot[b], sums[Rows];
        auto &a = frames[t.tok[b]];
        dot_rows<Rows>(out, c ? a.qh[k] : a.qin, n, sums);
        for (int lane = 0; lane < Rows; ++lane) {
          int row = base + lane;
          int j = c ? row : row / 2 + 1152 * (row % 2);
          (c ? a.down[k] : a.gate[k])[j] =
              sums[lane] * a.scale[c ? k : 8] * (t.alpha[j] / 32);
        }
      }
    }
  }
  template <int R>
  void compute_rows(Task &t, int c, int n, int start, int rows, uint8_t *packed,
                    int8_t *out) {
    if ((tuning >> 1) == 3)
      return grouped_rows<8, R>(t, c, n, start, rows, packed, out);
    if ((tuning >> 1) == 2)
      return grouped_rows<4, R>(t, c, n, start, rows, packed, out);
    for (int pair = start; pair < start + rows; pair += 2) {
      for (int lane = 0; lane < 2; lane++)
        unpack_kernel<R>(packed + (pair + lane - start) * t.stride, t.r, n, vt,
                         out + lane * n);
      if (tuning & 2) {
        for (int b = 0; b < t.count; b++) {
          int k = t.slot[b], sums[2];
          auto &a = frames[t.tok[b]];
          dot_pair(out, c ? a.qh[k] : a.qin, n, sums);
          for (int lane = 0; lane < 2; lane++) {
            int j = c ? pair + lane : pair / 2 + 1152 * lane;
            (c ? a.down[k] : a.gate[k])[j] =
                sums[lane] * a.scale[c ? k : 8] * (t.alpha[j] / 32);
          }
        }
        continue;
      }
      for (int row = pair; row < pair + 2; row++) {
        int j = c ? row : row / 2 + 1152 * (row % 2);
        float scale = t.alpha[j] / 32;
        for (int b = 0; b < t.count; b++) {
          int k = t.slot[b];
          auto &a = frames[t.tok[b]];
          float v = idot(out + (row - pair) * n, c ? a.qh[k] : a.qin, n) *
                    a.scale[c ? k : 8] * scale;
#ifdef GHOST_LAB
          if (trial & 2) {
            auto &res = residual_input[t.tok[b]];
            v += idot(out + (row - pair) * n, c ? res.dn[k] : res.gu, n) *
                 res.scale[c ? k : 8] * scale;
          }
#endif
          (c ? a.down[k] : a.gate[k])[j] = v;
        }
      }
    }
  }
  template <int R>
  void dma_rows(Task &t, int worker, int c, int n, uint8_t *scratch,
                int8_t *out) {
    Transfer transfer;
    int bank = 0;
    int banks=2;
#ifdef GHOST_LAB
    if (trial & 32) banks=3;
#endif
    constexpr int stride = 16 * Pool::N;
    transfer.start(scratch, t.p + worker * 16 * t.stride, 16 * t.stride);
    for (int row = worker * 16; row < D; row += stride) {
      transfer.wait();
      int next=(bank+1)%banks;
      if (row + stride < D)
        transfer.start(scratch + next * 9728,
                       t.p + (row + stride) * t.stride, 16 * t.stride);
      compute_rows<R>(t, c, n, row, 16, scratch + bank * 9728, out);
      bank = next;
    }
  }
  static void parallel_experts(void *arg, int worker) {
    auto &m = *(Engine *)arg;
    int c = m.projection, n = c ? 1152 : D;
    auto scratch = m.vt + 544 * 1024 + worker * 49152;
    auto out = (int8_t *)(scratch + 24576);
#ifdef GHOST_LAB
    if (m.trial & 32) out=(int8_t *)(scratch+3*9728);
#endif
    for (int task = 0; task < m.task_count; task++) {
      auto &t = m.tasks[task];
      if (t.stride == n) {
        // A pinned expanded row is already in signed codebook order.
        for (int row = worker; row < D; row += Pool::N) {
          int j = c ? row : row / 2 + 1152 * (row % 2);
          float scale = t.alpha[j] / 32;
          for (int b = 0; b < t.count; b++) {
            int k = t.slot[b];
            auto &a = m.frames[t.tok[b]];
            float value =
                idot((const int8_t *)(t.p + row * n), c ? a.qh[k] : a.qin, n) *
                a.scale[c ? k : 8] * scale;
            (c ? a.down[k] : a.gate[k])[j] = value;
          }
        }
        continue;
      }
      if (m.dma) {
        switch (t.r) {
        case 4:
          m.dma_rows<4>(t, worker, c, n, scratch, out);
          break;
        case 5:
          m.dma_rows<5>(t, worker, c, n, scratch, out);
          break;
        case 6:
          m.dma_rows<6>(t, worker, c, n, scratch, out);
          break;
        case 7:
          m.dma_rows<7>(t, worker, c, n, scratch, out);
          break;
        case 8:
          m.dma_rows<8>(t, worker, c, n, scratch, out);
          break;
        }
        continue;
      }
      for (int start = worker * 32; start < D; start += 32 * Pool::N) {
        auto src = (const HVX_Vector *)(t.p + start * t.stride);
        for (int i = 0; i < t.stride / 4; i++)
          ((HVX_Vector *)scratch)[i] = src[i];
        m.compute_rows<0>(t, c, n, start, 32, scratch, out);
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
#ifdef GHOST_LAB
#include "int8_experts.inc"
#endif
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
        if (expanded[i][e] && !approximate)
          return AEE_EBADPARM;
        t.stride = expanded[i][e] ? n : n * t.r / 32;
        if (t.r < 4 || t.r > 8)
          return AEE_EBADPARM;
        t.p = experts[i][c][e];
#ifdef GHOST_LAB
        if (slots) {
          unsigned code = ((unsigned *)base)[200+e], index = code & 65535;
          if (index >= slots || code >> 17) return AEE_EBADPARM;
          auto addr = index < Local ? base + EXPERT + index*Slot :
                                      external + (index-Local)*Slot;
          auto gu = l.m.get<unsigned>("gu.rates")[e];
          if (gu<4 || gu>8) return AEE_EBADPARM;
          t.p = addr + (c ? D*D*gu/32 : 0);
          if (code & 65536)
            for (int j=0; j<D*t.stride; j+=32)
              asm volatile("dcinva(%0)" ::"r"(t.p+j) : "memory");
        }
#endif
        if (!t.p) {
          if (unsigned(ptr - (base + EXPERT)) + D * t.stride > bytes)
            return AEE_EBADPARM;
          t.p = ptr;
          ptr += D * t.stride;
        }
        t.alpha = alpha + e * D;
        task_count++;
      }
#ifdef GHOST_LAB
      if (trial & 4) signed_experts();
      else {
      if (trial & 2)
        for (int b = 0; b < batch; ++b)
          residual_input[b].encode(frames[b], c);
#endif
      if (approximate)
        team->run(parallel_experts, this);
      else
        matrix_experts();
#ifdef GHOST_LAB
      }
#endif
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
#ifdef GHOST_LAB
    if (trial & 16) {
      matrix8::project(vt,int8_data[24],&in,&y,98304,D,1);
    } else {
#endif
    dense(vt, f.get<Half>("head.t1"), &in, &y, 32768, D, 1, false, dma);
    y += 32768;
    dense(vt, f.get<Half>("head.t2"), &in, &y, 65536, D, 1, true, dma);
#ifdef GHOST_LAB
    }
#endif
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
  int second = 0;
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
  void mul(Tag k, const float *x, float *y, int rows, int cols = D,
           bool reuse = false) {
    dense(model.vt, model.f.get<Half>(k), &x, &y, rows, cols, 1, reuse,
          model.dma);
  }
  int project_draft(const float *x, const float *z) {
    float scores[32826], *y = scores;
    dense(model.vt, model.f.get<Half>("head.t1"), &z, &y, 32768, D, 1, false,
          model.dma);
    mv(model.f.get("head.t0_w"), x, scores + 32768, 58, D);
    int winner = max_element(scores, scores + 32826) - scores;
    float high = scores[winner];
    scores[winner] = -INFINITY;
    auto runner_up = max_element(scores, scores + 32826);
    margin = high - *runner_up;
    second = model.f.get<int>("draft.vocab_ids")[runner_up - scores];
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
    int maximum = ctl[46], gk = ctl[47], gv = ctl[48];
    if (!kv::valid(gk) || !kv::valid(gv) || maximum < n ||
        maximum > kv::MaxPages * kv::PageSize ||
        (maximum != n &&
         (n != kv::PageSize || use_draft || maximum % kv::PageSize)))
      return AEE_EBADPARM;
    int recent = ctl[50];
    if (recent < 0 || recent > 256 || recent > n)
      return AEE_EBADPARM;
    unsigned ring = recent ? kv::Cache::size(recent + kv::Extra, 16, 16) : 0;
    unsigned need =
        48 * ring + 8 * kv::Cache::size(n, gk, gv) +
        40 * kv::Cache::size(min(n, kv::Window + kv::Extra), kb, vb) +
        3 * draft_bytes;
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
    m->maximum = maximum;
    m->committed = 0;
    auto cursor = c->base + CACHE;
    for (int j = 0; j < 48; j++)
      cursor += m->hist[j].cache.init(cursor, n, j % 6 == 5 ? gk : kb,
                                      j % 6 == 5 ? gv : vb, j % 6 == 5);
    if (recent)
      for (auto &history : m->hist) {
        history.cache.preserve(cursor, recent);
        cursor += ring;
      }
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
  // Optional synchronous trace after an unchained visit. The next layer
  // has not been staged yet, so its upload area is available here.
  if (op == 29 && m->batch > 0 && m->batch <= B && m->visit >= 1 &&
      m->visit <= 48 && ctl[1] == m->visit - 1) {
    static_assert(B * TraceWidth * sizeof(float) < EXPERT - STAGE);
    auto out = (float *)(c->base + STAGE);
    int v = m->visit - 1;
    for (int b = 0; b < m->batch; ++b)
      snapshot_visit(out + b * TraceWidth, m->frames[b], m->hist[v][m->pos + b], v);
    unsigned len = m->batch * TraceWidth * sizeof(float);
    for (unsigned j = 0; j < len; j += 32)
      asm volatile("dccleana(%0)" ::"r"(c->base + STAGE + j) : "memory");
    ctl[52] = len;
    return 0;
  }
#ifdef GHOST_LAB
  if (op == 33 && !m->batch && !m->slots && m->maximum==m->limit) {
    unsigned bank=ctl[1], extra=ctl[2];
    if (extra && (bank>=c->count || extra>c->sizes[bank]/Engine::Slot))
      return AEE_EBADPARM;
    for(int i=0;i<24;i++)
      if (!m->layers[i]) return AEE_EBADPARM;
    if (extra) m->external=c->banks[bank];
    m->slots=Engine::Local+extra;
    return 0;
  }
  if (op == 32 && !m->batch) {
    unsigned bank=ctl[1], i=ctl[2];
    if (bank>=c->count || i>24 || bytes>c->sizes[bank] ||
        bytes!=(i==24 ? matrix8::head_size : matrix8::layer_size))
      return AEE_EBADPARM;
    invalidate(c->banks[bank],bytes);
    m->int8_data[i]=c->banks[bank];
    return 0;
  }
  if (op == 31 && !m->batch) {
    unsigned flags=ctl[1];
    if (flags>63 || ((flags & 32) && !m->dma) || m->tuning || ctl[32] || (flags&6)==6 || (flags&9)==9)
      return AEE_EBADPARM;
    for(int i=0;i<25;i++)
      if ((flags & (i==24 ? 16 : 8)) && !m->int8_data[i])
        return AEE_EBADPARM;
    m->trial = ctl[1];
    return 0;
  }
#endif
  if (op == 28 && (!m->batch || m->visit == 48)) {
#ifdef GHOST_LAB
    if (m->trial) return AEE_EBADPARM;
#endif
    if (unsigned(ctl[1]) > 7) return AEE_EBADPARM;
    m->tuning = ctl[1];
    return 0;
  }
#ifdef GHOST_LAB
  if (op == 25 && m->trial) return AEE_EBADPARM;
#endif
  if (op == 25 && m->maximum == m->limit && (!m->batch || m->visit == 48)) {
    unsigned bank = ctl[1], count = ctl[2];
    constexpr unsigned gu = D * D, dn = D * 1152;
    if (bank >= c->count || !count || count > 16 ||
        bytes != count * (gu + dn) || bytes > c->sizes[bank])
      return AEE_EBADPARM;
    auto ptr = c->banks[bank];
    invalidate(ptr, bytes);
    for (unsigned j = 0; j < count; j++) {
      unsigned key = ctl[64 + j], i = key / 128, e = key % 128;
      if (i >= 24 || m->experts[i][0][e])
        return AEE_EBADPARM;
      m->experts[i][0][e] = ptr;
      m->experts[i][1][e] = ptr + gu;
      m->expanded[i][e] = true;
      ptr += gu + dn;
    }
    return 0;
  }
  if (op == 24 && !m->batch) {
    // Check both buffers against a real HMX matrix before enabling overlap.
    auto source = (const uint8_t *)m->f.find("head.t1");
    Transfer transfer;
    for (int i = 0; i < 2; i++) {
      auto dest = m->vt + (1152 + i * 320) * 1024;
      transfer.start(dest, source, 192 * 1024);
      transfer.wait();
      if (memcmp(dest, source, 192 * 1024))
        return AEE_EFAILED;
      source += 192 * 1024;
    }
    m->dma = true;
    return 0;
  }
  if (op == 20) {
    unsigned bank = ctl[1];
    if (bank >= c->count || bank != m->next_bank || m->limit >= m->maximum ||
        m->limit % kv::PageSize)
      return AEE_EBADPARM;
    auto &first = m->hist[5].cache;
    unsigned stride = kv::Cache::size(kv::PageSize, first.k.bits, first.v.bits);
    if (c->sizes[bank] != stride * 8)
      return AEE_EBADPARM;
    for (int i = 0; i < 8; i++)
      m->hist[6 * i + 5].cache.extend(m->pages[i], c->banks[bank] + i * stride);
    m->limit += kv::PageSize;
    m->next_bank++;
    ctl[49] = m->limit;
    return 0;
  }
  // Bind a dense bank, or a complete packed expert layer in gu/dn order.
  if (op == 17 && !m->batch) {
    unsigned bank = ctl[1], layer = ctl[2], kind = ctl[3];
    if (bank >= c->count || layer >= 24 || kind > 1 || bytes < 4096 ||
        bytes > c->sizes[bank] || (ctl[4] & 127) ||
        unsigned(ctl[4]) > c->sizes[bank] - bytes)
      return AEE_EBADPARM;
    if (m->maximum != m->limit)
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
  // A saved prefix is usable while every local key and value is still
  // resident. Transfer only the three convolution lags through staging.
  if ((op == 21 || op == 22) && m->visit == 48) {
    int keep = ctl[1];
    if (keep <= 0 || keep > m->committed || keep > kv::Window ||
        m->hist[0].cache.keep)
      return AEE_EBADPARM;
    unsigned n = min(3, keep) * 48 * sizeof(State);
    static_assert(3 * 48 * sizeof(State) < 4 * MB);
    auto ptr = c->base + STAGE;
    if (op == 22) {
      if (keep != m->saved_prefix || bytes != n)
        return AEE_EBADPARM;
      invalidate(ptr, n);
    } else if (keep != m->committed)
      return AEE_EBADPARM;
    for (auto &h : m->hist)
      for (int j = 1; j <= min(3, keep); j++) {
        if (op == 21)
          memcpy(ptr, &h[keep - j], sizeof(State));
        else
          memcpy(&h[keep - j], ptr, sizeof(State));
        ptr += sizeof(State);
      }
    if (op == 21) {
      for (unsigned i = 0; i < n; i += 32)
        asm volatile("dccleana(%0)" ::"r"(c->base + STAGE + i) : "memory");
      m->saved_prefix = keep;
      ctl[52] = n;
    } else {
      m->committed = keep;
      draft->length = min(draft->length, keep);
    }
    return 0;
  }
  // Resolve the second child before appending the draft context. Move the
  // exact compressed bytes, every convolution field and all four taps.
  if (op == 23 && m->visit == 48 && m->batch == 3 &&
      m->committed == m->pos + 3 && m->hist[0].sibling == m->pos + 2) {
    int t = m->pos + 2;
    for (auto &h : m->hist) {
      h[t - 1] = h[t];
      h.cache.promote(t);
      h.sibling = -1;
    }
    memcpy(m->taps[1], m->taps[2], sizeof(m->taps[1]));
    m->committed = t;
    return 0;
  }
#ifdef GHOST_LAB
  if (op == 36 && m->layers[0]) {
    int rc=graph(c,4);
    if (rc) return rc;
    return graph(c,5);
  }
  if (op == 35 && m->visit == 48 && draft->length == m->pos) {
    int rc=graph(c,13);
    if (rc) return rc;
    ctl[2]=m->committed;
    ctl[1]=m->pos;
    return graph(c,9);
  }
#endif
  if (op == 4) {
    int pos = ctl[1], n = ctl[2];
    if (pos < 0 || n < 1 || n > B || pos > m->limit - n ||
        (pos && pos != m->committed))
      return AEE_EBADPARM;
    invalidate(c->base + STAGE, n * D * 4);
    if (ctl[54] && (n != 3 || m->hist[5].cache.extra))
      return AEE_EBADPARM;
    for (auto &history : m->hist)
      history.sibling = ctl[54] ? pos + 2 : -1;
    m->approximate = ctl[32] == 0;
    if (pos == 0 || pos + n > kv::Window + kv::Extra)
      m->saved_prefix = 0;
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
    auto cycles = HAP_perf_get_pcycles();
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
      ctl[56] = HAP_perf_get_pcycles() - cycles;
      cycles = HAP_perf_get_pcycles();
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
    ctl[57] = HAP_perf_get_pcycles() - cycles;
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
    ctl[53] = draft->second;
    return 0;
  }

  if (op == 7 && m->visit == 48 && ctl[1] >= m->pos && ctl[1] < m->committed) {
    ctl[3] = m->logits(ctl[1], (float *)(c->base + 4096));
    return 0;
  }
  return AEE_EBADPARM;
}
