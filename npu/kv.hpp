#pragma once
#include <algorithm>
#include <math.h>
// Ghostdrake KV. One symmetric FP32 scale per head of 128 elements.
// The signed INT4 halves share bytes. FP16 pairs interleave 32-lane vectors.
namespace kv {
using Vec = HVX_Vector;
static inline Vec scalar(float f) {
  int bits;
  memcpy(&bits, &f, 4);
  return Q6_V_vsplat_R(bits);
}
static inline Vec add(Vec a, Vec b) { return Q6_Vsf_vadd_VsfVsf(a, b); }
static inline Vec mul(Vec a, Vec b) { return Q6_Vsf_vmpy_VsfVsf(a, b); }
struct Head {
  Vec x[4];
  void load(const float *p) {
    for (int i = 0; i < 4; i++)
      x[i] = *(const HVX_UVector *)(p + i * 32);
  }
  void store(float *p) const {
    for (int i = 0; i < 4; i++)
      *(HVX_UVector *)(p + i * 32) = x[i];
  }
  void encode(uint8_t *p, int bits, float *scale) const {
    if (bits == 32) {
      store((float *)p);
      return;
    }
    if (bits == 16) {
      for (int i = 0; i < 2; i++)
        ((Vec *)p)[i] = Q6_Vhf_vcvt_VsfVsf(x[i * 2], x[i * 2 + 1]);
      return;
    }
    auto peak = Q6_V_vzero();
    for (auto v : x)
      peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_Vsf_vabs_Vsf(v));
    for (int j = 64; j >= 4; j /= 2)
      peak = Q6_Vsf_vmax_VsfVsf(peak, Q6_V_vror_VR(peak, j));
    float mx;
    memcpy(&mx, &peak, 4);
    *scale = mx > 1e-25f ? mx / (bits == 8 ? 127.f : 7.f) : 1.f;
    auto inv = scalar(1.f / *scale);
    // Add 1.5 * 2^23 to round small signed floats to nearest integers.
    auto bias = scalar(12582912.f);
    Vec q[4];
    for (int i = 0; i < 4; i++)
      q[i] = Q6_Vw_vsub_VwVw(add(mul(x[i], inv), bias), bias);
    auto packed = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q[3], q[2]),
                                       Q6_Vh_vpack_VwVw_sat(q[1], q[0]));
    if (bits == 8) {
      *(Vec *)p = packed;
      return;
    }
    auto low = Q6_V_vand_VV(packed, Q6_V_vsplat_R(0x0f0f0f0f));
    auto pair = Q6_V_vor_VV(low, Q6_Vw_vasl_VwR(Q6_V_vror_VR(low, 64), 4));
    memcpy(p, &pair, 64);
  }
  void decode(const uint8_t *p, int bits, const float *scale) {
    if (bits == 32) {
      load((const float *)p);
      return;
    }
    if (bits == 16) {
      for (int i = 0; i < 2; i++) {
        auto v = Q6_Wsf_vcvt_Vhf(((const Vec *)p)[i]);
        x[2 * i] = Q6_V_lo_W(v);
        x[2 * i + 1] = Q6_V_hi_W(v);
      }
      return;
    }
    Vec v;
    if (bits == 8)
      v = *(const Vec *)p;
    else {
      Vec pair = Q6_V_vzero();
      memcpy(&pair, p, 64);
      auto lo = Q6_V_vand_VV(pair, Q6_V_vsplat_R(0x0f0f0f0f));
      auto hi = Q6_V_vror_VR(Q6_Vub_vlsr_VubR(pair, 4), 64);
      auto sign = Q6_V_vsplat_R(0x08080808);
      v = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(Q6_V_vor_VV(lo, hi), sign), sign);
    }
    auto h = Q6_Wh_vunpack_Vb(v);
    auto factor = scalar(*scale);
    // Exact conversion of signed bytes using the same FP32 bias.
    auto bias = scalar(12582912.f);
    for (int j = 0; j < 2; j++) {
      auto w = Q6_Ww_vunpack_Vh(j ? Q6_V_hi_W(h) : Q6_V_lo_W(h));
      for (int i = 0; i < 2; i++)
        x[2 * j + i] = mul(
            factor,
            Q6_Vsf_vsub_VsfVsf(
                Q6_Vw_vadd_VwVw(i ? Q6_V_hi_W(w) : Q6_V_lo_W(w), bias), bias));
    }
  }
  float product(const Head &q) const {
    Vec sum = Q6_V_vzero();
    for (int i = 0; i < 4; i++)
      sum = add(sum, mul(x[i], q.x[i]));
    for (int j = 64; j >= 4; j /= 2)
      sum = add(sum, Q6_V_vror_VR(sum, j));
    float v;
    memcpy(&v, &sum, 4);
    return v;
  }
};
constexpr int Window = 1024, Extra = 16, History = 4 + Extra;
inline bool valid(int b) { return b == 4 || b == 8 || b == 16 || b == 32; }
inline int align128(int n) { return (n + 127) & ~127; }
struct Plane {
  uint8_t *data;
  float *scales;
  int bits;
  static int size(int capacity, int bits) {
    return capacity * 128 * bits + (bits < 16 ? align128(capacity * 32) : 0);
  }
  void init(uint8_t *p, int n, int b) {
    bits = b;
    data = p;
    scales = (float *)(p + n * 128 * b);
  }
  void put(int slot, int head, const float *x) const {
    int i = 8 * slot + head;
    Head a;
    a.load(x);
    a.encode(data + i * 16 * bits, bits, bits < 16 ? scales + i : nullptr);
  }
  void move_slot(int dst, int src) const {
    int stride = 128 * bits;
    memcpy(data + dst * stride, data + src * stride, stride);
    if (bits < 16)
      memcpy(scales + dst * 8, scales + src * 8, 8 * sizeof(float));
  }
  void get(int slot, int head, Head &a) const {
    int i = 8 * slot + head;
    a.decode(data + i * 16 * bits, bits, bits < 16 ? scales + i : nullptr);
  }
};
constexpr int PageSize = 4096, MaxPages = 32;
struct Page {
  Plane k, v;
  void bind(uint8_t *p, int slots, int kb, int vb) {
    k.init(p, slots, kb);
    v.init(p + Plane::size(slots, kb), slots, vb);
  }
};
struct Cache : Page {
  Page *extra;
  Page recent;
  int keep;
  int slots;
  bool full;
  static int size(int n, int kb, int vb) {
    return Plane::size(n, kb) + Plane::size(n, vb);
  }
  static int total(int n, int kb, int vb) {
    return 8 * size(n, kb, vb) + 40 * size(std::min(n, Window + Extra), kb, vb);
  }
  int init(uint8_t *p, int n, int kb, int vb, bool global) {
    full = global;
    slots = full ? n : std::min(n, Window + Extra);
    extra = nullptr;
    keep = 0;
    bind(p, slots, kb, vb);
    return size(slots, kb, vb);
  }
  // Only full histories can grow. Existing offsets never change.
  void extend(Page *directory, uint8_t *p) {
    extra = directory;
    extra[slots / PageSize - 1].bind(p, PageSize, k.bits, v.bits);
    slots += PageSize;
  }
  const Page &page(int &slot) const {
    if (extra && slot >= PageSize) {
      int i = slot / PageSize - 1;
      slot %= PageSize;
      return extra[i];
    }
    return *this;
  }
  // A second ring preserves the latest vectors before integer rounding.
  // Extra positions protect earlier queries in a speculative batch.
  void preserve(uint8_t *p, int n) {
    keep = n;
    recent.bind(p, n + Extra, 16, 16);
  }
  const Page &read(int pos, int lag, int &slot) const {
    if (lag < keep) {
      slot = (pos - lag) % (keep + Extra);
      return recent;
    }
    slot = (pos - lag) % slots;
    return page(slot);
  }
  void write(int pos, const float *keys, const float *values) {
    int slot = pos % slots;
    auto &target = page(slot);
    for (int j = 0; j < 8; j++) {
      target.k.put(slot, j, keys + j * 128);
      target.v.put(slot, j, values + j * 128);
      if (keep) {
        int t = pos % (keep + Extra);
        recent.k.put(t, j, keys + j * 128);
        recent.v.put(t, j, values + j * 128);
      }
    }
  }
  // A width-two verification batch uses contiguous non-paged storage.
  void promote(int t) {
    k.move_slot((t - 1) % slots, t % slots);
    v.move_slot((t - 1) % slots, t % slots);
    if (keep) {
      int n = keep + Extra;
      recent.k.move_slot((t - 1) % n, t % n);
      recent.v.move_slot((t - 1) % n, t % n);
    }
  }
  // Blockwise online softmax. Include the learned sink once with zero value.
  // No sequence-sized score vector or expanded KV matrix is allocated.
  void attend(int pos, int head, float *query, const float *rel,
              const float *bias, float sink, bool sibling = false) const {
    int logical = pos - int(sibling);
    int length = full ? logical + 1 : std::min(Window, logical + 1);
    float tau = rel && full && logical >= 8192
                    ? 1.f + 0.1f * logf((logical + 1) / 8192.f)
                    : 1.f;
    Head q, sum;
    q.load(query);
    for (auto &x : sum.x)
      x = Q6_V_vzero();
    float maxscore = sink, z = 1.f;
    for (int start = 0; start < length; start += 32) {
      int end = std::min(start + 32, length);
      float logits[32], peak = maxscore;
      for (int l = start; l < end; l++) {
        Head key;
        int slot;
        auto &src = read(l ? logical : pos, l, slot);
        src.k.get(slot, head, key);
        float s = key.product(q) / sqrtf(128.f);
        if (rel && l < Window)
          for (int i = 0; i < 16; i++)
            s += rel[i] * bias[i * Window + l];
        s *= tau;
        logits[l - start] = s;
        peak = std::max(peak, s);
      }
      float old = expf(maxscore - peak);
      z *= old;
      for (auto &x : sum.x)
        x = mul(x, scalar(old));
      for (int l = start; l < end; l++) {
        float p = expf(logits[l - start] - peak);
        z += p;
        Head value;
        int slot;
        auto &src = read(l ? logical : pos, l, slot);
        src.v.get(slot, head, value);
        for (int j = 0; j < 4; j++)
          sum.x[j] = add(sum.x[j], mul(value.x[j], scalar(p)));
      }
      maxscore = peak;
    }
    for (auto &x : sum.x)
      x = mul(x, scalar(1.f / z));
    sum.store(query);
  }
};
} // namespace kv
