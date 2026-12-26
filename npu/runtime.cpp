// Native host for the persistent FastRPC session. The caller owns all views,
// tokenization and the thermal/stream callback for the duration of generate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <vector>
extern "C" int run_htp(uint32_t, uint32_t, uint32_t *);
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
constexpr unsigned M = 1 << 20, V = 200058;
struct Slice {
  const uint8_t *data;
  uint64_t bytes;
};
struct Host {
  uint8_t *base;
  int *ctl;
  const Slice *table;
  const uint8_t *tiers;
  const uint32_t *rows;
  int (*event)(int);
  int limit;
  bool draft;
  std::vector<int> history;
  std::vector<uint8_t> checkpoint;
  int saved = 0;
  int pos = 0, draft_pos = 0;
  bool reusable = false;
  int next = -1;
  uint64_t bytes = 0, calls = 0, dsp = 0;
  void call(int op, int n = 0) {
    ctl[0] = n;
    uint32_t us = 0;
    if (run_htp(op, 4096, &us))
      throw op;
    calls++;
    bytes += n;
    dsp += us;
  }
  void check(int value = -1) {
    if (event(value))
      throw -1;
  }
  void embed(int t, int b) {
    if (unsigned(t) >= V || tiers[t] >= 4)
      throw -2;
    int tier = tiers[t];
    auto &s = table[24 * 257 + tier];
    size_t n = 2304 * (tier == 3 ? 4 : tier == 2 ? 1 : 2), off = n * rows[t];
    if (off + n > s.bytes)
      throw -3;
    memcpy(base + M + 9216 * b, s.data + off, n);
  }
  static int layer(int v) {
    return v < 6 ? v : v < 42 ? 6 + (v - 6) % 12 : v - 24;
  }
  void forward(const int *ids, int n, bool siblings = false) {
    ctl[54] = siblings;
    if (n < 1 || n > 17 || pos + n > limit)
      throw -4;
    ctl[1] = pos;
    ctl[2] = n;
    for (int b = 0; b < n; b++) {
      ctl[4 + b] = ids[b];
      embed(ids[b], b);
    }
    bool chained = false;
#ifdef GHOST_LAB
    // With a resident first layer, embedding and first routing share one RPC.
    chained = !table[0].bytes;
#endif
    call(chained ? 36 : 4, n * 9216);
    // The second dense buffer shares the end of the expert staging area.
    // At most 64 distinct experts can be routed by an eight-token batch.
    const bool overlap = n <= 8 && !ctl[59];
    std::future<void> copy;
    auto stage = [&](int visit) {
      auto &s = table[257 * layer(visit)];
      if (s.bytes >= 95 * M)
        throw -5;
      if (s.bytes)
        memcpy(base + (overlap && visit % 2 ? 257 : 1) * M, s.data, s.bytes);
    };
    for (int v = 0; v < 48; v++) {
      check();
      auto t = table + 257 * layer(v);
      if (copy.valid())
        copy.get();
      else if (!overlap || !v)
        stage(v);
      if (overlap && v < 47 && table[257 * layer(v + 1)].bytes)
        copy = std::async(std::launch::async, stage, v + 1);
      if (!chained) {
        ctl[44] = overlap && v % 2;
        call(5, t->bytes);
      }
      bool selected[128] = {};
      for (int j = 0; j < 8 * n; j++) {
        int e = ctl[64 + j];
        if (unsigned(e) >= 128)
          throw -6;
        selected[e] = true;
      }
      unsigned size = 0;
      for (int j = 0; j < 256; j++)
        if (selected[j % 128]) {
          auto &s = t[1 + j];
          if (!s.bytes)
            continue;
          if (s.bytes >= (overlap ? 161 : 256) * M - size)
            throw -7;
          memcpy(base + 96 * M + size, s.data, s.bytes);
          size += s.bytes;
        }
      chained = v < 47 && !table[257 * layer(v + 1)].bytes;
      call(chained ? 18 : 6, size);
    }
    pos += n;
    if (pos > 1040)
      saved = 0;
  }
  int head(int p) {
    ctl[1] = p;
    call(7);
    int t = ctl[3];
    if (unsigned(t) >= V || !std::isfinite(((float *)(base + 4096))[t]))
      throw -8;
    return t;
  }
  void append() {
    if (draft_pos == pos)
      return;
    ctl[1] = draft_pos;
    ctl[2] = pos;
    check();
    call(9);
    draft_pos = pos;
  }
  // Reuse the full live history or the saved system prefix with intact KV.
  void generate(const int *ids, int count, int maxout, int depth, int batch,
                bool adaptive, double *stats) {
    if (count < 1 || count > limit || maxout < 1 || maxout > limit - count ||
        batch < 1 || batch > 17 || depth < 0 || depth > 16 || (depth && !draft))
      throw -9;
    auto start = Clock::now();
    calls = bytes = dsp = 0;
    int prefix = ctl[51];
    bool tree = ctl[55] != 0;
    if (tree && depth != 1)
      throw -13;
    if (prefix < 0 || prefix >= count || prefix > 1024)
      throw -11;
    // Target-only calls skip draft fusion. A later speculative request
    // must regenerate missing taps before proposing its first token.
    if (!reusable || (depth && draft_pos != pos) || int(history.size()) > count ||
        !std::equal(history.begin(), history.end(), ids)) {
      if (reusable && saved && (!depth || draft_pos >= saved) && prefix == saved &&
          int(history.size()) >= saved &&
          std::equal(history.begin(), history.begin() + saved, ids)) {
        memcpy(base + M, checkpoint.data(), checkpoint.size());
        ctl[1] = saved;
        call(22, checkpoint.size());
        pos = saved;
        draft_pos = std::min(draft_pos, saved);
      } else {
        saved = pos = draft_pos = 0;
      }
      history.clear();
    }
    reusable = false;
    stats[0] = pos;
    while (pos < count) {
      int n = std::min(batch, (pos < prefix ? prefix : count) - pos);
      forward(ids + pos, n);
      if (depth)
        append();
      if (pos == prefix) {
        ctl[1] = prefix;
        call(21);
        if (ctl[52] <= 0 || ctl[52] > 4 * int(M))
          throw -12;
        checkpoint.assign(base + M, base + M + ctl[52]);
        saved = prefix;
      }
    }
    history.assign(ids, ids + count);
    if (stats[0] != count)
      next = head(pos - 1);
    stats[1] = since(start);
    check(next);
    int produced = 1, attempted = 0, accepted = 0, rounds = 0, cap = depth;
    double plain = 0, spec = 0;
    while (produced < maxout && next != 200006 && next != 200010) {
      auto round = Clock::now();
      int n = std::min(cap, maxout - produced - 1);
      if (adaptive && depth && !plain)
        n = 0;
      int seq[17] = {next};
      for (int j = 0; j < n; j++) {
        check();
        embed(seq[j], 0);
        ctl[1] = seq[j];
        ctl[2] = j;
        call(10, 9216);
        seq[j + 1] = ctl[3];
        float margin;
        memcpy(&margin, ctl + 45, sizeof margin);
        // The margin is an uncalibrated logit gap. Only shorten the draft.
        if (adaptive && margin < 1.f) {
          n = j + 1;
          break;
        }
      }
      bool branch = tree && n == 1 && pos + 3 <= limit;
      if (branch)
        seq[2] = ctl[53];
      attempted += n + int(branch);
      rounds += n > 0;
      int begin = pos, kept = 0;
      forward(seq, n + 1 + int(branch), branch);
      for (int j = 0; j <= n; j++) {
        next = head(begin + j);
        kept++;
        produced++;
        history.push_back(seq[j]);
        check(next);
        if (branch && !j && next == seq[2] && next != seq[1]) {
          call(23);
          seq[1] = seq[2];
          pos = begin + 2;
        }
        if (j == n || seq[j + 1] != next)
          break;
        accepted++;
        if (next == 200006 || next == 200010)
          break;
      }
      bool fuse = cap && produced + 1 < maxout && next != 200006 && next != 200010;
      if (kept < pos - begin) {
        pos = begin + kept;
        ctl[1] = pos;
#ifdef GHOST_LAB
        if (fuse) {
          call(35);
          draft_pos = pos;
        } else
#endif
          call(13);
      }
      // Fusion only affects future proposals, never the verified target.
      if (fuse)
        append();
      double per = since(round) / kept;
      if (n == 0)
        plain = plain ? 0.75 * plain + 0.25 * per : per;
      else if (adaptive) {
        spec = spec ? 0.5 * spec + 0.5 * per : per;
        cap = kept == n + 1 ? std::min(depth, cap + 1) : std::max(1, cap / 2);
        if (rounds >= 2 && spec >= plain)
          cap = 0;
      }
    }
    reusable = true;
    stats[2] = since(start);
    stats[3] = attempted;
    stats[4] = accepted;
    stats[5] = rounds;
    stats[6] = calls;
    stats[7] = bytes;
    stats[8] = dsp;
    stats[9] = cap;
  }
};
} // namespace
extern "C" void *make_runtime(uint8_t *base, const Slice *table,
                              const uint8_t *tiers, const uint32_t *rows,
                              int (*event)(int), int limit, int draft) {
  return new Host{base,  (int *)base, table,       tiers, rows,
                  event, limit,       bool(draft), {},    {}};
}
extern "C" int generate_runtime(void *ptr, const int *ids, int count,
                                int maxout, int depth, int batch, int adaptive,
                                double *stats) {
  auto &h = *(Host *)ptr;
  try {
    h.generate(ids, count, maxout, depth, batch, adaptive, stats);
    return 0;
  } catch (int code) {
    h.reusable = false;
    return code;
  } catch (...) {
    h.reusable = false;
    return -10;
  }
}
extern "C" void free_runtime(void *ptr) { delete (Host *)ptr; }
