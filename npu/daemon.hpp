#pragma once
#include <array>
extern "C" {
void *start_htp(uint32_t, uint32_t *);
int run_htp(uint32_t, uint32_t, uint32_t *);
void shutdown_htp();
void *make_runtime(uint8_t *, const void *, const uint8_t *, const uint32_t *,
                   int (*)(int), int, int);
int generate_runtime(void *, const int *, int, int, int, int, int, double *);
void free_runtime(void *);
}
// Native loader for trusted GHOSTHT1 release images. Staged mode does not
// need extra DSP mappings. All filenames and offsets are checked on the host.
struct HtpFile {
  struct Mapping {
    uint8_t *p = nullptr;
    size_t n = 0;
    ~Mapping() {
      if (p && p != MAP_FAILED)
        munmap(p, n);
    }
  } image;
  unordered_map<string, File::Span> entries;
  explicit HtpFile(const char *name) {
    int fd = open(name, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw runtime_error("missing NPU image");
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 1048576) {
      close(fd);
      throw runtime_error("truncated NPU image");
    }
    image.n = st.st_size;
    image.p = (uint8_t *)mmap(nullptr, image.n, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    auto base = image.p;
    if (base == MAP_FAILED || memcmp(base, "GHOSTHT1", 8))
      throw runtime_error("expected GHOSTHT1");
    uint32_t n;
    memcpy(&n, base + 8, 4);
    if (n > 1048576 - 12)
      throw runtime_error("bad image header");
    auto header = json::parse(base + 12, base + 12 + n);
    if (header.at("size") != image.n)
      throw runtime_error("wrong file size");
    for (auto &[k, e] : header.at("segments").items()) {
      size_t pos = e.at(0), bytes = e.at(1);
      if (pos < 1048576 || pos % 128 || pos > image.n || !bytes ||
          bytes > image.n - pos)
        throw runtime_error("invalid segment");
      entries[k] = {base + pos, bytes};
    }
  }
  const uint8_t *field(string_view key, size_t bytes) {
    auto s = entries.at("global");
    if (s.bytes < 4096)
      throw runtime_error("invalid global");
    uint32_t hash = 2166136261u;
    for (unsigned char c : key)
      hash = (hash ^ c) * 16777619u;
    auto hdr = (const uint32_t *)s.p;
    if (hdr[0] > 340)
      throw runtime_error("invalid directory");
    for (unsigned i = 0; i < hdr[0]; i++) {
      auto r = hdr + 1 + 3 * i;
      if (r[0] == hash && r[1] % 128 == 0 && r[1] <= s.bytes && r[2] >= bytes &&
          r[2] <= s.bytes - r[1])
        return s.p + r[1];
    }
    throw runtime_error("missing embedding lookup");
  }
};
struct NpuEngine {
  HtpFile f;
  array<File::Span, 24 * 257 + 4> table{};
  vector<string> sensors;
  vector<int> tokens;
  void *runtime = nullptr;
  uint8_t *base = nullptr;
  const uint8_t *tiers;
  const uint32_t *rows;
  static inline thread_local NpuEngine *owner = nullptr;
  static int event(int token) noexcept {
    try {
      if (!owner)
        return 1;
      if (token >= 0)
        owner->tokens.push_back(token);
      else
        owner->thermal();
      return 0;
    } catch (...) {
      return 1;
    }
  }
  void thermal() {
    if (sensors.empty())
      throw runtime_error("missing NPU sensors");
    for (auto &path : sensors) {
      int t;
      if (!(ifstream(path) >> t) || t >= 85000)
        throw runtime_error("NPU thermal stop");
    }
  }
  explicit NpuEngine(const char *path) : f(path) {
    for (int i = 0; i < 24; i++) {
      table[i * 257] = f.entries.at(to_string(i));
      string pre = string("L") + (i < 10 ? "0" : "") + to_string(i) + ".";
      for (int j = 0; j < 256; j++)
        table[i * 257 + 1 + j] =
            f.entries.at(pre + (j < 128 ? "gu" : "dn") + to_string(j % 128));
    }
    int j = 24 * 257;
    for (string k : {"q4_", "q3_", "tail", "t0_w"})
      table[j++] = f.entries.at("embed." + k);
    tiers = f.field("embed.tier_of_tok", V);
    rows = (const uint32_t *)f.field("embed.row_of_tok", 4 * V);
    for (int t = 0; t < V; t++) {
      int k = tiers[t];
      if (k > 3 ||
          rows[t] >= table[24 * 257 + k].bytes / (2304 * (k == 3   ? 4
                                                          : k == 2 ? 1
                                                                   : 2)))
        throw runtime_error("bad embedding row");
    }
  }
  void open_session() {
    for (auto &z : filesystem::directory_iterator("/sys/class/thermal")) {
      string name;
      ifstream(z.path() / "type") >> name;
      if (name.starts_with("nsp"))
        sensors.push_back(z.path() / "temp");
    }
    thermal();
    constexpr unsigned mb = 1 << 20, arena = 1760 * mb, globals = 1168 * mb;
    auto data = f.entries.at("global");
    if (data.bytes > globals)
      throw runtime_error("oversized global");
    uint32_t vtcm, us;
    base = (uint8_t *)start_htp(arena, &vtcm);
    if (!base)
      throw runtime_error("CDSP open failed");
    auto ctl = (int *)base;
    memset(base, 0, 4096);
    memcpy(base + arena - globals, data.p, data.bytes);
    ctl[0] = data.bytes;
    ctl[33] = ctl[46] = MAXT;
    ctl[34] = ctl[35] = ctl[47] = ctl[48] = 8;
    if (run_htp(3, 4096, &us))
      throw runtime_error("DSP initialization failed");
    runtime = make_runtime(base, table.data(), tiers, rows, event, MAXT, 0);
    if (!runtime)
      throw runtime_error("native host creation failed");
  }
  ~NpuEngine() {
    if (runtime)
      free_runtime(runtime);
    if (base)
      shutdown_htp();
  }
  size_t generate(const vector<int> &ids, int count) {
    double stats[10] = {};
    tokens.clear();
    tokens.reserve(count);
    auto ctl = (int *)base;
    ctl[51] = ctl[55] = ctl[59] = 0;
    owner = this;
    int rc = generate_runtime(runtime, ids.data(), ids.size(), count, 0, 17, 0,
                              stats);
    owner = nullptr;
    if (rc)
      throw runtime_error("native NPU generation stopped: " + to_string(rc));
    return size_t(stats[0]);
  }
};
