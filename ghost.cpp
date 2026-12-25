// Standalone text completion. Byte-level BPE using the embedded tokenizer.
#include "model.hpp"
#include <chrono>
#include <filesystem>
#include <numeric>
#include <random>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
struct BPE {
  vector<string> pieces;
  unordered_map<string, int> vocab;
  unordered_map<uint64_t, int> rank;
  pcre2_code *regex;
  pcre2_match_data *match;
  static uint64_t pairkey(int a, int b) { return ((uint64_t)a << 32) | b; }
  template<class Image> BPE(Image &f) : pieces(V) {
    auto span = f.entries.at("tokenizer");
    json t = json::parse(span.p, span.p + span.bytes);
    string pattern = t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"];
    int err;
    PCRE2_SIZE offset;
    regex = pcre2_compile((PCRE2_SPTR)pattern.data(), pattern.size(),
                          PCRE2_UTF | PCRE2_UCP, &err, &offset, nullptr);
    if (!regex)
      throw runtime_error("tokenizer regex failed");
    match = pcre2_match_data_create_from_pattern(regex, nullptr);
    unordered_map<string, char> byte;
    for (int i = 0, extra = 256; i < 256; i++) {
      int c = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174
                  ? i
                  : extra++;
      string ch;
      if (c < 128)
        ch += char(c);
      else {
        ch += char(192 | (c >> 6));
        ch += char(128 | (c & 63));
      }
      byte[ch] = char(i);
    }
    auto decode = [&](const string &txt) {
      string s;
      for (size_t i = 0; i < txt.size();) {
        int n = (unsigned char)txt[i] < 128 ? 1 : 2;
        s += byte.at(txt.substr(i, n));
        i += n;
      }
      return s;
    };
    for (auto &[k, v] : t["model"]["vocab"].items()) {
      string raw = decode(k);
      pieces.at(v.get<int>()) = raw;
      vocab[raw] = v;
    }
    int r = 0;
    for (auto &pair : t["model"]["merges"]) {
      int a = vocab.at(decode(pair[0])), b = vocab.at(decode(pair[1]));
      rank[pairkey(a, b)] = r++;
    }
  }
  ~BPE() {
    pcre2_match_data_free(match);
    pcre2_code_free(regex);
  }
  vector<int> encode(string text) {
    vector<int> result;
    for (size_t pos = 0; pos < text.size();) {
      int rc = pcre2_match(regex, (PCRE2_SPTR)text.data(), text.size(), pos,
                           PCRE2_ANCHORED, match, nullptr);
      if (rc < 0)
        throw runtime_error("invalid UTF-8 or tokenizer mismatch");
      auto v = pcre2_get_ovector_pointer(match);
      string part = text.substr(pos, v[1] - pos);
      pos = v[1];
      if (vocab.count(part)) {
        result.push_back(vocab.at(part));
        continue;
      }
      vector<int> seq;
      for (char c : part)
        seq.push_back(vocab.at(string(1, c)));
      while (seq.size() > 1) {
        int best = INT_MAX;
        size_t index = 0;
        for (size_t j = 1; j < seq.size(); j++) {
          auto it = rank.find(pairkey(seq[j - 1], seq[j]));
          if (it != rank.end() && it->second < best) {
            best = it->second;
            index = j;
          }
        }
        if (!index)
          break;
        seq[index - 1] = vocab.at(pieces[seq[index - 1]] + pieces[seq[index]]);
        seq.erase(seq.begin() + index);
      }
      result.insert(result.end(), seq.begin(), seq.end());
    }
    return result;
  }
};
struct Guard {
  vector<string> paths;
  Guard() {
    for (auto &z : filesystem::directory_iterator("/sys/class/thermal")) {
      string type;
      ifstream(z.path() / "type") >> type;
      if (type.starts_with("cpu") && filesystem::exists(z.path() / "temp"))
        paths.push_back(z.path() / "temp");
    }
    if (paths.empty())
      throw runtime_error("CPU sensors unavailable");
  }
  void check() {
    for (auto &p : paths) {
      int t;
      if (!(ifstream(p) >> t) || t >= 88000)
        throw runtime_error("CPU thermal guard stopped inference");
    }
  }
};
// Greedy by default. Temperature sampling draws from the top 40 logits.
static int sample(const vector<float> &scores, float temperature,
                  mt19937 &rng) {
  if (!all_of(scores.begin(), scores.end(),
              [](float v) { return isfinite(v); }))
    throw runtime_error("nonfinite logits");
  if (!temperature)
    return max_element(scores.begin(), scores.end()) - scores.begin();
  constexpr int K = 40;
  static thread_local vector<int> order(V);
  iota(order.begin(), order.end(), 0);
  partial_sort(order.begin(), order.begin() + K, order.end(),
               [&](int a, int b) { return scores[a] > scores[b]; });
  double weights[K];
  for (int i = 0; i < K; i++)
    weights[i] = exp((scores[order[i]] - scores[order[0]]) / temperature);
  return order[discrete_distribution<int>(weights, weights + K)(rng)];
}
#ifndef GHOST_SERVER
int main(int argc, char **argv) try {
  if (argc < 3 || argc > 7) {
    cerr << "Usage: ghost FILE PROMPT [COUNT] [THREADS] [TEMPERATURE] [SEED]\n";
    return 2;
  }
  float temperature = argc >= 6 ? stof(argv[5]) : 0;
  if (!isfinite(temperature) || temperature < 0)
    throw runtime_error("invalid temperature");
  mt19937 rng(argc >= 7 ? stoul(argv[6]) : 51);
  Guard guard;
  guard.check();
  int count = argc >= 4 ? stoi(argv[3]) : 16,
      threads = argc >= 5 ? stoi(argv[4]) : 12;
  if (count < 1 || count > MAXT || threads < 1 || threads > 18)
    throw runtime_error("invalid count or threads");
  omp_set_dynamic(0);
  omp_set_num_threads(threads);
  auto m = make_unique<Engine>(argv[1]);
  BPE tok(m->f);
  auto ids = tok.encode(argv[2]);
  if (ids.empty() || ids.size() + count > MAXT)
    throw runtime_error("invalid context length");
  vector<float> scores(V);
  int n = 0;
  for (size_t i = 0; i < ids.size(); i += 8) {
    guard.check();
    n = min(8, int(ids.size() - i));
    m->forward(ids.data() + i, n);
  }
  for (int j = 0; j < count; j++) {
    guard.check();
    m->logits(m->frames[n - 1].taps[3], scores.data());
    int token = sample(scores, temperature, rng);
    if (token >= 199998)
      break;
    cout << tok.pieces[token] << flush;
    if (j + 1 < count) {
      m->forward(&token, 1);
      n = 1;
    }
  }
  cout << endl;
  return 0;
} catch (exception &e) {
  cerr << e.what() << endl;
  return 1;
}
#endif
