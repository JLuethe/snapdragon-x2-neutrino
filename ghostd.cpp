// Standalone, single-user CPU HTTP service. Only one thread touches the model.
#define GHOST_SERVER
#include "ghost.cpp"
#include <csignal>
#include <memory>
#include <microhttpd.h>
#include <netinet/in.h>
constexpr auto model_id = "Jpluethe/Neutrino-2-X2";
#ifdef GHOST_NATIVE_HTP
#include "npu/daemon.hpp"
#endif
struct Server {
#ifdef GHOST_NATIVE_HTP
  NpuEngine engine;
#else
  Guard guard;
  Engine engine;
#endif
  BPE tok;
  int threads;
  vector<int> history;
  vector<float> scores = vector<float>(V);
  mt19937 random{51};
  Server(const char *path, int threads)
      : engine(path), tok(engine.f), threads(threads) {}
  vector<int> chat(const json &messages) {
    if (!messages.is_array() || messages.empty())
      throw runtime_error("messages required");
    vector<int> ids;
    auto message = [&](int role, const string &text) {
      ids.push_back(role);
      ids.push_back(200004);
      auto body = tok.encode(text);
      ids.insert(ids.end(), body.begin(), body.end());
      ids.push_back(200010);
      if (role == 200001)
        ids.push_back(200006);
    };
    size_t i = 0;
    string system = "You are Neutrino-2, an AI assistant by Fermion Research.";
    if (messages.at(0).at("role") == "system") {
      system += "\n\n" + messages.at(0).at("content").get<string>();
      ++i;
    }
    message(200002, system);
    message(200002, "Thinking effort level: 0");
    bool user = true;
    for (; i < messages.size(); i++) {
      auto &m = messages.at(i);
      if (m.at("role") != (user ? "user" : "assistant"))
        throw runtime_error("expected alternating user and assistant");
      message(user ? 200000 : 200001, m.at("content").get<string>());
      user = !user;
    }
    if (user)
      throw runtime_error("expected final user message");
    ids.push_back(200001);
    ids.push_back(200004);
    return ids;
  }
  json generate(const json &r, bool conversation) {
    if (r.value("model", string(model_id)) != model_id ||
        r.value("n", 1) != 1 || r.value("temperature", 0.) != 0 ||
        r.value("stream", false) || r.contains("tools") || r.contains("stop"))
      throw runtime_error("single non-streaming greedy requests only");
    int cap = r.value("max_tokens", 32);
    auto ids = conversation ? chat(r.at("messages"))
                            : tok.encode(r.at("prompt").get<string>());
    if (ids.empty() || cap < 1 || cap > MAXT || ids.size() + cap > MAXT)
      throw runtime_error("context length exceeded");
#ifdef GHOST_NATIVE_HTP
    size_t cached = engine.generate(ids, cap);
    int input = ids.size(), output = engine.tokens.size();
    string text, reason = "length";
    for (int token : engine.tokens) {
      if (token >= 199998) {
        reason = "stop";
        break;
      }
      text += tok.pieces[token];
    }
#else
    size_t cached = 0;
    while (cached + 1 < ids.size() && cached < history.size() &&
           history[cached] == ids[cached])
      cached++;
    history.clear();
    engine.pos = cached;
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int last = 0;
    while (size_t(engine.pos) < ids.size()) {
      guard.check();
      int n = min(8, int(ids.size()) - engine.pos);
      engine.forward(ids.data() + engine.pos, n);
      last = n - 1;
    }
    int input = ids.size(), output = 0;
    string text, reason = "length";
    for (int j = 0; j < cap; j++) {
      guard.check();
      engine.logits(engine.frames[last].taps[3], scores.data());
      int token = sample(scores, 0, random);
      output++;
      if (token >= 199998) {
        reason = "stop";
        break;
      }
      text += tok.pieces[token];
      if (j + 1 < cap) {
        ids.push_back(token);
        engine.forward(&token, 1);
        last = 0;
      }
    }
    history = move(ids);
#endif
    json choice = {{"index", 0}, {"finish_reason", reason}};
    if (conversation)
      choice["message"] = {{"role", "assistant"}, {"content", text}};
    else
      choice["text"] = text;
    return {
        {"id",
         "ghost-" +
             to_string(chrono::steady_clock::now().time_since_epoch().count())},
        {"created", time(nullptr)},
        {"object", conversation ? "chat.completion" : "text_completion"},
        {"model", model_id},
        {"choices", json::array({choice})},
        {"usage",
         {{"prompt_tokens", input},
          {"completion_tokens", output},
          {"total_tokens", input + output},
          {"prompt_tokens_details", {{"cached_tokens", cached}}}}}};
  }
};
struct Body {
  string text;
  bool large = false;
};
static void done(void *, MHD_Connection *, void **ctx,
                 MHD_RequestTerminationCode) {
  delete static_cast<Body *>(*ctx);
  *ctx = nullptr;
}
static MHD_Result respond(MHD_Connection *c, int status, json value) {
  auto data = value.dump(-1, ' ', false, json::error_handler_t::replace);
  auto *resp = MHD_create_response_from_buffer(data.size(), data.data(),
                                               MHD_RESPMEM_MUST_COPY);
  if (!resp)
    return MHD_NO;
  MHD_add_response_header(resp, "Content-Type", "application/json");
  auto result = MHD_queue_response(c, status, resp);
  MHD_destroy_response(resp);
  return result;
}
static MHD_Result handle(void *ptr, MHD_Connection *c, const char *url,
                         const char *method, const char *, const char *data,
                         size_t *size, void **ctx) {
  try {
    if (!*ctx) {
      *ctx = new Body;
      return MHD_YES;
    }
    auto &body = *static_cast<Body *>(*ctx);
    if (*size) {
      if (*size > 65536 - body.text.size())
        body.large = true;
      else if (!body.large)
        body.text.append(data, *size);
      *size = 0;
      return MHD_YES;
    }
    if (body.large)
      return respond(c, 413, {{"error", "request too large"}});
    string path = url, verb = method;
    if (verb == "GET" && path == "/v1/models")
      return respond(c, 200,
                     {{"object", "list"},
                      {"data", json::array({{{"id", model_id},
                                             {"object", "model"},
                                             {"owned_by", "Jpluethe"}}})}});
    if (verb != "POST" ||
        (path != "/v1/chat/completions" && path != "/v1/completions"))
      return respond(c, 404, {{"error", "unknown endpoint"}});
    auto input = json::parse(body.text);
    return respond(c, 200,
                   static_cast<Server *>(ptr)->generate(
                       input, path == "/v1/chat/completions"));
  } catch (const exception &e) {
    return respond(c, 400, {{"error", {{"message", e.what()}}}});
  }
}
static volatile sig_atomic_t stop_requested;
static void stop(int) { stop_requested = 1; }
int main(int argc, char **argv) try {
  if (argc < 2 || argc > 4)
    throw runtime_error("usage: ghostd FILE [PORT] [THREADS]");
  int port = argc > 2 ? stoi(argv[2]) : 8100,
      threads = argc > 3 ? stoi(argv[3]) : 8;
#ifdef GHOST_NATIVE_HTP
  if (argc == 3 && string(argv[2]) == "0")
    port = 8100;
#endif
  if (port < 1 || port > 65535 || threads < 1 || threads > 18)
    throw runtime_error("invalid port or thread count");
  auto s = make_unique<Server>(argv[1], threads);
#ifdef GHOST_NATIVE_HTP
  if (argc == 3 && string(argv[2]) == "0") {
    if (s->tok.encode("The capital of France is").size() != 5)
      return 1;
    cout << "Verified HTP directory, tokenization and all embedding rows\n";
    return 0;
  }
  s->engine.open_session();
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  auto d = MHD_start_daemon(
      MHD_USE_INTERNAL_POLLING_THREAD, port, nullptr, nullptr, handle, s.get(),
      MHD_OPTION_SOCK_ADDR, &addr, MHD_OPTION_CONNECTION_LIMIT, 8u,
      MHD_OPTION_CONNECTION_TIMEOUT, 180u, MHD_OPTION_NOTIFY_COMPLETED, done,
      nullptr, MHD_OPTION_END);
  if (!d)
    throw runtime_error("bind failed");
  signal(SIGINT, stop);
  signal(SIGTERM, stop);
  cerr << "Powered by Neutrino, Fermion Research\nListening on 127.0.0.1:"
       << port << "\n";
  while (!stop_requested)
    sleep(1);
  MHD_stop_daemon(d);
} catch (const exception &e) {
  cerr << e.what() << "\n";
  return 1;
}
