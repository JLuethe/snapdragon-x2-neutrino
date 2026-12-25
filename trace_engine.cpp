#define GHOST_TRACE
#include "engine.cpp"

// Invocation owns both output arrays. Nothing remains attached on return.
extern "C" int capture_visits(Engine *e, const int *ids, int n, float *state,
                              int *routes, float *taps, const int *fixed) {
  if (!e || !ids || !state || !routes || !taps || n < 1 || n > B)
    return -1;
  if (fixed)
    for (int i = 0; i < n * 48; ++i) {
      bool seen[128] = {};
      for (int j = 0; j < 8; ++j) {
        int id = fixed[i * 8 + j];
        if (unsigned(id) >= 128 || seen[id])
          return -1;
        seen[id] = true;
      }
    }
  e->fixed_routes = fixed;
  e->trace = state;
  e->trace_ids = routes;
  int rc = batch_forward(e, 0, ids, n, taps);
  e->fixed_routes = nullptr;
  e->trace = nullptr;
  e->trace_ids = nullptr;
  return rc;
}
