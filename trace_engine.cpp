#define GHOST_TRACE
#include "engine.cpp"

// Invocation owns both output arrays. Nothing remains attached on return.
extern "C" int capture_visits(Engine *e, const int *ids, int n, float *state,
                              int *routes, float *taps) {
  if (!e || !ids || !state || !routes || !taps || n < 1 || n > B)
    return -1;
  e->trace = state;
  e->trace_ids = routes;
  int rc = batch_forward(e, 0, ids, n, taps);
  e->trace = nullptr;
  e->trace_ids = nullptr;
  return rc;
}
