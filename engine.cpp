#include "model.hpp"
extern "C" Engine *create(const char *path, int threads, int approx) {
  try {
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    auto e = new Engine(path);
    e->approximate = approx;
    return e;
  } catch (exception &e) {
    cerr << e.what() << endl;
    return nullptr;
  }
}
extern "C" void destroy(Engine *e) { delete e; }
extern "C" int batch_forward(Engine *e, int pos, const int *t, int n,
                             float *out) {
  try {
    if (pos < 0 || pos > e->pos)
      return -1;
    e->pos = pos;
    e->forward(t, n);
    for (int i = 0; i < n; i++)
      memcpy(out + i * 4 * D, e->frames[i].taps, 4 * D * sizeof(float));
    return 0;
  } catch (exception &e) {
    cerr << e.what() << endl;
    return -1;
  }
}
extern "C" void project_head(Engine *e, const float *x, float *out) {
  e->logits(x, out);
}
#include "draft.hpp"
extern "C" Draft *draft_create(Engine *e) {
  try {
    return new Draft(*e);
  } catch (exception &) {
    return nullptr;
  }
}
extern "C" void draft_free(Draft *d) { delete d; }
extern "C" int draft_tokens(Draft *d, int start, const float *taps, int n,
                            int token, int count, int *out) {
  if (start < 0 || start > d->length || n < 1 || count < 1 || count > 16 ||
      start + n + count > MAXT)
    return -1;
  try {
    for (int i = 0; i < n; i++)
      d->append(taps + i * 4 * D, start + i);
    for (int i = 0; i < count; i++)
      out[i] = token = d->step(token, i);
    return 0;
  } catch (exception &e) {
    cerr << e.what() << endl;
    return -1;
  }
}
