#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include "kv.hpp"
// Distinct sibling values make accidental attention to the other child visible.
alignas(128) static uint8_t data[2][128 * 1024], recent[2][128 * 1024];
int main() {
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  alignas(128) float key[1024] = {}, v[1024], x[128], y[128];
  for (int keep : {0, 3}) {
    kv::Cache test[2];
    for (int i = 0; i < 2; i++) {
      if (test[i].init(data[i], 64, 8, 4, true) > int(sizeof(data[i])))
        return 1;
      if (keep)
        test[i].preserve(recent[i], keep);
    }
    for (int t = 0; t <= 27; t++) {
      for (int j = 0; j < 1024; j++)
        v[j] = t == 26 ? 1000.f : float(t + 1) + .25f * (j % 5);
      test[0].write(t, key, v);
      if (t != 26)
        test[1].write(t == 27 ? 26 : t, key, v);
    }
    for (int pass = 0; pass < 2; pass++) {
      memset(x, 0, sizeof x);
      memset(y, 0, sizeof y);
      test[0].attend(27, 3, x, nullptr, nullptr, 0.f, !pass);
      test[1].attend(pass ? 27 : 26, 3, y, nullptr, nullptr, 0.f);
      for (int j = 0; j < 128; j++)
        if (!std::isfinite(x[j]) || fabsf(x[j] - y[j]) > 1e-5f)
          return 2;
      if (!pass) {
        test[0].promote(27);
        for (int j = 0; j < 1024; j++)
          v[j] = 1.f;
        for (auto &cache : test)
          cache.write(27, key, v);
      }
    }
    printf(
        "{\"recent\":%d,\"sibling_match\":true,\"continuation_match\":true}\n",
        keep);
  }
  SIM_RELEASE_HVX;
  return 0;
}
