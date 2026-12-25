#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include "kv.hpp"
// Test discontiguous pages without a FastRPC session. Only address boundaries
// are populated, so these results say nothing about long-prompt accuracy.
static constexpr int stride = 4096 * (1024 + 64);
alignas(128) static uint8_t storage[kv::MaxPages][stride];
int main() {
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  kv::Cache cache;
  kv::Page directory[kv::MaxPages - 1];
  alignas(128) float k[1024], v[1024];
  for (int i = 0; i < kv::MaxPages; i++) {
    auto data = storage[(i * 7) % kv::MaxPages];
    if (!i) {
      if (cache.init(data, 4096, 4, 4, true) != stride)
        return 1;
    } else
      cache.extend(directory, data);
    for (int t : {4096 * i, 4096 * i + 4095}) {
      for (int j = 0; j < 1024; j++)
        k[j] = -(v[j] = float(t + 1));
      cache.write(t, k, v);
    }
    if (i == 3 || i == 7 || i == 15 || i == 31) {
      for (int j = 0; j <= i; j++) {
        for (int t : {4096 * j, 4096 * j + 4095}) {
          int slot = t;
          auto &page = cache.page(slot);
          if (slot != t % 4096)
            return 2;
          kv::Head head;
          page.k.get(slot, 7, head);
          head.store(k);
          page.v.get(slot, 7, head);
          head.store(v);
          if (fabsf(k[127] + t + 1) > .03f || fabsf(v[0] - t - 1) > .03f)
            return 3;
        }
      }
      // Uniform logits and one zero-valued sink. Non-boundary scales and
      // vectors are zero-initialized. Check the full scan across every page.
      alignas(128) float query[128] = {};
      cache.attend(cache.slots - 1, 7, query, nullptr, nullptr, 0.f);
      double numerator = 0;
      for (int j = 0; j <= i; j++)
        numerator += 4096 * j + 1 + 4096 * (j + 1);
      float expected = numerator / (cache.slots + 1);
      for (float value : query)
        if (!std::isfinite(value) || fabsf(value - expected) > 1e-4f)
          return 4;
      printf("{\"slots\":%d,\"checked_boundaries\":%d,\"uniform_output\":%g}\n",
             cache.slots, 2 * (i + 1), query[0]);
    }
  }
  SIM_RELEASE_HVX;
  return 0;
}
