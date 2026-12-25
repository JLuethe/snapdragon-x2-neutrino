#include <hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
alignas(128) static uint8_t data[9 * 1024 * 1024];
#include "kv.hpp"
int main() {
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  alignas(128) float zero[1024] = {}, v[1024], q[128], rel[16] = {},
                     bias[16 * 1024] = {};
  rel[0] = 1;
  bias[1023] = logf(2.f);
  for (int bits : {16, 8, 4})
    for (bool global : {false, true}) {
      kv::Cache cache;
      if (cache.init(data, 2048, bits, bits, global) > sizeof data)
        return 1;
      for (int t = 0; t < 2048; t++) {
        for (float &x : v)
          x = t == 0 ? 16.f : t == 1 ? 8.f : t == 1024 ? 4.f : 0.f;
        cache.write(t, zero, v);
        if (t != 1023 && t != 1024 && t != 1039 && t != 1040 && t != 2047)
          continue;
        memset(q, 0, sizeof q);
        cache.attend(t, 3, q, rel, bias, 0.f);
        int length = global ? t + 1 : std::min(t + 1, 1024);
        float ref = 0;
        for (int lag = 0; lag < length; lag++) {
          int p = t - lag;
          ref += (lag == 1023 ? 2 : 1) * (p == 0      ? 16.f
                                          : p == 1    ? 8.f
                                          : p == 1024 ? 4.f
                                                      : 0.f);
        }
        ref /= (length + 2);
        for (float x : q)
          if (!std::isfinite(x) || fabsf(x - ref) > 1.e-5f)
            return 2;
      }
      printf("{\"bits\":%d,\"global\":%d,\"checks\":5}\n", bits, global);
    }
  SIM_RELEASE_HVX;
}
