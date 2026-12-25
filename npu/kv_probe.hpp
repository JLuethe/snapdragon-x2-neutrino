#pragma once
// A single KV head at full model stride. Use the same cache implementation
// as generation and return every reconstructed vector for an independent check.
static int kv_probe(Context *c, unsigned bytes) {
  auto b = c->base;
  auto ctl = (int *)b;
  int n = ctl[0], kb = ctl[1], vb = ctl[2], full = ctl[3], pos = ctl[4],
      head = ctl[5];
  if (n < 32 || n > 8192 || !kv::valid(kb) || !kv::valid(vb) || pos < 31 ||
      pos >= n || (!full && pos < n - 17) || head < 0 || head >= 8 ||
      bytes < MB + n * 1024 ||
      c->bytes < 2 * MB + n * 2048 + kv::Cache::size(n, kb, vb))
    return AEE_EBADPARM;
  auto x = (float *)(b + MB);
  auto dest = x + n * 256;
  kv::Cache cache;
  int used = cache.init(b + 2 * MB + n * 2048, n, kb, vb, full);
  ctl[6] = used;
  auto start = HAP_perf_get_time_us();
  for (int i = 0; i < n; i++) {
    cache.k.put(i % cache.slots, head, x + 256 * i);
    cache.v.put(i % cache.slots, head, x + 256 * i + 128);
  }
  auto t1 = HAP_perf_get_time_us();
  int first = n - cache.slots;
  for (int i = first; i < n; i++) {
    kv::Head z;
    cache.k.get(i % cache.slots, head, z);
    z.store(dest + 256 * i);
    cache.v.get(i % cache.slots, head, z);
    z.store(dest + 256 * i + 128);
  }
  auto t2 = HAP_perf_get_time_us();
  auto q = (float *)(b + 4096);
  auto rel = q + 128;
  auto bias = (float *)(b + 8192);
  auto out = (float *)(b + 768);
  for (int i = 0; i < 4; i++) {
    memcpy(out, q, 512);
    cache.attend(pos, head, out, rel, bias, rel[16]);
  }
  auto t3 = HAP_perf_get_time_us();
  // Standalone HMX QK tile, including reconstruction and FP16 repacking.
  auto a = (Half *)(c->vtcm + 544 * 1024), w = (Half *)(c->vtcm + 1152 * 1024);
  auto y = (Half *)(c->vtcm + 1792 * 1024);
  memset(a, 0, 128 * 64);
  for (int k = 0; k < 128; k++)
    a[k / 32 * 1024 + 2 * (k % 32)] = q[k];
  for (int j = 0; j < 32; j++) {
    kv::Head z;
    cache.k.get((pos - j) % cache.slots, head, z);
    float row[128];
    z.store(row);
    for (int k = 0; k < 128; k++)
      w[k / 2 * 64 + j * 2 + k % 2] = row[k];
  }
  hmx_multiply(c->vtcm, 128);
  for (int j = 0; j < 32; j++)
    ((float *)(b + 1536))[j] = y[j * 2];
  auto t4 = HAP_perf_get_time_us();
  for (int j = 0; j < 32; j++) {
    kv::Head z, query;
    query.load(q);
    cache.k.get((pos - j) % cache.slots, head, z);
    ((float *)(b + 1792))[j] = z.product(query);
  }
  ctl[11] = HAP_perf_get_time_us() - t4;
  ctl[7] = t1 - start;
  ctl[8] = t2 - t1;
  ctl[9] = t3 - t2;
  ctl[10] = t4 - t3;
  for (int i = first * 1024; i < n * 1024; i += 32)
    asm volatile("dccleana(%0)" ::"r"((uint8_t *)dest + i) : "memory");
  return 0;
}

// Fill each visit in its own RPC, then read back after every other visit
// has written. Encode the address in signs so quantization preserves it.
static int kv_stress(Context *c) {
  auto ctl = (int *)c->base;
  int n = ctl[0], visit = ctl[1], check = ctl[2];
  constexpr int kb = 8, vb = 4;
  static_assert(48 * sizeof(History) < 31 * MB);
  if (c->ready || n < 1024 || n > 8192 || visit < 0 || visit >= 48 ||
      c->bytes < 32 * MB + kv::Cache::total(n, kb, vb))
    return AEE_EBADPARM;
  auto hptr = (History *)(c->base + MB) + visit;
  auto cursor = c->base + 32 * MB;
  for (int j = 0; j < visit; j++)
    cursor += kv::Cache::size(j % 6 == 5 ? n : min(n, 1040), kb, vb);
  if (!check) {
    new (hptr) History;
    hptr->cache.init(cursor, n, kb, vb, visit % 6 == 5);
  }
  auto &h = *hptr;
  auto &cache = h.cache;
  if (cache.k.data != cursor ||
      cache.slots != (visit % 6 == 5 ? n : min(n, 1040)) ||
      cache.k.bits != kb || cache.v.bits != vb)
    return AEE_EBADPARM;
  float k[1024] = {}, v[1024] = {};
  if (!check) {
    for (int t = 0; t < n; t++) {
      for (int j = 0; j < 8; j++) {
        int id = (visit * 8 + j) * 8192 + t;
        for (int b = 0; b < 22; b++) {
          k[j * 128 + b] = id & (1 << b) ? 1.f : -1.f;
          v[j * 128 + b] = -k[j * 128 + b];
        }
      }
      cache.write(t, k, v);
      h[t].kc[0] = visit * 8192 + t;
    }
  } else {
    for (int t = n - cache.slots; t < n; t++)
      for (int j = 0; j < 8; j++) {
        kv::Head z;
        cache.k.get(t % cache.slots, j, z);
        z.store(k);
        cache.v.get(t % cache.slots, j, z);
        z.store(v);
        int id = (visit * 8 + j) * 8192 + t;
        for (int b = 0; b < 22; b++) {
          float expected = id & (1 << b) ? 1.f : -1.f;
          if (fabsf(k[b] - expected) > 1e-5f || fabsf(v[b] + expected) > 1e-5f)
            return AEE_EFAILED;
        }
      }
    // Rewrite the first rejected position using each retained lag in turn.
    int t = n - 16;
    for (int lag = 1; lag <= 3; lag++) {
      float weights[4] = {}, out = 0;
      weights[3 - lag] = 1;
      conv(h, t, &out, 1, h[t].kc, weights);
      if (fabsf(out - (visit * 8192 + t - lag) / sqrtf(5)) > .05f)
        return AEE_EFAILED;
    }
  }
  ctl[3] = cache.slots;
  return 0;
}
