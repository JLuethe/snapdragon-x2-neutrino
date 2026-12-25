#pragma once
// Destructive microbenchmarks only on a fresh session.
static int metrics(Context *c) {
  if (c->ready || c->bytes < 17 * MB)
    return AEE_EBADPARM;
  if (!c->team.live && !c->team.create())
    return AEE_EFAILED;
  auto out = (unsigned *)c->base;
  auto start = HAP_perf_get_time_us();
  auto mark = [&](int i) {
    auto end = HAP_perf_get_time_us();
    out[i] = end - start;
    start = end;
  };
  auto p = c->base + MB;
  invalidate(p, 16 * MB);
  mark(0);
  HVX_Vector acc = Q6_V_vzero();
  for (int i = 0; i < 16 * MB; i += 128)
    acc = Q6_V_vxor_VV(acc, *(HVX_Vector *)(p + i));
  out[20] = Q6_R_vextract_VR(acc, 0);
  mark(1);
  for (int i = 0; i < 16 * MB; i += 128)
    *(HVX_Vector *)(p + i) = acc;
  mark(2);
  for (int i = 0; i < 16 * MB; i += 32)
    asm volatile("dccleana(%0)" ::"r"(p + i) : "memory");
  asm volatile("barrier" ::: "memory");
  mark(3);
  auto vt = c->vtcm + MB;
  for (int j = 0; j < 32; j++) {
    for (int i = 0; i < MB; i += 128)
      *(HVX_Vector *)(vt + i) = acc;
    asm volatile("" ::: "memory");
  }
  mark(4);
  for (int j = 0; j < 32; j++) {
    asm volatile("" ::: "memory");
    for (int i = 0; i < MB; i += 128)
      acc = Q6_V_vxor_VV(acc, *(HVX_Vector *)(vt + i));
  }
  out[21] = Q6_R_vextract_VR(acc, 0);
  mark(5);
  for (int i = 0; i < 100; i++)
    c->team.run([](void *, int) {}, nullptr);
  mark(6);
  memset(c->vtcm + 544 * 1024, 0, 256 * 1024);
  memset(c->vtcm + 1152 * 1024, 0, 256 * 1024);
  mark(7);
  int ns[] = {32, 128, 1152, 2304, 3072};
  for (int i = 0; i < 5; i++) {
    for (int j = 0; j < 256; j++)
      hmx_multiply(c->vtcm, ns[i]);
    mark(8 + i);
  }
  return 0;
}

// Compare the same work alone and together. The two units use disjoint
// scratch regions. Timings include dispatch and waiting for all workers.
static int concurrency(Context *c) {
  if (c->ready)
    return AEE_EBADPARM;
  if (!c->team.live && !c->team.create())
    return AEE_EFAILED;
  auto vt = c->vtcm;
  auto output = (unsigned *)c->base;
  memset(vt, 1, 256 * 1024);
  memset(vt + 544 * 1024, 0, 192 * 1024);
  memset(vt + 1152 * 1024, 0, 192 * 1024);
  auto vector = [](void *arg, int id) {
    auto p = (HVX_Vector *)((uint8_t *)arg + id * 32768);
    HVX_Vector v = Q6_V_vzero();
    for (int j = 0; j < 256; j++) {
      asm volatile("" ::: "memory");
      for (int k = 0; k < 256; k++)
        v = Q6_Vw_vadd_VwVw(v, Q6_Vw_vrmpy_VbVb(p[k], p[k]));
    }
    p[0] = v;
  };
  auto matrix = [&]() {
    for (int i = 0; i < 512; i++)
      hmx_multiply(vt, 2304);
  };
  auto start = HAP_perf_get_time_us();
  c->team.run(vector, vt);
  auto a = HAP_perf_get_time_us();
  matrix();
  auto b = HAP_perf_get_time_us();
  c->team.dispatch(vector, vt);
  matrix();
  c->team.wait();
  auto end = HAP_perf_get_time_us();
  output[0] = a - start;
  output[1] = b - a;
  output[2] = end - b;
  // Unsigned activation by signed weight. 64x32 output, K=1024.
  // Time accumulator issue only, without output scaling or conversion.
  auto x = vt + 544 * 1024, w = vt + 1152 * 1024;
  start = HAP_perf_get_time_us();
  for (int i = 0; i < 4096; i++) {
    asm volatile("mxclracc" ::: "memory");
    asm volatile(
        "{ activation.ub = mxmem(%0,%1):deep\n weight.b = mxmem(%2,%3) }" ::"r"(
            x),
        "r"(65535), "r"(w), "r"(32767)
        : "memory");
  }
  asm volatile("mxclracc" ::: "memory");
  output[3] = HAP_perf_get_time_us() - start;
  return 0;
}
