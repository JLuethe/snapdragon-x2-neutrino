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
