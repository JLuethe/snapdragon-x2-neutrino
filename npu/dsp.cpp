#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "ghosthtp.h"
#include "workers.hpp"
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
struct Context {
  Pool team;
  uint8_t *base, *vtcm;
  uint32_t bytes, id;
  bool ready;
  uint8_t *banks[48];
  uint32_t sizes[48], count;
};
#include "expert.hpp"
#include "graph.hpp"
#include "kv.hpp"
#include "kv_probe.hpp"
#include "hmx.hpp"
static Context *ctx(remote_handle64 h) { return (Context *)(uintptr_t)h; }
extern "C" AEEResult ghosthtp_open(const char *, remote_handle64 *h) {
  auto c = (Context *)calloc(1, sizeof(Context));
  if (!c)
    return AEE_ENOMEMORY;
  HAP_power_request_t vote = {};
  vote.type = HAP_power_set_HVX;
  vote.hvx.power_up = 1;
  if (HAP_power_set(c, &vote)) {
    free(c);
    return AEE_EFAILED;
  }
  vote = {};
  vote.type = HAP_power_set_HMX_v2;
  vote.hmx_v2.set_power = 1;
  vote.hmx_v2.power_up = 1;
  vote.hmx_v2.set_clock = 1;
  vote.hmx_v2.min_corner = vote.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_NOM;
  vote.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
  if (HAP_power_set(c, &vote)) {
    HAP_power_destroy(c);
    free(c);
    return AEE_EFAILED;
  }
  vote = {};
  vote.type = HAP_power_set_DCVS_v3;
  auto &dc = vote.dcvs_v3;
  dc.set_dcvs_enable = 1;
  dc.dcvs_enable = 0;
  dc.set_core_params = dc.set_bus_params = 1;
  dc.core_params.min_corner = dc.bus_params.min_corner = HAP_DCVS_VCORNER_NOM;
  dc.core_params.target_corner = dc.bus_params.target_corner =
      HAP_DCVS_VCORNER_NOM;
  dc.core_params.max_corner = dc.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
  HAP_power_set(c, &vote);
  *h = (uintptr_t)c;
  return 0;
}
extern "C" AEEResult ghosthtp_close(remote_handle64 h) {
  auto c = ctx(h);
  c->team.stop();
  if (c->id) {
    HAP_compute_res_release_cached(c->id);
    HAP_compute_res_release(c->id);
  }
  for (unsigned i = 0; i < c->count; i++)
    HAP_munmap2(c->banks[i], c->sizes[i]);
  if (c->base)
    HAP_munmap2(c->base, c->bytes);
  HAP_power_destroy(c);
  free(c);
  return 0;
}
extern "C" AEEResult ghosthtp_bind(remote_handle64 h, int32 fd, uint32 bytes,
                                   uint32 *vtcm) {
  auto c = ctx(h);
  if (c->base || bytes < 4194304)
    return AEE_EBADPARM;
  void *p = HAP_mmap2(NULL, bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
  if (!p || p == (void *)-1)
    return AEE_ENOMEMORY;
  c->base = (uint8_t *)p;
  c->bytes = bytes;
  compute_res_attr_t a;
  HAP_compute_res_attr_init(&a);
  HAP_compute_res_attr_set_serialize(&a, 0);
  HAP_compute_res_attr_set_cache_mode(&a, 1);
  HAP_compute_res_attr_set_vtcm_param_v2(&a, 2097152, 2097152, 2097152);
  HAP_compute_res_attr_set_hmx_param(&a, 1);
  uint32_t id = HAP_compute_res_acquire(&a, 1000000);
  void *v = NULL;
  if (!id)
    return AEE_EFAILED;
  if (HAP_compute_res_attr_get_vtcm_ptr_v2(&a, &v, (unsigned *)vtcm) || !v ||
      *vtcm < 2097152 || HAP_compute_res_acquire_cached(id, 1000000)) {
    HAP_compute_res_release(id);
    return AEE_EFAILED;
  }
  c->id = id;
  c->vtcm = (uint8_t *)v;
  for (int r = 4; r <= 8; r++)
    ((Plan *)(c->vtcm + 384 * 1024))[r - 4].init(r);
  return 0;
}

extern "C" AEEResult ghosthtp_attach(remote_handle64 h, int32 fd, uint32 bytes,
                                     uint32 *index) {
  auto c = ctx(h);
  if (!c->base || c->count >= 48 || bytes < 4096 || bytes % 4096)
    return AEE_EBADPARM;
  void *p = HAP_mmap2(NULL, bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
  if (!p || p == (void *)-1)
    return AEE_ENOMEMORY;
  *index = c->count++;
  c->banks[*index] = (uint8_t *)p;
  c->sizes[*index] = bytes;
  return 0;
}
#include "metrics.hpp"
#ifdef GHOST_INT8_TEST
#include "hmx_i8.hpp"
#endif
static int compute(Context *c, unsigned op, unsigned bytes) {
#ifdef GHOST_INT8_TEST
  if (op == 30)
    return int8_tile(c, bytes);
#endif
  if (op == 26)
    return concurrency(c);
  if (op == 15)
    return metrics(c);
  if (op == 16) {
    auto out = (unsigned *)c->base;
    out[0] = sizeof(void *) * 8;
    out[1] = c->count;
    for (unsigned i = 0; i < c->count; i++) {
      auto p = c->banks[i];
      auto end = p + c->sizes[i] - 4;
      invalidate(p, 32);
      invalidate(end - 28, 32);
      out[2 + 2 * i] = *(unsigned *)p;
      out[3 + 2 * i] = *(unsigned *)end;
    }
    return 0;
  }
  if (op == 12)
    return kv_probe(c, bytes);
  if (op == 14)
    return kv_stress(c);
  if (op == 11)
    return tile_probe(c, bytes);
  if (op >= 3)
    return graph(c, op);
  if (op == 2)
    return hmx_test(c, bytes);
  if (op == 1)
    return expert_test(c, bytes);
  if (op == 0) {
    auto x = (HVX_Vector *)c->base;
    x[0] = Q6_Vw_vadd_VwVw(x[0], Q6_V_vsplat_R(1));
    return 0;
  }
  return AEE_EBADPARM;
}
#ifdef GHOST_QUEUE
#include "queue_transport.h"
#include "mailbox.h"
#endif
extern "C" AEEResult ghosthtp_execute(remote_handle64 h, uint32 op,
                                      uint32 bytes, uint32 *us) {
  auto c = ctx(h);
  if (!c->base || !c->id || bytes < 128 || bytes > c->bytes)
    return AEE_EBADPARM;
#ifdef GHOST_QUEUE
  if (op == MailRun) { *us = 0; return serve_mail(h,c->base); }
  if (op == QueueRun) {
    *us = 0;
    return serve_queue(h, c->base);
  }
#endif
  for (unsigned i = 0; i < bytes; i += 32)
    asm volatile("dcinva(%0)" ::"r"(c->base + i) : "memory");
  auto t = HAP_perf_get_time_us();
  if (op >= 2 && HAP_compute_res_hmx_lock(c->id))
    return AEE_EFAILED;
  int rc = compute(c, op, bytes);
  if (op >= 2)
    HAP_compute_res_hmx_unlock(c->id);
  *us = HAP_perf_get_time_us() - t;
  for (unsigned i = 0; i < (op == 7 ? 4096 + V * 4 : (op ? 16384 : 128));
       i += 32)
    asm volatile("dccleana(%0)" ::"r"(c->base + i) : "memory");
  asm volatile("barrier" ::: "memory");
  return rc;
}
