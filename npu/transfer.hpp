#pragma once
// v81 1D transfer from a host-written immutable tensor to VTCM. Each issuing
// thread owns at most one outstanding descriptor. Both endpoints bypass L2.
struct alignas(128) Transfer {
  uint32_t next, control, src, dst;
  void start(void *to, const void *from, unsigned bytes) {
    next = 0;
    control = (3u << 28) | bytes;
    src = (uintptr_t)from;
    dst = (uintptr_t)to;
    asm volatile("release(%0):at\n dmstart(%0)" ::"r"(this) : "memory");
  }
  void wait() {
    unsigned status;
    asm volatile("%0 = dmwait" : "=r"(status)::"memory");
  }
};
