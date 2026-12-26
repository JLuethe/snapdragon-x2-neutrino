// Single outstanding command. Separate request and response cache lines live
// after the vocabulary logits and before the first staging area.
#pragma once
enum { MailRun = 34, MailOffset = 896 * 1024, MailReady = 0xffffffffu };
struct Mail {
  uint32_t seq, op, bytes;
};
#ifdef __hexagon__
static int serve_mail(remote_handle64 handle, uint8_t *base) {
  auto in = (volatile Mail *)(base + MailOffset);
  auto out = (volatile Mail *)(base + MailOffset + 128);
  uint32_t seq = 0, status = 0, us = 0;
  for (;;) {
    out->op = status;
    out->bytes = us;
    out->seq = seq ? seq : MailReady;
    asm volatile("dccleana(%0)\n barrier" ::"r"(out) : "memory");
    uint64_t start = HAP_perf_get_time_us();
    ++seq;
    for (unsigned polls = 0;; polls++) {
      asm volatile("dcinva(%0)" ::"r"(in) : "memory");
      if (in->seq == seq)
        break;
      if (!(polls & 1023) && HAP_perf_get_time_us() - start > 30000000)
        return AEE_EEXPIRED;
    }
    unsigned op = in->op;
    if (op == QueueStop)
      return 0;
    if (op >= QueueRun)
      return AEE_EBADPARM;
    status = ghosthtp_execute(handle, op, in->bytes, &us);
  }
}
#else
#include <time.h>
static int mail_active;
static unsigned mail_seq;
static pthread_t mail_thread;
static int mail_rc;
static void *listen_mail(void *unused) {
  (void)unused;
  uint32_t us;
  mail_rc = ghosthtp_execute(h, MailRun, 4096, &us);
  return NULL;
}
static int wait_mail(unsigned expected, unsigned *us) {
  volatile struct Mail *reply =
      (volatile struct Mail *)((uint8_t *)buf + MailOffset + 128);
  struct timespec start, now;
  clock_gettime(CLOCK_MONOTONIC, &start);
  while (reply->seq != expected) {
    usleep(40);
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (now.tv_sec - start.tv_sec > (expected == MailReady ? 5 : 120))
      return -1;
  }
  __sync_synchronize();
  *us = reply->bytes;
  return (int32_t)reply->op;
}
static int mail_run(uint32_t op, uint32_t bytes, uint32_t *us) {
  volatile struct Mail *in =
      (volatile struct Mail *)((uint8_t *)buf + MailOffset);
  if (!mail_active || (op >= QueueRun && op != QueueStop))
    return -1;
  in->op = op;
  in->bytes = bytes;
  __sync_synchronize();
  in->seq = ++mail_seq;
  __sync_synchronize();
  return op == QueueStop ? 0 : wait_mail(mail_seq, us);
}
int stop_mail(void) {
  if (!mail_active)
    return 0;
  unsigned us;
  mail_run(QueueStop, 0, &us);
  pthread_join(mail_thread, NULL);
  mail_active = 0;
  return mail_rc;
}
int start_mail(void) {
  if (!h || active || mail_active || size < MailOffset + 256)
    return -1;
  memset((uint8_t *)buf + MailOffset, 0, 256);
  __sync_synchronize();
  mail_seq = 0;
  int rc = pthread_create(&mail_thread, NULL, listen_mail, NULL);
  if (rc)
    return rc;
  mail_active = 1;
  unsigned us;
  rc = wait_mail(MailReady, &us);
  if (rc)
    stop_mail();
  return rc;
}
#endif
