// One outstanding command per arena. The payload and logits continue to use
// shared memory. Only the operation, byte count and reply travel on the queue.
#pragma once
#ifndef QUEUE_TEST
#include <dspqueue.h>
#endif
struct Packet {
  uint32_t sequence, value, bytes;
};
enum { QueueStop = 0xffffffffu, QueueRun = 27, QueueTimeout = 30000000 };
static int send_packet(dspqueue_t q, const struct Packet *p) {
  return dspqueue_write(q, DSPQUEUE_PACKET_FLAG_MESSAGE, 0, NULL, sizeof(*p),
                        (const uint8_t *)p, QueueTimeout);
}
static int get_packet(dspqueue_t q, struct Packet *p, uint32_t timeout) {
  uint32_t flags, nb, n;
  int rc = dspqueue_read(q, &flags, 0, &nb, NULL, sizeof(*p), &n, (uint8_t *)p,
                         timeout);
  if (rc)
    return rc;
  return nb || n != sizeof(*p) ? -1 : 0;
}
#if defined(__hexagon__) || defined(QUEUE_TEST)
static int serve_queue(remote_handle64 handle, uint8_t *arena) {
  uint64_t id;
  invalidate(arena + 224, 32);
  memcpy(&id, arena + 240, sizeof id);
  dspqueue_t q;
  int rc = dspqueue_import(id, nullptr, nullptr, nullptr, &q);
  if (rc)
    return rc;
  Packet response = {};
  rc = send_packet(q, &response);
  for (unsigned i = 1; !rc; i++) {
    Packet request;
    rc = get_packet(q, &request, QueueTimeout);
    if (rc)
      break;
    if (request.sequence != i || request.value >= QueueRun) {
      if (request.value != QueueStop || request.sequence != i)
        rc = AEE_EBADPARM;
      break;
    }
    uint32_t us = 0;
    int status = ghosthtp_execute(handle, request.value, request.bytes, &us);
    response = {i, (uint32_t)status, us};
    rc = send_packet(q, &response);
  }
  int closed = dspqueue_close(q);
  return rc ? rc : closed;
}
#endif
#ifndef __hexagon__
#include <pthread.h>
static dspqueue_t queue;
static pthread_t listener;
static unsigned sequence;
static int active, failed, listener_rc;
static void *listen_rpc(void *unused) {
  (void)unused;
  uint32_t us;
  __sync_synchronize();
  listener_rc = ghosthtp_execute(h, QueueRun, 4096, &us);
  return NULL;
}
int stop_queue(void) {
  if (!active)
    return 0;
  struct Packet stop = {++sequence, QueueStop, 0};
  int rc = send_packet(queue, &stop);
  pthread_join(listener, NULL);
  active = 0;
  int closed = dspqueue_close(queue);
  return listener_rc ? listener_rc : (rc ? rc : closed);
}
int start_queue(void) {
  if (!h || active || size < 4096)
    return -1;
  int rc = dspqueue_create(CDSP_DOMAIN_ID, 0, 65536, 65536, NULL, NULL, NULL,
                           &queue);
  if (rc)
    return rc;
  uint64_t id;
  rc = dspqueue_export(queue, &id);
  if (!rc) {
    memcpy((uint8_t *)buf + 240, &id, sizeof id);
    rc = pthread_create(&listener, NULL, listen_rpc, NULL);
  }
  if (rc) {
    dspqueue_close(queue);
    return rc;
  }
  active = 1;
  failed = sequence = 0;
  struct Packet reply;
  rc = get_packet(queue, &reply, 5000000);
  if (rc || reply.sequence || reply.value) {
    int status = stop_queue();
    if (status)
      return status;
    return rc ? rc : -1;
  }
  return 0;
}
static int queued_run(uint32_t op, uint32_t bytes, uint32_t *us) {
  if (failed || op >= QueueRun)
    return -1;
  struct Packet request = {++sequence, op, bytes}, response;
  int rc = send_packet(queue, &request);
  if (!rc)
    rc = get_packet(queue, &response, QueueTimeout);
  if (rc || response.sequence != sequence) {
    failed = 1;
    return rc ? rc : -1;
  }
  *us = response.bytes;
  return (int32_t)response.value;
}
#endif
