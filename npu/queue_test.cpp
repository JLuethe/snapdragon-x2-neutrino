// Exercise both endpoints over a local packet socket without an SDK or CDSP.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using dspqueue_t = int;
using remote_handle64 = uint64_t;
constexpr int DSPQUEUE_PACKET_FLAG_MESSAGE = 1;
constexpr int CDSP_DOMAIN_ID = 3, AEE_EBADPARM = 42;
static uint8_t buf[4096];
static size_t size = sizeof buf;
static remote_handle64 h = 1;
static int sockets[2];
static void invalidate(uint8_t *, unsigned) {}
static int dspqueue_create(int, int, int, int, void *, void *, void *, int *q) {
  int rc = socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets);
  *q = sockets[0];
  return rc;
}
static int dspqueue_export(int, uint64_t *id) {
  *id = sockets[1];
  return 0;
}
static int dspqueue_import(uint64_t id, void *, void *, void *, int *q) {
  *q = id;
  return 0;
}
static int dspqueue_close(int q) { return close(q); }
static int dspqueue_write(int q, int, int, void *, unsigned n, const uint8_t *p,
                          unsigned) {
  return send(q, p, n, MSG_NOSIGNAL) == n ? 0 : -1;
}
static int dspqueue_read(int q, unsigned *, int, unsigned *nb, void *,
                         unsigned len, unsigned *n, uint8_t *p, unsigned) {
  pollfd fd{q, POLLIN, 0};
  if (poll(&fd, 1, 1000) != 1)
    return -1;
  *nb = 0;
  *n = recv(q, p, len, 0);
  return 0;
}
static int ghosthtp_execute(uint64_t, unsigned, unsigned, unsigned *);
#define QUEUE_TEST
#include "queue_transport.h"
static int ghosthtp_execute(uint64_t handle, unsigned op, unsigned count,
                            unsigned *us) {
  if (op == QueueRun)
    return serve_queue(handle, buf);
  *us = count + op;
  return op == 6 ? -2 : 0;
}
int main() {
  for (int trial = 0; trial < 3; trial++) {
    assert(start_queue() == 0);
    assert(start_queue() != 0);
    unsigned us;
    for (unsigned j = 0; j < 500; j++) {
      unsigned op = j % QueueRun;
      assert(queued_run(op, j, &us) == (op == 6 ? -2 : 0));
      assert(us == j + op);
    }
    assert(queued_run(QueueRun, 0, &us) != 0);
    assert(stop_queue() == 0);
    assert(stop_queue() == 0);
  }
}
