// MSM PRIME allocation adapted from the Dory X2 port. One arena and optional
// read-only weight banks.
#include "ghosthtp.h"
#include "remote.h"
#include <fcntl.h>
#include <libdrm/msm_drm.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
static int fd = -1, mapped;
static remote_handle64 h;
static size_t size;
static void *buf;
struct Bank {
  int fd;
  void *ptr;
  uint32_t bytes;
};
static struct Bank banks[48];
static unsigned nb;
#ifdef GHOST_QUEUE
#include "queue_transport.h"
#include "mailbox.h"
#endif
void shutdown_htp(void) {
#ifdef GHOST_QUEUE
  stop_queue();
  stop_mail();
#endif
  if (h)
    ghosthtp_close(h);
  while (nb) {
    struct Bank b = banks[--nb];
    fastrpc_munmap(CDSP_DOMAIN_ID, b.fd, b.ptr, b.bytes);
    munmap(b.ptr, b.bytes);
    close(b.fd);
  }
  if (mapped)
    fastrpc_munmap(CDSP_DOMAIN_ID, fd, buf, size);
  if (buf && buf != MAP_FAILED)
    munmap(buf, size);
  if (fd >= 0)
    close(fd);
  fd = -1;
  buf = NULL;
  mapped = 0;
  h = 0;
}
#define CHECK(fn)                                                              \
  do {                                                                         \
    int rc = (fn);                                                             \
    if (rc) {                                                                  \
      fprintf(stderr, "%s failed %x\n", #fn, rc);                              \
      goto fail;                                                               \
    }                                                                          \
  } while (0)
static void *allocate_bank(uint32_t bytes, int *out) {
  int dev = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
  if (dev < 0)
    return NULL;
  char name[32] = {0};
  struct drm_version ver = {.name = name, .name_len = 31};
  CHECK(ioctl(dev, DRM_IOCTL_VERSION, &ver));
  if (strcmp(name, "msm"))
    goto fail;
  struct drm_msm_gem_new req = {.size = bytes, .flags = MSM_BO_WC};
  CHECK(ioctl(dev, DRM_IOCTL_MSM_GEM_NEW, &req));
  struct drm_prime_handle exp = {.handle = req.handle,
                                 .flags = DRM_CLOEXEC | DRM_RDWR};
  CHECK(ioctl(dev, DRM_IOCTL_PRIME_HANDLE_TO_FD, &exp));
  *out = exp.fd;
  close(dev);
  dev = -1;
  void *ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, *out, 0);
  if (ptr != MAP_FAILED)
    return ptr;
  close(*out);
  *out = -1;
fail:
  if (dev >= 0)
    close(dev);
  return NULL;
}
void *attach_htp(uint32_t bytes) {
  if (!h || nb >= 48 || bytes < 4096 || bytes % 4096)
    return NULL;
  int f = -1;
  void *p = allocate_bank(bytes, &f);
  if (!p)
    return NULL;
  if (!fastrpc_mmap(CDSP_DOMAIN_ID, f, p, 0, bytes, FASTRPC_MAP_FD_DELAYED)) {
    uint32_t index;
    if (!ghosthtp_attach(h, f, bytes, &index) && index == nb) {
      banks[nb++] = (struct Bank){f, p, bytes};
      return p;
    }
    fastrpc_munmap(CDSP_DOMAIN_ID, f, p, bytes);
  }
  munmap(p, bytes);
  close(f);
  return NULL;
}
void *start_htp(uint32_t bytes, uint32_t *vtcm) {
  if (buf)
    return NULL;
  size = bytes;
  buf = allocate_bank(bytes, &fd);
  if (!buf)
    return NULL;
  struct remote_rpc_control_unsigned_module um = {.domain = CDSP_DOMAIN_ID,
                                                  .enable = 1};
  CHECK(remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um));
  struct remote_rpc_thread_params th = {
      .domain = CDSP_DOMAIN_ID, .prio = -1, .stack_size = 1024 * 1024};
  CHECK(remote_session_control(FASTRPC_THREAD_PARAMS, &th, sizeof th));
  CHECK(ghosthtp_open(ghosthtp_URI "&_dom=cdsp", &h));
  CHECK(fastrpc_mmap(CDSP_DOMAIN_ID, fd, buf, 0, size, FASTRPC_MAP_FD_DELAYED));
  mapped = 1;
  CHECK(ghosthtp_bind(h, fd, bytes, vtcm));
  return buf;
fail:
  shutdown_htp();
  return NULL;
}
int run_htp(uint32_t op, uint32_t bytes, uint32_t *us) {
  if (!h || bytes > size)
    return -1;
  __sync_synchronize();
  int rc;
#ifdef GHOST_QUEUE
  if (mail_active)
    rc = mail_run(op, bytes, us);
  else if (active)
    rc = queued_run(op, bytes, us);
  else
#endif
    rc = ghosthtp_execute(h, op, bytes, us);
  __sync_synchronize();
  return rc;
}
