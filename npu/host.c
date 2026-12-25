// MSM PRIME allocation adapted from the Dory X2 port. One mapping per session.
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
void shutdown_htp(void) {
  if (h)
    ghosthtp_close(h);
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
void *start_htp(uint32_t bytes, uint32_t *vtcm) {
  if (buf)
    return NULL;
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
  fd = exp.fd;
  close(dev);
  dev = -1;
  size = bytes;
  buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (buf == MAP_FAILED)
    goto fail;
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
  if (dev >= 0)
    close(dev);
  shutdown_htp();
  return NULL;
}
int run_htp(uint32_t op, uint32_t bytes, uint32_t *us) {
  if (!h || bytes > size)
    return -1;
  __sync_synchronize();
  int rc = ghosthtp_execute(h, op, bytes, us);
  __sync_synchronize();
  return rc;
}
