#pragma once
#include <qurt.h>
// One fixed HVX team per session. Park workers between routed projections.
struct Pool {
  static constexpr int N = 6;
  using Job = void (*)(void *, int);
  struct Worker {
    qurt_thread_t tid;
    qurt_sem_t start, done;
    uint8_t *stack;
    Job job;
    void *arg;
    int index;
  } workers[N];
  int live;
  static void entry(void *ptr) {
    auto &w = *(Worker *)ptr;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (;;) {
      qurt_sem_down(&w.start);
      if (!w.job)
        break;
      w.job(w.arg, w.index);
      qurt_sem_up(&w.done);
    }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
  }
  bool create() {
    for (int i = 0; i < N; i++) {
      auto &w = workers[i];
      w.index = i;
      w.stack = (uint8_t *)malloc(32768);
      if (!w.stack)
        return false;
      qurt_sem_init_val(&w.start, 0);
      qurt_sem_init_val(&w.done, 0);
      qurt_thread_attr_t a;
      qurt_thread_attr_init(&a);
      qurt_thread_attr_set_name(&a, "ghost-hvx");
      qurt_thread_attr_set_priority(&a, 120);
      qurt_thread_attr_set_stack_addr(&a, w.stack);
      qurt_thread_attr_set_stack_size(&a, 32768);
      if (qurt_thread_create(&w.tid, &a, entry, &w) != QURT_EOK) {
        qurt_sem_destroy(&w.start);
        qurt_sem_destroy(&w.done);
        free(w.stack);
        return false;
      }
      live++;
    }
    return true;
  }
  void dispatch(Job fn, void *arg) {
    for (auto &w : workers) {
      w.arg = arg;
      w.job = fn;
      qurt_sem_up(&w.start);
    }
  }
  void wait() {
    for (auto &w : workers)
      qurt_sem_down(&w.done);
  }
  void run(Job fn, void *arg) {
    dispatch(fn, arg);
    wait();
  }
  void stop() {
    while (live) {
      auto &w = workers[--live];
      w.job = nullptr;
      qurt_sem_up(&w.start);
      int status;
      qurt_thread_join(w.tid, &status);
      qurt_sem_destroy(&w.start);
      qurt_sem_destroy(&w.done);
      free(w.stack);
    }
  }
};
