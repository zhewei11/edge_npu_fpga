/* SPDX-License-Identifier: Apache-2.0
 * os.h and the hooks of the NPU driver (sw/npu_cop.h) for a Linux process, on top of /dev/npu0 (npu_cop_drv.c).
 * As process 1 it is also the init of a system that contains nothing else. Settings are environment variables; on the kernel's command line they
 * reach process 1:  NPU_DEV=/dev/npu0  NPU_POOL_MB=64  NPU_POLL_US=0: how long the driver looks for the end before it sleeps
 *   NPU_CPU=n: this program and the NPU's interrupt on this processor only, other work on the others   NPU_RT=1: the models have real-time priority too
 *   LOADS=n: processes that os_load() starts */
#define _GNU_SOURCE
#include "../app/os.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "npu_cop.h"
#include "npu_cop_uapi.h"

extern char __start_npu_dma[], __stop_npu_dma[];      /* whole pages: npu_dma.ld */
static struct { char *p; size_t bytes, used; } pool;
static struct npu_cop_info info;
static int fd = -1;
static uint32_t poll_us;
uint64_t os_run_ns, os_cache_ns;
uint32_t os_npu_mhz = 100, os_npu_timeout_ms = 1000;

static void die(const char *what) { perror(what); exit(1); }
static int setting(const char *name, int otherwise) { const char *v = getenv(name); return v ? atoi(v) : otherwise; }

/* ---------------------------------------------------------------- NPU */
static void *buffer(size_t bytes, void *at) {         /* the next region, mapped anywhere or at a fixed place */
  struct npu_cop_buffer b = {.bytes = bytes};
  if (ioctl(fd, NPU_COP_ALLOC, &b)) die("NPU_COP_ALLOC");
  void *p = mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | (at ? MAP_FIXED : 0), fd, (off_t)b.offset);
  if (p == MAP_FAILED) die("mmap");
  return p;
}
static void npu_open(void) {
  const char *dev = getenv("NPU_DEV");
  const size_t n = (size_t)(__stop_npu_dma - __start_npu_dma);
  if ((fd = open(dev ? dev : "/dev/npu0", O_RDWR | O_CLOEXEC)) < 0) die("/dev/npu0");
  if (ioctl(fd, NPU_COP_INFO, &info)) die("NPU_COP_INFO");
  if (info.clock_hz) os_npu_mhz = info.clock_hz / 1000000;
  /* The driver's static data that the NPU reads: DMA memory takes the place of these pages. */
  void *copy = malloc(n);
  if (!copy) die("malloc");
  memcpy(copy, __start_npu_dma, n);
  buffer(n, __start_npu_dma);                         /* region 0 */
  memcpy(__start_npu_dma, copy, n), free(copy);
  pool.bytes = (size_t)setting("NPU_POOL_MB", 64) << 20;
  pool.p = buffer(pool.bytes, NULL);                  /* region 1 */
  poll_us = (uint32_t)setting("NPU_POLL_US", 0);
}
uint32_t cop_read(uint32_t reg) {
  struct npu_cop_reg r = {reg, 0};
  switch (reg) {
    case COP_ID: return info.id;
    case COP_CONFIG: return info.config;
    case COP_CONFIG2: return info.config2;
    case COP_VERSION: return info.version;
  }
  return ioctl(fd, NPU_COP_READ, &r) ? 0 : r.value;
}
int cop_map(const void *p, uint32_t *region, uint64_t *offset) {
  const char *c = (const char *)p;
  if (c >= pool.p && c < pool.p + pool.bytes) return *region = 1, *offset = (uint64_t)(c - pool.p), 0;
  if (c >= __start_npu_dma && c < __stop_npu_dma) return *region = 0, *offset = (uint64_t)(c - __start_npu_dma), 0;
  return -1;
}
int cop_run(const uint64_t *list, uint32_t words, uint32_t *cycles) {
  const uint64_t t0 = os_ns();
  struct npu_cop_run r = {.words = words, .timeout_us = os_npu_timeout_ms * 1000, .poll_us = poll_us};
  *cycles = 0;
  if (cop_map(list, &r.region, (uint64_t *)&r.offset)) return -1;
  if (ioctl(fd, NPU_COP_RUN, &r)) return -1;          /* the kernel has made it idle again, or it is broken */
  *cycles = r.cycles, os_run_ns += os_ns() - t0;
  return r.error ? -1 : 0;
}
void *os_npu_memory(size_t bytes) {
  bytes = (bytes + 63) & ~(size_t)63;
  if (bytes > pool.bytes - pool.used) return NULL;
  void *p = pool.p + pool.used;
  return pool.used += bytes, p;
}
size_t os_npu_memory_mark(size_t back_to) {
  if (back_to) pool.used = back_to == ~(size_t)0 ? 0 : back_to;
  return pool.used;
}

/* ---------------------------------------------------------------- time, tasks */
uint64_t os_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
struct periodic { uint32_t period; int (*job)(void *, uint32_t, uint32_t); void *arg; };
static void *periodic(void *v) {
  const struct periodic *p = v;
  uint64_t next = os_ns() + 2000000;
  volatile char stack[32768];                          /* its pages must exist before it matters */
  for (size_t i = 0; i < sizeof stack; i += 1024) stack[i] = 0;
  for (uint32_t k = 0;; k++, next += p->period) {
    const struct timespec t = {(time_t)(next / 1000000000u), (long)(next % 1000000000u)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, NULL) == EINTR) { }
    if (!p->job(p->arg, k, (uint32_t)(os_ns() - next))) return NULL;
  }
}
int os_periodic(uint32_t period_ns, int (*job)(void *, uint32_t, uint32_t), void *arg) {
  struct periodic p = {period_ns, job, arg};
  const struct sched_param s = {.sched_priority = 80};
  pthread_attr_t a;
  pthread_t t;
  pthread_attr_init(&a), pthread_attr_setinheritsched(&a, PTHREAD_EXPLICIT_SCHED), pthread_attr_setschedpolicy(&a, SCHED_FIFO), pthread_attr_setschedparam(&a, &s);
  pthread_attr_setstacksize(&a, 262144);
  if (pthread_create(&t, &a, periodic, &p)) return -1;
  return pthread_join(t, NULL);
}

static void processors(int cpu, int this_one) {        /* run on this processor only, or on all others */
  cpu_set_t s;
  CPU_ZERO(&s);
  for (int i = 0; i < 64; i++) if ((i == cpu) == this_one) CPU_SET(i, &s);
  if (sched_setaffinity(0, sizeof s, &s)) perror("NPU_CPU");
}

static void interrupt_to(int cpu) {                    /* the NPU's interrupts go to this processor */
  char line[256], name[64];
  FILE *const f = fopen("/proc/interrupts", "r");
  while (f && fgets(line, sizeof line, f)) if (strstr(line, "npu")) {
    snprintf(name, sizeof name, "/proc/irq/%d/smp_affinity_list", atoi(line));
    FILE *const g = fopen(name, "w");
    if (!g || fprintf(g, "%d", cpu) < 0 || fclose(g)) perror(name);
  }
  if (f) fclose(f);
}

/* Other programs: one copies memory, one starts processes, a pair talks through pipes, one writes files. */
static void work(int kind) {
  if (getenv("NPU_CPU")) processors(setting("NPU_CPU", 0), 0);
  if (kind == 0) {
    char *p = malloc(8 << 20);
    for (;;) memcpy(p, p + (4 << 20), 4 << 20), memmove(p + 64, p, 4 << 20);
  }
  if (kind == 1) for (;;) {
    const pid_t c = fork();
    if (!c) { char *p = mmap(NULL, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); memset(p, 1, 1 << 20), _exit(0); }
    waitpid(c, NULL, 0);
  }
  if (kind == 2) {
    int a[2], b[2];
    char c = 0;
    if (pipe(a) || pipe(b)) _exit(1);
    if (!fork()) for (;;) if (read(a[0], &c, 1) != 1 || write(b[1], &c, 1) != 1) _exit(0);
    for (;;) if (write(a[1], &c, 1) != 1 || read(b[0], &c, 1) != 1) _exit(0);
  }
  static char block[65536];
  char name[32];
  snprintf(name, sizeof name, "/tmp/load%d", (int)getpid());
  for (;;) {
    const int f = open(name, O_RDWR | O_CREAT | O_TRUNC, 0600);
    for (int i = 0; i < 64; i++) if (write(f, block, sizeof block) < 0) break;
    lseek(f, 0, SEEK_SET);
    while (read(f, block, sizeof block) > 0) { }
    close(f), unlink(name);
  }
}
void os_load(int on) {
  static pid_t group;
  if (on && !group) {
    const int n = setting("LOADS", 4);
    for (int i = 0; i < n; i++) {
      const pid_t p = fork();
      if (!p) { const struct sched_param s = {0}; setpgid(0, group); sched_setscheduler(0, SCHED_OTHER, &s); work(i % 4); }
      if (!group) group = p;
      setpgid(p, group);
    }
    usleep(20000);
  } else if (!on && group) {
    kill(-group, SIGKILL);
    while (waitpid(-1, NULL, WNOHANG) > 0) { }
    usleep(50000);
    group = 0;
  }
}

/* ---------------------------------------------------------------- program */
static const char *package = "/npu.pack";
const void *os_package(size_t *bytes) {
  struct stat s;
  const int f = open(package, O_RDONLY | O_CLOEXEC);
  if (f < 0 || fstat(f, &s)) return NULL;
  void *p = mmap(NULL, *bytes = (size_t)s.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, f, 0);
  close(f);
  return p == MAP_FAILED ? NULL : p;
}
int os_package_reachable(void) { return 0; }
void os_out(const char *text) { fputs(text, stdout), fflush(stdout); }
const char *os_name(void) {
  static char s[200];
  struct utsname u;
  uname(&u);
  snprintf(s, sizeof s, "Linux %s %s, NPU buffers %s, poll %u us", u.release, u.version, info.coherent ? "cached" : "uncached", poll_us);
  return s;
}
static void print_file(const char *name, const char *start) {       /* the lines that begin with start */
  char line[256];
  FILE *f = fopen(name, "r");
  while (f && fgets(line, sizeof line, f)) if (!strncmp(line, start, strlen(start))) fputs(line, stdout);
  if (f) fclose(f);
}
int main(int argc, char **argv) {
  const int init = getpid() == 1;
  if (init) {
    mkdir("/dev", 0755), mkdir("/proc", 0755), mkdir("/sys", 0755), mkdir("/tmp", 0777);
    mount("dev", "/dev", "devtmpfs", 0, NULL), mount("proc", "/proc", "proc", 0, NULL), mount("sys", "/sys", "sysfs", 0, NULL), mount("tmp", "/tmp", "tmpfs", 0, NULL);
    const int c = open("/dev/console", O_RDWR);
    if (c >= 0) dup2(c, 0), dup2(c, 1), dup2(c, 2);
    printf("boot: %u ms from the start of the kernel to the first program\n", (unsigned)(os_ns() / 1000000));
    const char *const module[] = {"/npu_cop_drv.ko", "/r5_link_drv.ko"};              /* the second one if there is a firmware on the Cortex-R5 */
    for (int i = 0; i < 2; i++) {
      const int m = open(module[i], O_RDONLY | O_CLOEXEC);
      if (m >= 0 && syscall(SYS_finit_module, m, "", 0)) perror(module[i]);
      if (m >= 0) close(m);
    }
  } else if (argc > 1) package = argv[1];
  if (getenv("NPU_CPU")) processors(setting("NPU_CPU", 0), 1);
  if (setting("NPU_RT", 0)) { const struct sched_param s = {.sched_priority = 50}; if (sched_setscheduler(0, SCHED_FIFO, &s)) perror("NPU_RT"); }
  npu_open();
  if (getenv("NPU_CPU")) interrupt_to(setting("NPU_CPU", 0));
  if (mlockall(MCL_CURRENT | MCL_FUTURE)) perror("mlockall");
  printf("ready %u ms after the start of the kernel\n", (unsigned)(os_ns() / 1000000));
  print_file("/proc/meminfo", "Mem"), print_file("/proc/meminfo", "Slab"), print_file("/proc/self/status", "VmRSS");
  app_run();
  print_file("/proc/interrupts", " ");
  fflush(stdout);
  if (init) sync(), reboot(RB_POWER_OFF);
  return 0;
}
