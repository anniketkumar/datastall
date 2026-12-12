/* Linux/glibc, 64-bit little endian. See analysis/trace.py for wire layout. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { OPEN, OPENAT, READ, PREAD, SEEK, CLOSE };
typedef struct {
    uint64_t start, duration;
    int64_t offset, result;
    uint64_t requested;
    int32_t pid, tid, op, fd;
    char path[256];
} Event;
_Static_assert(sizeof(Event) == 312, "trace layout");

static __thread struct { unsigned n; Event events[32]; } buf;
static __thread int inside;
static pthread_key_t key;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static char *paths[65536];
static const char *dir, *prefix;
static int logfd = -1, ready;
static int (*real_openat)(int,const char*,int,...);
static ssize_t (*real_read)(int,void*,size_t);
static ssize_t (*real_pread)(int,void*,size_t,off64_t);
static off64_t (*real_seek)(int,off64_t,int);
static int (*real_close)(int);

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static void flush(void *unused) {
    (void)unused;
    if (!buf.n) return;
    pthread_mutex_lock(&lock);
    if (logfd < 0) {
        char name[4096];
        snprintf(name, sizeof(name), "%s/%d.bin", dir, getpid());
        logfd = syscall(SYS_openat, AT_FDCWD, name, O_WRONLY|O_APPEND|O_CREAT|O_CLOEXEC, 0600);
    }
    size_t left = buf.n * sizeof(Event);
    char *p = (char *)buf.events;
    while (logfd >= 0 && left) {
        ssize_t n = syscall(SYS_write, logfd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        left -= n;
        p += n;
    }
    buf.n = 0;
    pthread_mutex_unlock(&lock);
}
static void before_fork(void) { flush(NULL); pthread_mutex_lock(&lock); }
static void unlock(void) { pthread_mutex_unlock(&lock); }
static void child(void) {
    if (logfd >= 0) syscall(SYS_close, logfd);
    logfd = -1;
    unlock();
}
__attribute__((constructor)) static void init(void) {
    inside = 1;
    dir = getenv("DATASTALL_TRACE");
    prefix = getenv("DATASTALL_PREFIX");
    real_openat = dlsym(RTLD_NEXT,"openat64");
    real_read = dlsym(RTLD_NEXT,"read");
    real_pread = dlsym(RTLD_NEXT,"pread64");
    real_seek = dlsym(RTLD_NEXT,"lseek64");
    real_close = dlsym(RTLD_NEXT,"close");
    pthread_key_create(&key, flush);
    pthread_atfork(before_fork, unlock, child);
    ready = dir && *dir;
    inside = 0;
}
__attribute__((destructor)) static void finish(void) { flush(NULL); }
void _exit(int status) {
    if (ready && !inside) flush(NULL);
    syscall(SYS_exit_group,status);
    __builtin_unreachable();
}
void _Exit(int status) __attribute__((alias("_exit")));
static void record(int op, int fd, const char *path, int64_t offset,
                   uint64_t requested, int64_t result, uint64_t start, uint64_t end) {
    if (!path || (prefix && strncmp(path, prefix, strlen(prefix)))) return;
    Event *e = &buf.events[buf.n++];
    *e = (Event){.start=start,.duration=end-start,.offset=offset,.result=result,
                 .requested=requested,.pid=getpid(),.tid=syscall(SYS_gettid),.op=op,.fd=fd};
    snprintf(e->path,sizeof(e->path),"%s",path);
    if (buf.n == 32) flush(NULL);
    else if (!pthread_getspecific(key)) pthread_setspecific(key,(void*)1);
}
static int opening(int op,int at,const char *p,int flags,mode_t mode) {
    if (!ready || inside) return syscall(SYS_openat,at,p,flags,mode);
    inside = 1;
    uint64_t start = now();
    int fd = real_openat(at,p,flags,mode), saved = errno;
    uint64_t end = now();
    char proc[64], full[4096];
    if (fd >= 0) {
        snprintf(proc,sizeof(proc),"/proc/self/fd/%d",fd);
        ssize_t n = readlink(proc,full,sizeof(full)-1);
        if (n >= 0) { full[n] = 0; p = full; }
        if (fd < 65536) {
            pthread_mutex_lock(&lock);
            free(paths[fd]);
            paths[fd] = strdup(p);
            pthread_mutex_unlock(&lock);
        }
    }
    record(op,fd,fd >= 0 ? p : "<open failed>",0,0,fd,start,end);
    inside = 0;
    errno = saved;
    return fd;
}
#define MODE_ARG(flags) \
    mode_t m = 0; \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) { \
        va_list ap; va_start(ap,flags); m = va_arg(ap,int); va_end(ap); \
    }
int open(const char *p,int flags,...) { MODE_ARG(flags); return opening(OPEN,AT_FDCWD,p,flags,m); }
int openat(int at,const char *p,int flags,...) { MODE_ARG(flags); return opening(OPENAT,at,p,flags,m); }
extern __typeof(open) open64 __attribute__((alias("open")));
extern __typeof(openat) openat64 __attribute__((alias("openat")));

static int lookup(int fd, char out[256], int remove) {
    if (fd < 0 || fd >= 65536) return 0;
    pthread_mutex_lock(&lock);
    int found = paths[fd] != NULL;
    if (found) {
        snprintf(out,256,"%s",paths[fd]);
        if (remove) { free(paths[fd]); paths[fd] = NULL; }
    }
    pthread_mutex_unlock(&lock);
    return found;
}
static ssize_t reading(int op,int fd,void *p,size_t n,off64_t offset) {
    if (!ready || inside)
        return op == READ ? syscall(SYS_read,fd,p,n) : syscall(SYS_pread64,fd,p,n,offset);
    inside = 1;
    char path[256];
    int found = lookup(fd,path,0);
    int previous = errno;
    if (op == READ && found) offset = syscall(SYS_lseek,fd,0,SEEK_CUR);
    errno = previous;
    uint64_t start = now();
    ssize_t r = op == READ ? real_read(fd,p,n) : real_pread(fd,p,n,offset);
    int saved = errno;
    if (found) record(op,fd,path,offset,n,r,start,now());
    inside = 0;
    errno = saved;
    return r;
}
ssize_t read(int fd,void *p,size_t n) { return reading(READ,fd,p,n,-1); }
ssize_t pread64(int fd,void *p,size_t n,off64_t off) { return reading(PREAD,fd,p,n,off); }
extern __typeof(pread64) pread __attribute__((alias("pread64")));
off64_t lseek64(int fd,off64_t off,int whence) {
    if (!ready || inside) return syscall(SYS_lseek,fd,off,whence);
    inside = 1;
    char path[256];
    int found = lookup(fd,path,0);
    uint64_t start = now();
    off64_t r = real_seek(fd,off,whence);
    int saved = errno;
    if (found) record(SEEK,fd,path,off,0,r,start,now());
    inside = 0;
    errno = saved;
    return r;
}
extern __typeof(lseek64) lseek __attribute__((alias("lseek64")));
int close(int fd) {
    if (!ready || inside) return syscall(SYS_close,fd);
    inside = 1;
    char path[256];
    int found = lookup(fd,path,1);
    uint64_t start = now();
    int r = real_close(fd), saved = errno;
    if (found) record(CLOSE,fd,path,-1,0,r,start,now());
    inside = 0;
    errno = saved;
    return r;
}
