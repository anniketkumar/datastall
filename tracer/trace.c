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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { OPEN, OPENAT, READ, PREAD, SEEK, CLOSE };
typedef struct {
    uint64_t start, duration;
    int64_t offset, result;
    uint64_t requested;
    uint32_t tid, owner_and_op;
    uint64_t opened_at;
} Event;
_Static_assert(sizeof(Event) == 56, "trace layout");

/* An opener thread and its monotonic timestamp identify one fd lifetime. */
typedef struct { uint64_t time; uint32_t tid; } OpenId;
static __thread struct { unsigned n; char bytes[16384]; } buf;
static __thread int inside;
static pthread_key_t key;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static OpenId ids[65536];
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
        struct stat st;
        if (logfd >= 0 && fstat(logfd,&st) == 0 && st.st_size == 0)
            syscall(SYS_write,logfd,"DSIOv2\0",8);
    }
    size_t left = buf.n;
    char *p = buf.bytes;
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
static void record(int op, OpenId id, const char *path, int64_t offset,
                   uint64_t requested, int64_t result, uint64_t start, uint64_t end) {
    if (!id.tid) return;
    Event e = {.start=start,.duration=end-start,.offset=offset,.result=result,
               .requested=requested,.tid=syscall(SYS_gettid),.owner_and_op=(id.tid<<3)|op,
               .opened_at=id.time};
    unsigned size = sizeof(e) + (path ? 256 : 0);
    if (buf.n + size > sizeof(buf.bytes)) flush(NULL);
    memcpy(buf.bytes + buf.n,&e,sizeof(e));
    if (path) {
        char *dest = buf.bytes + buf.n + sizeof(e);
        memset(dest,0,256);
        memcpy(dest,path,strnlen(path,255));
    }
    buf.n += size;
    if (!pthread_getspecific(key)) pthread_setspecific(key,(void*)1);
}
static int opening(int op,int at,const char *p,int flags,mode_t mode) {
    if (!ready || inside) return syscall(SYS_openat,at,p,flags,mode);
    inside = 1;
    uint64_t start = now();
    int fd = real_openat(at,p,flags,mode), saved = errno;
    uint64_t end = now();
    char proc[64], full[4096];
    OpenId id = {0};
    if (fd >= 0) {
        snprintf(proc,sizeof(proc),"/proc/self/fd/%d",fd);
        ssize_t n = readlink(proc,full,sizeof(full)-1);
        if (n >= 0) { full[n] = 0; p = full; }
        if (!prefix || !strncmp(p,prefix,strlen(prefix)))
            id = (OpenId){start,syscall(SYS_gettid)};
        if (fd < 65536) {
            pthread_mutex_lock(&lock);
            ids[fd] = id;
            pthread_mutex_unlock(&lock);
        }
    }
    if (fd < 0 && !prefix) id = (OpenId){start,syscall(SYS_gettid)};
    record(op,id,fd >= 0 ? p : "<open failed>",0,0,fd,start,end);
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

static OpenId lookup(int fd, int remove) {
    if (fd < 0 || fd >= 65536) return (OpenId){0};
    pthread_mutex_lock(&lock);
    OpenId id = ids[fd];
    if (remove) ids[fd] = (OpenId){0};
    pthread_mutex_unlock(&lock);
    return id;
}
static ssize_t reading(int op,int fd,void *p,size_t n,off64_t offset) {
    if (!ready || inside)
        return op == READ ? syscall(SYS_read,fd,p,n) : syscall(SYS_pread64,fd,p,n,offset);
    inside = 1;
    OpenId id = lookup(fd,0);
    int previous = errno;
    if (op == READ && id.tid) offset = syscall(SYS_lseek,fd,0,SEEK_CUR);
    errno = previous;
    uint64_t start = now();
    ssize_t r = op == READ ? real_read(fd,p,n) : real_pread(fd,p,n,offset);
    int saved = errno;
    record(op,id,NULL,offset,n,r,start,now());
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
    OpenId id = lookup(fd,0);
    uint64_t start = now();
    off64_t r = real_seek(fd,off,whence);
    int saved = errno;
    record(SEEK,id,NULL,off,0,r,start,now());
    inside = 0;
    errno = saved;
    return r;
}
extern __typeof(lseek64) lseek __attribute__((alias("lseek64")));
int close(int fd) {
    if (!ready || inside) return syscall(SYS_close,fd);
    inside = 1;
    OpenId id = lookup(fd,1);
    uint64_t start = now();
    int r = real_close(fd), saved = errno;
    record(CLOSE,id,NULL,-1,0,r,start,now());
    inside = 0;
    errno = saved;
    return r;
}
