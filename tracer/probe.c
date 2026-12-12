#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static char *path;
static int loops;
static void *probe(void *unused) {
    (void)unused;
    for (int i=0; i<loops; i++) {
        int f = i % 2 ? open(path,O_RDONLY) : openat(AT_FDCWD,path,O_RDONLY);
        char data[64];
        if (f < 0 || read(f,data,64)!=64 || pread64(f,data,32,8)!=32 ||
            lseek(f,5,SEEK_SET)!=5 || close(f)) abort();
    }
    return NULL;
}
int main(int argc,char **argv) {
    if (argc != 3) return 2;
    path = argv[1];
    loops = atoi(argv[2]);
    probe(NULL);
    int pid = fork();
    if (!pid) { probe(NULL); _exit(0); }
    int status;
    if (pid < 0 || waitpid(pid,&status,0)<0 || status) return 1;
    pthread_t thread;
    if (pthread_create(&thread,NULL,probe,NULL)) return 1;
    return pthread_join(thread,NULL);
}
