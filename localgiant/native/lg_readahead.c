/* lg_readahead: stop llama.cpp from doubling the read-ahead of a GGUF file (no root needed).
 *
 * llama.cpp calls posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL) on the model before mmap.
 * On Linux that doubles the file's read-ahead window, and every page fault on the mapping
 * then reads that window around the faulting page. For a MoE model bigger than RAM the
 * access pattern is random (the router picks experts), so most of that window is experts
 * nobody asked for, and it pushes useful pages out of the page cache.
 *
 * Loaded with LD_PRELOAD, this library turns that one call into:
 *   LG_FADVISE=normal  (default) keep the drive's read-ahead as is (no doubling)
 *   LG_FADVISE=random  POSIX_FADV_RANDOM (the kernel decides; measure before using)
 *   LG_FADVISE=keep    pass through unchanged (for A/B tests)
 * Only for files whose name ends in .gguf; every other call is passed through untouched.
 * Output is unaffected: this changes how pages are read, never what is computed.
 *
 *   cc -O2 -shared -fPIC -o lg_readahead.so lg_readahead.c -ldl
 *   LD_PRELOAD=$PWD/lg_readahead.so llama-server -m model.gguf ...
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*fadvise_fn)(int, off_t, off_t, int);

static int is_gguf(int fd) {
    char link[64], path[PATH_MAX];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, path, sizeof path - 1);
    if (n <= 5) return 0;
    path[n] = 0;
    return strcmp(path + n - 5, ".gguf") == 0;
}

static int rewrite(int fd, int advice) {
    if (advice != POSIX_FADV_SEQUENTIAL || !is_gguf(fd)) return advice;
    const char *m = getenv("LG_FADVISE");
    int out = advice;
    if (!m || !strcmp(m, "normal")) out = POSIX_FADV_NORMAL;
    else if (!strcmp(m, "random")) out = POSIX_FADV_RANDOM;
    fprintf(stderr, "lg_readahead: fd %d SEQUENTIAL -> %s\n", fd,
            out == POSIX_FADV_NORMAL ? "NORMAL" : out == POSIX_FADV_RANDOM ? "RANDOM" : "SEQUENTIAL");
    return out;
}

int posix_fadvise(int fd, off_t offset, off_t len, int advice) {
    static fadvise_fn real;
    if (!real) real = (fadvise_fn) dlsym(RTLD_NEXT, "posix_fadvise");
    return real(fd, offset, len, rewrite(fd, advice));
}

int posix_fadvise64(int fd, off_t offset, off_t len, int advice) {
    static fadvise_fn real;
    if (!real) real = (fadvise_fn) dlsym(RTLD_NEXT, "posix_fadvise64");
    return real(fd, offset, len, rewrite(fd, advice));
}
