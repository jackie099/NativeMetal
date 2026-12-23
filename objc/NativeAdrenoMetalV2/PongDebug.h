// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstdlib>
#include <cstring>

// Loaded once, before any dispatch_once policy caches or runtime worker threads.
static void nm_pong_load_debug(const char *path, uid_t owner) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st{};
    char data[513]{};
    ssize_t n = -1;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == owner &&
        !(st.st_mode & 022) && st.st_nlink == 1 && st.st_size > 0 && st.st_size <= 512)
        n = read(fd, data, sizeof(data));
    close(fd);
    if (n <= 0 || n != st.st_size || memchr(data, 0, n)) return;
    static const struct { const char *word; const char *env; } map[] = {
        {"sysmem", "NATIVE_METAL_FORCE_SYSMEM"},
        {"no-gmem", "NATIVE_METAL_FORCE_SYSMEM"},
        {"no-gmem", "NM_PONG_NO_GMEM"},
        {"no-binvs", "NM_DISABLE_BINNING_VS"}, // the sorting step runs the whole vertex shader, as before 2026-12-23
        {"no-cb", "NM_PONG_NO_CB"},
        {"no-cb", "NATIVE_METAL_DISABLE_HW_VSC"},
        {"no-lrz", "NATIVE_METAL_DISABLE_LRZ"},
        {"no-ubwc", "NATIVE_METAL_DISABLE_UBWC"},
        {"no-ubwc", "NATIVE_METAL_DISABLE_D32FS8_UBWC"},
        {"no-ubwc", "NATIVE_METAL_DISABLE_DEPTH_ARRAY_UBWC"},
        {"no-ubwc", "NATIVE_METAL_DISABLE_3D_UBWC"},
        {"no-ubwc", "NATIVE_METAL_DISABLE_SHARED_RT_UBWC"},
        {"no-ubwc", "NM_DISABLE_UBWC_SCANOUT"},
        {"sync", "NM_PONG_SYNC"},
        {"dump", "NM_PONG_DUMP"},
        {"screen-sync", "NM_PONG_SCREEN_SYNC"},
        {"ws-inline", "NM_V2_WS_INLINE_COMMIT"},
        {"split", "NATIVE_METAL_SPLIT_ALL_BARRIERS"},
        {"split", "NATIVE_METAL_DISABLE_FAST_SYNC"},
    };
    char *p = data;
    while (char *word = strsep(&p, " ,\n\t\r")) {
        for (const auto &entry : map)
            if (!strcmp(word, entry.word)) setenv(entry.env, "1", 1);
    }
}
__attribute__((constructor)) static void nm_pong_debug_init() {
    nm_pong_load_debug("/private/var/ngpu/v2-debug", 0);
}
