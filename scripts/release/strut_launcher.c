#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char path[PATH_MAX];
    ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length < 0 || (size_t)length == sizeof(path) - 1) {
        fputs("Strut could not resolve the launcher path\n", stderr);
        return 1;
    }
    path[length] = '\0';
    char *filename = strrchr(path, '/') + 1;
    if (sizeof(path) - (size_t)(filename - path) < sizeof("_native.so")) {
        fputs("Strut solver library path is too long\n", stderr);
        return 1;
    }
    memcpy(filename, "_native.so", sizeof("_native.so"));
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        fprintf(stderr, "Strut could not load the solver library: %s\n", dlerror());
        return 1;
    }
    int (*strut_main)(int, char **) = dlsym(library, "strut_main");
    if (!strut_main) {
        fprintf(stderr, "Strut could not find the CLI entry point: %s\n", dlerror());
        return 1;
    }
    return strut_main(argc, argv);
}
