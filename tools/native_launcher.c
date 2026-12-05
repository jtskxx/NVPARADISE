#define _GNU_SOURCE

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>


int main(int argc, char **argv) {
    char executable[PATH_MAX + 1];
    ssize_t length = readlink("/proc/self/exe", executable, PATH_MAX);
    if (length < 0) {
        fprintf(stderr, "nvparadise: cannot resolve executable: %s\n", strerror(errno));
        return 126;
    }
    executable[length] = '\0';

    char **python_argv = calloc((size_t)argc + 3, sizeof(char *));
    if (python_argv == NULL) {
        fputs("nvparadise: cannot allocate launcher arguments\n", stderr);
        return 126;
    }
    /* HiveOS may retain Python 3.8 for its own services. An isolated, fixed
     * application runtime avoids changing the system interpreter. */
    python_argv[0] = access("/opt/nvparadise-python/bin/python3", X_OK) == 0
        ? "/opt/nvparadise-python/bin/python3" : "/usr/bin/python3";
    /* Ignore PYTHONPATH/PYTHONHOME and user site packages, including under sudo. */
    python_argv[1] = "-I";
    python_argv[2] = executable;
    for (int index = 1; index < argc; ++index) {
        python_argv[index + 2] = argv[index];
    }
    python_argv[argc + 2] = NULL;

    execv(python_argv[0], python_argv);
    fprintf(stderr, "nvparadise: cannot start application runtime: %s\n", strerror(errno));
    free(python_argv);
    return 126;
}
