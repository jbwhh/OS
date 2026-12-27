#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/reboot.h>

static int run(char *const argv[], const char *tag)
{
    pid_t p = fork();
    if (p == 0) {
        execv(argv[0], argv);
        _exit(127);
    }
    int rc;
    if (p > 0) {
        int st = 0;
        pid_t r;
        do {
            r = waitpid(p, &st, 0);
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            rc = -2;
        } else {
            rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        }
        printf("STARRY_TASK1_666_STEP %s rc=%d\n", tag, rc);
    } else {
        rc = -1;
        printf("STARRY_TASK1_666_FORK_FAIL %s\n", tag);
    }
    fflush(stdout);
    return rc;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    setenv("LD_LIBRARY_PATH", "/usr/bin/lib", 1);
    printf("STARRY_TASK1_666_START\n");
    unlink("/root/act/sg2002_outputs666_starry.bin");

    char *p1[] = {"/usr/bin/python3", "/root/act/tpu_ctypes_batch.py",
                  "/root/act/act_bf16.cvimodel",
                  "/root/act/sg2002_inputs666.bin",
                  "/root/act/sg2002_outputs666_starry.bin", (char *)0};
    int infer_rc = run(p1, "infer_666");
    int summary_rc = -1;
    if (infer_rc == 0) {
        char *p2[] = {"/usr/bin/python3", "/root/act/summarize_666.py",
                      "/root/act/sg2002_outputs666_starry.bin",
                      "/root/act/reference_all.json",
                      "/root/act/stats.json", (char *)0};
        summary_rc = run(p2, "summary_666");
    }

    if (infer_rc == 0 && summary_rc == 0) {
        printf("STARRY_TASK1_666_ALL_DONE\n");
    } else {
        printf("STARRY_TASK1_666_FAIL infer_rc=%d summary_rc=%d\n",
               infer_rc, summary_rc);
    }
    fflush(stdout);
    sync();
    reboot(RB_AUTOBOOT);
    execl("/bin/sh", "sh", "-i", (char *)0);
    for (;;) pause();
    return 0;
}
