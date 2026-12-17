#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/reboot.h>

static void run(char *const argv[], const char *tag)
{
    pid_t p = fork();
    if (p == 0) {
        execv(argv[0], argv);
        _exit(127);
    }
    if (p > 0) {
        int st = 0;
        waitpid(p, &st, 0);
        printf("STARRY_TASK1_STEP %s rc=%d\n", tag,
               WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    } else {
        printf("STARRY_TASK1_FORK_FAIL %s\n", tag);
    }
    fflush(stdout);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    setenv("LD_LIBRARY_PATH", "/usr/bin/lib", 1);
    printf("STARRY_TASK1_START\n");
    unlink("/root/act/out_000000.npz");
    unlink("/root/act/out_000227.npz");

    char *m1[] = {"/usr/bin/model_runner", "--model", "/root/act/act_bf16.cvimodel",
                  "--input", "/root/act/act_test_frame_000000.npz",
                  "--output", "/root/act/out_000000.npz",
                  "--count", "1", "--enable-timer", "--verbose", "0", (char *)0};
    run(m1, "infer_000000");
    char *p1[] = {"/usr/bin/python3", "/root/act/npz_first.py",
                  "/root/act/out_000000.npz", "/root/act/stats.json", (char *)0};
    run(p1, "npz_000000");

    char *m2[] = {"/usr/bin/model_runner", "--model", "/root/act/act_bf16.cvimodel",
                  "--input", "/root/act/act_test_frame_000227.npz",
                  "--output", "/root/act/out_000227.npz",
                  "--count", "1", "--enable-timer", "--verbose", "0", (char *)0};
    run(m2, "infer_000227");
    char *p2[] = {"/usr/bin/python3", "/root/act/npz_first.py",
                  "/root/act/out_000227.npz", "/root/act/stats.json", (char *)0};
    run(p2, "npz_000227");

    printf("STARRY_TASK1_ALL_DONE\n");
    fflush(stdout);
    sync();
    reboot(RB_AUTOBOOT);
    execl("/bin/sh", "sh", "-i", (char *)0);
    for (;;) pause();
    return 0;
}
