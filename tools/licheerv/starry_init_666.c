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
        printf("STARRY_TASK1_666_STEP %s rc=%d\n", tag,
               WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    } else {
        printf("STARRY_TASK1_666_FORK_FAIL %s\n", tag);
    }
    fflush(stdout);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    setenv("LD_LIBRARY_PATH", "/usr/bin/lib", 1);
    printf("STARRY_TASK1_666_START\n");
    unlink("/root/act/sg2002_outputs666_starry.bin");

    char *p1[] = {"/usr/bin/python3", "/root/act/tpu_ctypes_batch_starry.py",
                  "/root/act/act_bf16.cvimodel",
                  "/root/act/sg2002_inputs666.bin",
                  "/root/act/sg2002_outputs666_starry.bin", (char *)0};
    run(p1, "infer_666");
    char *p2[] = {"/usr/bin/python3", "/root/act/summarize_starry_666.py",
                  "/root/act/sg2002_outputs666_starry.bin",
                  "/root/act/reference_all.json",
                  "/root/act/stats.json", (char *)0};
    run(p2, "summary_666");

    printf("STARRY_TASK1_666_ALL_DONE\n");
    fflush(stdout);
    sync();
    reboot(RB_AUTOBOOT);
    execl("/bin/sh", "sh", "-i", (char *)0);
    for (;;) pause();
    return 0;
}
