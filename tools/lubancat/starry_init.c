#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/reboot.h>

static void run_frame(const char *frame, const char *tag)
{
    pid_t p = fork();
    if (p == 0) {
        execl("/opt/act/act_infer", "act_infer",
              "--backend", "rknn",
              "--model", "/opt/act/model",
              "--stats", "/opt/act/stats.json",
              "--image", frame,
              "--core", "3",
              "--iters", "3",
              (char *)0);
        _exit(127);
    }
    if (p > 0) {
        int st = 0;
        /* waitpid 可能被信号打断（EINTR）；不检查返回值且 st 预置 0 时，
         * 失败的 waitpid 会被 WIFEXITED(0) 误判成“子进程正常退出 rc=0”，
         * 掩盖推理失败。失败时显式打印 rc=-2。 */
        if (waitpid(p, &st, 0) < 0) {
            st = 0;
            printf("STARRY_TASK2_DONE %s rc=-2 (waitpid failed)\n", tag);
        } else {
            printf("STARRY_TASK2_DONE %s rc=%d\n", tag,
                   WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        }
    } else {
        printf("STARRY_TASK2_FORK_FAIL %s\n", tag);
    }
    fflush(stdout);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    setenv("LD_LIBRARY_PATH", "/usr/lib", 1);
    printf("STARRY_TASK2_START\n");
    run_frame("/opt/act/frame_000000.jpg", "000000");
    run_frame("/opt/act/frame_000227.jpg", "000227");
    printf("STARRY_TASK2_ALL_DONE\n");
    fflush(stdout);
    sync();
    reboot(RB_AUTOBOOT);
    /* If reboot is unsupported, drop to a shell instead of exiting PID 1. */
    execl("/bin/sh", "sh", "-i", (char *)0);
    for (;;) pause();
    return 0;
}
